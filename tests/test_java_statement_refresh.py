"""Tests for stable posting identities and running balances on Java statement refresh."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from sqlalchemy import select

from finvigil.db.models import Account, JournalEntry, Posting, Transaction
from finvigil.db.session import init_db, session_scope
from finvigil.ledger_client import (
    ExternalLedgerAccountView,
    JavaLedgerEntryItem,
    JavaLedgerReadOnlyClient,
    sync_account_view_into_finvigil,
)


def _entry(
    journal_entry_id: str,
    amount_minor: int,
    *,
    kind: str = "TRANSFER",
    transfer_id: str | None = None,
    created_at: str = "2026-11-11T17:00:00Z",
) -> JavaLedgerEntryItem:
    return JavaLedgerEntryItem(
        journalEntryId=journal_entry_id,
        kind=kind,
        transferId=transfer_id or f"tx-{journal_entry_id}",
        amountMinor=amount_minor,
        currency="EUR",
        createdAt=created_at,
    )


def _postings_by_entry(db_url: str, account_id: str) -> dict[str, Posting]:
    with session_scope(db_url, readonly=True) as session:
        rows = list(
            session.scalars(select(Posting).where(Posting.account_id == account_id)).all()
        )
    return {row.entry_id: row for row in rows}


def test_importing_unchanged_statement_twice_creates_no_duplicates(tmp_path: Path) -> None:
    """Re-importing an identical statement leaves the exact same postings in place."""
    db_url = f"sqlite:///{tmp_path / 'unchanged.db'}"
    init_db(db_url)
    account_id = "8a4d2c10-9f1b-4c22-a111-000000000001"
    entries = [
        _entry("je-002", -25_000, created_at="2026-11-11T18:00:00Z"),
        _entry("je-001", 100_000, kind="FUNDING", created_at="2026-11-11T17:00:00Z"),
    ]
    view = ExternalLedgerAccountView(
        account_id=account_id,
        holder_name="Alice",
        status="ACTIVE",
        balance_cents=75_000,
        postings=entries,
    )

    sync_account_view_into_finvigil(view, target_db_url=db_url)
    first_by_entry = _postings_by_entry(db_url, account_id)

    sync_account_view_into_finvigil(view, target_db_url=db_url)
    with session_scope(db_url, readonly=True) as session:
        all_postings = list(
            session.scalars(select(Posting).where(Posting.account_id == account_id)).all()
        )

    assert len(all_postings) == 2
    second_by_entry = {row.entry_id: row for row in all_postings}
    assert set(second_by_entry) == {"je-001", "je-002"}
    assert second_by_entry["je-001"].posting_id == first_by_entry["je-001"].posting_id
    assert second_by_entry["je-002"].posting_id == first_by_entry["je-002"].posting_id
    assert second_by_entry["je-002"].running_balance_cents == 75_000
    assert second_by_entry["je-001"].running_balance_cents == 100_000


def test_prepending_newer_debit_adds_one_posting_and_preserves_balances(tmp_path: Path) -> None:
    """Prepending a new debit adds one posting, preserves older IDs, and keeps running balances accurate."""
    db_url = f"sqlite:///{tmp_path / 'prepend.db'}"
    init_db(db_url)
    account_id = "8a4d2c10-9f1b-4c22-a111-000000000002"

    initial_entries = [
        _entry("je-002", -25_000, created_at="2026-11-11T18:00:00Z"),
        _entry("je-001", 100_000, kind="FUNDING", created_at="2026-11-11T17:00:00Z"),
    ]
    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id=account_id,
            holder_name="Bob",
            status="ACTIVE",
            balance_cents=75_000,
            postings=initial_entries,
        ),
        target_db_url=db_url,
    )
    before = _postings_by_entry(db_url, account_id)
    assert len(before) == 2
    assert before["je-002"].running_balance_cents == 75_000
    assert before["je-001"].running_balance_cents == 100_000

    refreshed_entries = [
        _entry("je-003", -15_000, created_at="2026-11-11T19:00:00Z"),
        *initial_entries,
    ]
    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id=account_id,
            holder_name="Bob",
            status="ACTIVE",
            balance_cents=60_000,
            postings=refreshed_entries,
        ),
        target_db_url=db_url,
    )

    with session_scope(db_url, readonly=True) as session:
        rows = list(
            session.scalars(select(Posting).where(Posting.account_id == account_id)).all()
        )
    assert len(rows) == 3
    after = {row.entry_id: row for row in rows}
    assert set(after) == {"je-001", "je-002", "je-003"}
    assert after["je-001"].posting_id == before["je-001"].posting_id
    assert after["je-002"].posting_id == before["je-002"].posting_id
    assert after["je-003"].posting_id not in {before["je-001"].posting_id, before["je-002"].posting_id}

    assert (after["je-003"].direction, after["je-003"].amount_cents, after["je-003"].running_balance_cents) == (
        "DEBIT",
        15_000,
        60_000,
    )
    assert (after["je-002"].direction, after["je-002"].amount_cents, after["je-002"].running_balance_cents) == (
        "DEBIT",
        25_000,
        75_000,
    )
    assert (after["je-001"].direction, after["je-001"].amount_cents, after["je-001"].running_balance_cents) == (
        "CREDIT",
        100_000,
        100_000,
    )
    assert all(len(row.posting_id) <= 64 for row in rows)


def test_accounts_sharing_eight_char_prefix_retain_separate_postings(tmp_path: Path) -> None:
    """Two accounts with identical 8-character prefixes keep distinct postings within column length."""
    db_url = f"sqlite:///{tmp_path / 'prefix.db'}"
    init_db(db_url)
    acct_a = "shared01-aaaa-4c22-a111-0000000000000000000000000000000000000001"
    acct_b = "shared01-bbbb-4c22-a111-0000000000000000000000000000000000000002"
    assert len(acct_a) == 64
    assert acct_a[:8] == acct_b[:8]

    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id=acct_a,
            holder_name="Account A",
            status="ACTIVE",
            balance_cents=40_000,
            postings=[
                _entry("je-shared", -10_000, created_at="2026-11-11T18:00:00Z"),
                _entry("je-fund-a", 50_000, kind="FUNDING", created_at="2026-11-11T17:00:00Z"),
            ],
        ),
        target_db_url=db_url,
    )
    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id=acct_b,
            holder_name="Account B",
            status="ACTIVE",
            balance_cents=10_000,
            postings=[
                _entry("je-shared", 10_000, created_at="2026-11-11T18:00:00Z"),
            ],
        ),
        target_db_url=db_url,
    )

    with session_scope(db_url, readonly=True) as session:
        all_rows = list(session.scalars(select(Posting)).all())

    assert len(all_rows) == 3
    a_rows = {r.entry_id: r for r in all_rows if r.account_id == acct_a}
    b_rows = {r.entry_id: r for r in all_rows if r.account_id == acct_b}
    assert set(a_rows) == {"je-shared", "je-fund-a"}
    assert set(b_rows) == {"je-shared"}
    assert a_rows["je-shared"].posting_id != b_rows["je-shared"].posting_id
    assert a_rows["je-shared"].running_balance_cents == 40_000
    assert a_rows["je-fund-a"].running_balance_cents == 50_000
    assert b_rows["je-shared"].running_balance_cents == 10_000
    assert all(len(r.posting_id) <= 64 for r in all_rows)


def test_refresh_recognizes_legacy_positional_posting_ids(tmp_path: Path) -> None:
    """Postings saved by an older version under positional IDs are not duplicated on refresh."""
    db_url = f"sqlite:///{tmp_path / 'legacy.db'}"
    init_db(db_url)
    account_id = "legacy01-9f1b-4c22-a111-000000000099"

    with session_scope(db_url, readonly=False) as session:
        session.add(
            Account(
                account_id=account_id,
                holder_name="Legacy Holder",
                status="ACTIVE",
                balance_cents=75_000,
                balance_eur=750.0,
            )
        )
        session.add(
            Account(
                account_id="SYSTEM-FUNDING",
                holder_name="System",
                status="ACTIVE",
                balance_cents=0,
                balance_eur=0.0,
            )
        )
        session.add(
            Account(
                account_id="EXTERNAL-COUNTERPARTY",
                holder_name="External",
                status="ACTIVE",
                balance_cents=0,
                balance_eur=0.0,
            )
        )
        for tx_id, je_id, amt, sender, receiver in [
            ("tx-je-old-1", "je-old-1", 100_000, "SYSTEM-FUNDING", account_id),
            ("tx-je-old-2", "je-old-2", 25_000, account_id, "EXTERNAL-COUNTERPARTY"),
        ]:
            session.add(
                Transaction(
                    tx_id=tx_id,
                    step_hour=100,
                    tx_type="TRANSFER",
                    amount_cents=amt,
                    amount_eur=amt / 100.0,
                    sender_account_id=sender,
                    sender_old_balance_cents=amt,
                    sender_new_balance_cents=0,
                    sender_old_balance=amt / 100.0,
                    sender_new_balance=0.0,
                    receiver_account_id=receiver,
                    receiver_old_balance_cents=0,
                    receiver_new_balance_cents=amt,
                    receiver_old_balance=0.0,
                    receiver_new_balance=amt / 100.0,
                )
            )
            session.add(
                JournalEntry(
                    entry_id=je_id,
                    tx_id=tx_id,
                    description="payments-lab TRANSFER",
                    is_balanced=True,
                )
            )
        session.add_all(
            [
                Posting(
                    posting_id=f"PL-POST-{account_id[:8]}-001",
                    entry_id="je-old-2",
                    account_id=account_id,
                    direction="DEBIT",
                    amount_cents=25_000,
                    amount_eur=250.0,
                    running_balance_cents=75_000,
                    running_balance_eur=750.0,
                ),
                Posting(
                    posting_id=f"PL-POST-{account_id[:8]}-002",
                    entry_id="je-old-1",
                    account_id=account_id,
                    direction="CREDIT",
                    amount_cents=100_000,
                    amount_eur=1000.0,
                    running_balance_cents=100_000,
                    running_balance_eur=1000.0,
                ),
            ]
        )

    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id=account_id,
            holder_name="Legacy Holder",
            status="ACTIVE",
            balance_cents=65_000,
            postings=[
                _entry("je-new-3", -10_000, created_at="2026-11-11T19:00:00Z"),
                _entry("je-old-2", -25_000, created_at="2026-11-11T18:00:00Z"),
                _entry("je-old-1", 100_000, kind="FUNDING", created_at="2026-11-11T17:00:00Z"),
            ],
        ),
        target_db_url=db_url,
    )

    with session_scope(db_url, readonly=True) as session:
        rows = list(
            session.scalars(select(Posting).where(Posting.account_id == account_id)).all()
        )
    assert len(rows) == 3
    by_entry = {row.entry_id: row for row in rows}
    assert by_entry["je-old-2"].posting_id == f"PL-POST-{account_id[:8]}-001"
    assert by_entry["je-old-1"].posting_id == f"PL-POST-{account_id[:8]}-002"
    assert by_entry["je-new-3"].running_balance_cents == 65_000
    assert by_entry["je-old-2"].running_balance_cents == 75_000
    assert by_entry["je-old-1"].running_balance_cents == 100_000


def test_multipage_statement_running_balances_from_account_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running balances stay accurate across paginated HTTP statements and partial-to-full refreshes."""
    db_url = f"sqlite:///{tmp_path / 'multipage.db'}"
    init_db(db_url)
    account_id = "paged001-9f1b-4c22-a111-000000000055"

    handler = Mock()
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))

    page1_items = [
        {"journalEntryId": "je-p4", "kind": "TRANSFER", "transferId": "tx-p4", "amountMinor": -12_000, "createdAt": "2026-11-11T20:00:00Z"},
        {"journalEntryId": "je-p3", "kind": "TRANSFER", "transferId": "tx-p3", "amountMinor": -8_000, "createdAt": "2026-11-11T19:00:00Z"},
    ]
    page2_items = [
        {"journalEntryId": "je-p2", "kind": "TRANSFER", "transferId": "tx-p2", "amountMinor": -30_000, "createdAt": "2026-11-11T18:00:00Z"},
        {"journalEntryId": "je-p1", "kind": "FUNDING", "transferId": "tx-p1", "amountMinor": 90_000, "createdAt": "2026-11-11T17:00:00Z"},
    ]
    # First sync: only page 1 (balance = 90k - 30k - 8k - 12k = 40k)
    handler.side_effect = [
        httpx.Response(200, json={"id": account_id, "balanceMinor": 40_000, "holderName": "Paged"}),
        httpx.Response(200, json={"items": page1_items, "nextCursor": "cur-2"}),
        # Second sync: both pages
        httpx.Response(200, json={"id": account_id, "balanceMinor": 40_000, "holderName": "Paged"}),
        httpx.Response(200, json={"items": page1_items, "nextCursor": "cur-2"}),
        httpx.Response(200, json={"items": page2_items}),
    ]

    client = JavaLedgerReadOnlyClient("https://ledger.invalid", api_key="test")
    first_view = client.fetch_account_view(account_id, max_entries=2)
    sync_account_view_into_finvigil(first_view, target_db_url=db_url)

    full_view = client.fetch_account_view(account_id, max_entries=10)
    sync_account_view_into_finvigil(full_view, target_db_url=db_url)

    by_entry = _postings_by_entry(db_url, account_id)
    assert set(by_entry) == {"je-p1", "je-p2", "je-p3", "je-p4"}
    assert by_entry["je-p4"].running_balance_cents == 40_000
    assert by_entry["je-p3"].running_balance_cents == 52_000
    assert by_entry["je-p2"].running_balance_cents == 60_000
    assert by_entry["je-p1"].running_balance_cents == 90_000
