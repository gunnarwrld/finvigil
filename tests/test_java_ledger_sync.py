"""Tests for Java payments-lab settlement status rules across HTTP and PostgreSQL sync."""

from __future__ import annotations

from pathlib import Path

import pytest
from ml.features import extract_account_features
from sqlalchemy import create_engine, select, text

from finvigil.agents.graph import run_investigation
from finvigil.db.models import Account, AmlAlert, Posting, Transaction
from finvigil.db.session import init_db, session_scope
from finvigil.ledger_client import (
    UNSETTLED_PAYMENT_TYPOLOGY,
    ExternalLedgerAccountView,
    JavaLedgerEntryItem,
    JavaLedgerTransferView,
    sync_account_view_into_finvigil,
    sync_from_java_ledger_postgres,
)


def _create_java_source_db(source_url: str) -> None:
    """Create minimal Java payments-lab V1..V6 schema tables in an isolated SQLite DB."""
    engine = create_engine(source_url, future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE callers (id TEXT PRIMARY KEY, name TEXT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE accounts ("
                "id TEXT PRIMARY KEY, owner_id TEXT, kind TEXT NOT NULL, "
                "currency TEXT NOT NULL, status TEXT NOT NULL, "
                "balance_minor INTEGER NOT NULL, created_at TEXT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE journal_entries ("
                "id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE postings ("
                "id INTEGER PRIMARY KEY, journal_entry_id TEXT NOT NULL, "
                "account_id TEXT NOT NULL, currency TEXT NOT NULL, "
                "amount_minor INTEGER NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE payments ("
                "id TEXT PRIMARY KEY, source_account_id TEXT NOT NULL, "
                "dest_account_id TEXT NOT NULL, currency TEXT NOT NULL, "
                "amount_minor INTEGER NOT NULL, reference TEXT, status TEXT NOT NULL, "
                "decline_reason TEXT, journal_entry_id TEXT, created_at TEXT NOT NULL)"
            )
        )


def test_http_import_excludes_non_settled_payments_and_keeps_alerts(tmp_path: Path) -> None:
    """Declined, pending, reversed, and unknown HTTP transfers stay out of settled totals but create alerts."""
    db_url = f"sqlite:///{tmp_path / 'http_sync.db'}"
    init_db(db_url)
    acct_id = "http-acct-0001"
    cp_id = "http-dest-0001"

    base_view = ExternalLedgerAccountView(
        account_id=acct_id,
        holder_name="HTTP Holder",
        status="ACTIVE",
        balance_cents=800_000,
    )
    posted_only = [
        JavaLedgerTransferView(
            id="tr-http-fund",
            status="POSTED",
            sourceAccountId="SYSTEM-FUNDING",
            destinationAccountId=acct_id,
            amountMinor=1_000_000,
            reference="Initial deposit",
            createdAt="2026-11-11T10:00:00Z",
        ),
        JavaLedgerTransferView(
            id="tr-http-posted",
            status="POSTED",
            sourceAccountId=acct_id,
            destinationAccountId=cp_id,
            amountMinor=200_000,
            reference="Settled transfer",
            createdAt="2026-11-11T11:00:00Z",
        ),
    ]
    sync_account_view_into_finvigil(base_view, transfers=posted_only, target_db_url=db_url)

    with session_scope(db_url, readonly=True) as session:
        before = extract_account_features(session, acct_id)

    non_settled = [
        JavaLedgerTransferView(
            id="tr-http-declined",
            status="DECLINED",
            declineReason="INSUFFICIENT_FUNDS",
            sourceAccountId=acct_id,
            destinationAccountId=cp_id,
            amountMinor=750_000,
            reference="Declined drain",
            createdAt="2026-11-11T12:00:00Z",
        ),
        JavaLedgerTransferView(
            id="tr-http-review",
            status="REVIEW_REQUIRED",
            declineReason="SANCTIONS_HOLD",
            sourceAccountId=acct_id,
            destinationAccountId=cp_id,
            amountMinor=700_000,
            reference="Pending review",
            createdAt="2026-11-11T12:05:00Z",
        ),
        JavaLedgerTransferView(
            id="tr-http-reversed",
            status="REVERSED",
            declineReason="CHARGEBACK",
            sourceAccountId=acct_id,
            destinationAccountId=cp_id,
            amountMinor=500_000,
            reference="Reversed transfer",
            createdAt="2026-11-11T12:10:00Z",
        ),
        JavaLedgerTransferView(
            id="tr-http-unknown",
            status="HOLD_MANUAL",
            declineReason="CUSTOM_RULE",
            sourceAccountId=acct_id,
            destinationAccountId=cp_id,
            amountMinor=400_000,
            reference="Unknown status",
            createdAt="2026-11-11T12:15:00Z",
        ),
    ]
    sync_account_view_into_finvigil(
        base_view,
        transfers=[*posted_only, *non_settled],
        target_db_url=db_url,
    )

    with session_scope(db_url, readonly=True) as session:
        after = extract_account_features(session, acct_id)
        tx_ids = {t.tx_id for t in session.scalars(select(Transaction)).all()}
        alerts = list(
            session.scalars(select(AmlAlert).where(AmlAlert.account_id == acct_id)).all()
        )

    assert after.features == before.features
    assert after.cited_tx_ids == before.cited_tx_ids
    assert tx_ids == {"tr-http-fund", "tr-http-posted"}

    summaries = " ".join(a.alert_summary for a in alerts)
    rules = {a.trigger_rule for a in alerts}
    assert "PAYMENTS_LAB_DECLINED" in rules
    assert "PAYMENTS_LAB_REVIEW_REQUIRED" in rules
    assert "PAYMENTS_LAB_REVERSED" in rules
    assert "PAYMENTS_LAB_HOLD_MANUAL" in rules
    assert "7,500.00" in summaries and "DECLINED" in summaries
    assert "7,000.00" in summaries and "REVIEW_REQUIRED" in summaries
    assert "5,000.00" in summaries and "REVERSED" in summaries
    assert "4,000.00" in summaries and "HOLD_MANUAL" in summaries


def test_http_review_required_transition_to_posted_enters_once_and_clears_waiting_alert(
    tmp_path: Path,
) -> None:
    """A payment moving from REVIEW_REQUIRED to POSTED enters settled activity once and updates its alert."""
    db_url = f"sqlite:///{tmp_path / 'http_transition.db'}"
    init_db(db_url)
    acct_id = "http-trans-0001"
    cp_id = "http-trans-dest"

    view_pending = ExternalLedgerAccountView(
        account_id=acct_id,
        holder_name="Transition Holder",
        status="ACTIVE",
        balance_cents=500_000,
    )
    pending_tr = JavaLedgerTransferView(
        id="tr-trans-01",
        status="REVIEW_REQUIRED",
        declineReason="MANUAL_REVIEW",
        sourceAccountId=acct_id,
        destinationAccountId=cp_id,
        amountMinor=150_000,
        reference="Wire awaiting review",
        createdAt="2026-11-11T10:00:00Z",
    )
    sync_account_view_into_finvigil(view_pending, transfers=[pending_tr], target_db_url=db_url)

    with session_scope(db_url, readonly=True) as session:
        assert session.get(Transaction, "tr-trans-01") is None
        alerts_before = list(
            session.scalars(select(AmlAlert).where(AmlAlert.account_id == acct_id)).all()
        )
        assert len(alerts_before) == 1
        assert "REVIEW_REQUIRED" in alerts_before[0].trigger_rule

    view_posted = ExternalLedgerAccountView(
        account_id=acct_id,
        holder_name="Transition Holder",
        status="ACTIVE",
        balance_cents=350_000,
    )
    posted_tr = JavaLedgerTransferView(
        id="tr-trans-01",
        status="POSTED",
        sourceAccountId=acct_id,
        destinationAccountId=cp_id,
        amountMinor=150_000,
        reference="Wire awaiting review",
        createdAt="2026-11-11T10:00:00Z",
    )
    sync_account_view_into_finvigil(view_posted, transfers=[posted_tr], target_db_url=db_url)
    # Repeat synchronization to confirm idempotency
    sync_account_view_into_finvigil(view_posted, transfers=[posted_tr], target_db_url=db_url)

    with session_scope(db_url, readonly=True) as session:
        txs = list(session.scalars(select(Transaction)).all())
        alerts_after = list(
            session.scalars(select(AmlAlert).where(AmlAlert.account_id == acct_id)).all()
        )
        vec = extract_account_features(session, acct_id)

    assert [t.tx_id for t in txs] == ["tr-trans-01"]
    assert vec.cited_tx_ids == ["tr-trans-01"]
    assert vec.features["tx_count"] == 1.0
    assert len(alerts_after) == 1
    assert alerts_after[0].trigger_rule == "PAYMENTS_LAB_POSTED"
    assert "REVIEW_REQUIRED" not in alerts_after[0].alert_summary
    assert "POSTED" in alerts_after[0].alert_summary


def test_postgres_sync_status_rules_reversals_and_review_to_posted(tmp_path: Path) -> None:
    """PostgreSQL sync applies the same status rules, avoids double-counting postings, and handles transitions."""
    src_url = f"sqlite:///{tmp_path / 'java_pg_src.db'}"
    dst_url = f"sqlite:///{tmp_path / 'finvigil_dst.db'}"
    _create_java_source_db(src_url)
    init_db(dst_url)

    src_engine = create_engine(src_url, future=True)
    with src_engine.begin() as conn:
        conn.execute(text("INSERT INTO callers VALUES ('c-1', 'Alice'), ('c-2', 'Bob')"))
        conn.execute(
            text(
                "INSERT INTO accounts VALUES "
                "('sys-1', NULL, 'SYSTEM', 'EUR', 'ACTIVE', 0, '2026-11-11T09:00:00Z'), "
                "('pg-acct-1', 'c-1', 'USER', 'EUR', 'ACTIVE', 800000, '2026-11-11T09:00:00Z'), "
                "('pg-acct-2', 'c-2', 'USER', 'EUR', 'ACTIVE', 200000, '2026-11-11T09:00:00Z')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO journal_entries VALUES "
                "('je-fund-1', 'FUNDING', '2026-11-11T09:05:00Z'), "
                "('je-pay-posted', 'TRANSFER', '2026-11-11T10:00:00Z'), "
                "('je-pay-rev-orig', 'TRANSFER', '2026-11-11T11:00:00Z'), "
                "('je-pay-rev-undo', 'REVERSAL', '2026-11-11T11:05:00Z')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO postings VALUES "
                "(1, 'je-fund-1', 'sys-1', 'EUR', -1000000), "
                "(2, 'je-fund-1', 'pg-acct-1', 'EUR', 1000000), "
                "(3, 'je-pay-posted', 'pg-acct-1', 'EUR', -200000), "
                "(4, 'je-pay-posted', 'pg-acct-2', 'EUR', 200000), "
                "(5, 'je-pay-rev-orig', 'pg-acct-1', 'EUR', -500000), "
                "(6, 'je-pay-rev-orig', 'pg-acct-2', 'EUR', 500000), "
                "(7, 'je-pay-rev-undo', 'pg-acct-2', 'EUR', -500000), "
                "(8, 'je-pay-rev-undo', 'pg-acct-1', 'EUR', 500000)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO payments VALUES "
                "('pay-posted', 'pg-acct-1', 'pg-acct-2', 'EUR', 200000, 'Posted wire', 'POSTED', NULL, 'je-pay-posted', '2026-11-11T10:00:00Z'), "
                "('pay-declined', 'pg-acct-1', 'pg-acct-2', 'EUR', 750000, 'Declined wire', 'DECLINED', 'LIMIT', NULL, '2026-11-11T10:10:00Z'), "
                "('pay-review', 'pg-acct-1', 'pg-acct-2', 'EUR', 300000, 'Pending wire', 'REVIEW_REQUIRED', 'COMPLIANCE', NULL, '2026-11-11T10:20:00Z'), "
                "('pay-reversed', 'pg-acct-1', 'pg-acct-2', 'EUR', 500000, 'Reversed wire', 'REVERSED', 'RECALL', 'je-pay-rev-orig', '2026-11-11T11:00:00Z'), "
                "('pay-unknown', 'pg-acct-1', 'pg-acct-2', 'EUR', 120000, 'Odd status', 'ON_HOLD', 'MANUAL', NULL, '2026-11-11T11:10:00Z')"
            )
        )

    sync_from_java_ledger_postgres(java_db_url=src_url, target_db_url=dst_url)

    with session_scope(dst_url, readonly=True) as session:
        vec_before = extract_account_features(session, "pg-acct-1")
        tx_ids = {t.tx_id for t in session.scalars(select(Transaction)).all()}
        alerts = list(
            session.scalars(select(AmlAlert).where(AmlAlert.account_id == "pg-acct-1")).all()
        )

    # Only funding + single posted transfer are settled (no duplicate je-pay-posted, no declined/review/reversed/unknown)
    assert tx_ids == {"je-fund-1", "pay-posted"}
    assert set(vec_before.cited_tx_ids) == {"je-fund-1", "pay-posted"}
    assert vec_before.features["tx_count"] == 2.0
    alert_rules = {a.trigger_rule for a in alerts}
    assert {
        "PAYMENTS_LAB_DECLINED",
        "PAYMENTS_LAB_REVIEW_REQUIRED",
        "PAYMENTS_LAB_REVERSED",
        "PAYMENTS_LAB_ON_HOLD",
    }.issubset(alert_rules)

    # Now pay-review transitions from REVIEW_REQUIRED to POSTED
    with src_engine.begin() as conn:
        conn.execute(
            text("INSERT INTO journal_entries VALUES ('je-pay-review', 'TRANSFER', '2026-11-11T12:00:00Z')")
        )
        conn.execute(
            text(
                "INSERT INTO postings VALUES "
                "(9, 'je-pay-review', 'pg-acct-1', 'EUR', -300000), "
                "(10, 'je-pay-review', 'pg-acct-2', 'EUR', 300000)"
            )
        )
        conn.execute(
            text(
                "UPDATE payments SET status = 'POSTED', decline_reason = NULL, "
                "journal_entry_id = 'je-pay-review' WHERE id = 'pay-review'"
            )
        )
        conn.execute(text("UPDATE accounts SET balance_minor = 500000 WHERE id = 'pg-acct-1'"))

    sync_from_java_ledger_postgres(java_db_url=src_url, target_db_url=dst_url)
    sync_from_java_ledger_postgres(java_db_url=src_url, target_db_url=dst_url)

    with session_scope(dst_url, readonly=True) as session:
        vec_after = extract_account_features(session, "pg-acct-1")
        tx_ids_after = {t.tx_id for t in session.scalars(select(Transaction)).all()}
        review_alerts = [
            a
            for a in session.scalars(select(AmlAlert).where(AmlAlert.account_id == "pg-acct-1")).all()
            if "pay-review" in a.alert_summary
        ]

    assert tx_ids_after == {"je-fund-1", "pay-posted", "pay-review"}
    assert vec_after.features["tx_count"] == 3.0
    assert len(review_alerts) == 1
    assert review_alerts[0].trigger_rule == "PAYMENTS_LAB_POSTED"
    assert "REVIEW_REQUIRED" not in review_alerts[0].alert_summary


def test_legacy_stored_declined_row_is_excluded_from_totals_without_deleting_evidence(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    """An already-stored Transaction row for a declined payment is excluded after re-sync without deleting it."""
    acct_id = "legacy-declined-acct"
    cp_id = "legacy-declined-dest"

    # Simulate an older version having stored both a posted transfer and a declined transfer as Transaction rows
    with session_scope(seeded_environment, readonly=False) as session:
        session.add_all(
            [
                Account(
                    account_id=acct_id,
                    holder_name="Legacy Sync Holder",
                    status="ACTIVE",
                    balance_cents=900_000,
                    balance_eur=9000.0,
                ),
                Account(
                    account_id=cp_id,
                    holder_name="Counterparty",
                    status="ACTIVE",
                    balance_cents=100_000,
                    balance_eur=1000.0,
                ),
                Transaction(
                    tx_id="tr-leg-posted",
                    step_hour=100,
                    tx_type="TRANSFER",
                    amount_cents=100_000,
                    amount_eur=1000.0,
                    sender_account_id=acct_id,
                    receiver_account_id=cp_id,
                    sender_old_balance_cents=1_000_000,
                    sender_new_balance_cents=900_000,
                    receiver_old_balance_cents=0,
                    receiver_new_balance_cents=100_000,
                    sender_old_balance=10000.0,
                    sender_new_balance=9000.0,
                    receiver_old_balance=0.0,
                    receiver_new_balance=1000.0,
                    typology="PAYMENTS_LAB_TRANSFER",
                    memo="Settled",
                ),
                Transaction(
                    tx_id="tr-leg-declined",
                    step_hour=101,
                    tx_type="TRANSFER",
                    amount_cents=850_000,
                    amount_eur=8500.0,
                    sender_account_id=acct_id,
                    receiver_account_id=cp_id,
                    sender_old_balance_cents=900_000,
                    sender_new_balance_cents=50_000,
                    receiver_old_balance_cents=100_000,
                    receiver_new_balance_cents=950_000,
                    sender_old_balance=9000.0,
                    sender_new_balance=500.0,
                    receiver_old_balance=1000.0,
                    receiver_new_balance=9500.0,
                    typology="PAYMENTS_LAB_TRANSFER",
                    memo="payments-lab transfer (DECLINED)",
                ),
            ]
        )

    view = ExternalLedgerAccountView(
        account_id=acct_id,
        holder_name="Legacy Sync Holder",
        status="ACTIVE",
        balance_cents=900_000,
    )
    sync_account_view_into_finvigil(
        view,
        transfers=[
            JavaLedgerTransferView(
                id="tr-leg-posted",
                status="POSTED",
                sourceAccountId=acct_id,
                destinationAccountId=cp_id,
                amountMinor=100_000,
                reference="Settled",
                createdAt="2026-11-11T10:00:00Z",
            ),
            JavaLedgerTransferView(
                id="tr-leg-declined",
                status="DECLINED",
                declineReason="FRAUD_BLOCK",
                sourceAccountId=acct_id,
                destinationAccountId=cp_id,
                amountMinor=850_000,
                reference="Declined",
                createdAt="2026-11-11T10:05:00Z",
            ),
        ],
        target_db_url=seeded_environment,
    )

    with session_scope(seeded_environment, readonly=True) as session:
        # Preserved as non-deleted row for historical case evidence, but excluded from features
        legacy_row = session.get(Transaction, "tr-leg-declined")
        assert legacy_row is not None
        vec = extract_account_features(session, acct_id)
        assert vec.cited_tx_ids == ["tr-leg-posted"]
        assert vec.features["tx_count"] == 1.0

    state = run_investigation(
        f"Investigate account {acct_id}",
        account_id=acct_id,
        case_id="CASE-LEGACY-DECLINED-22",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "cp_legacy_declined.sqlite",
    )
    findings = state["ledger_findings"]
    assert findings is not None
    assert findings is not None
    assert findings["tx_ids"] == ["tr-leg-posted"]
    assert findings["outbound_total_eur"] == 1000.0
    assert any("DECLINED" in a["alert_summary"] and "8,500.00" in a["alert_summary"] for a in findings["alerts"])


def _statement_entry(entry_id: str, kind: str, amount: int, transfer_id: str | None) -> JavaLedgerEntryItem:
    return JavaLedgerEntryItem(
        journalEntryId=entry_id,
        kind=kind,
        transferId=transfer_id,
        amountMinor=amount,
        currency="EUR",
        createdAt="2026-11-11T17:00:00Z",
    )


@pytest.mark.parametrize("with_transfer_ids", [True, False])
def test_statement_import_takes_a_reversed_transfer_out_of_the_totals(
    tmp_path: Path, with_transfer_ids: bool
) -> None:
    """Money that came back is neither spent nor received, with and without transfer ids."""
    db_url = f"sqlite:///{tmp_path / 'statement.db'}"
    init_db(db_url)
    first, second = ("tx-1", "tx-2") if with_transfer_ids else (None, None)
    before = [
        _statement_entry("je-3", "TRANSFER", -40_000, second),
        _statement_entry("je-2", "TRANSFER", -40_000, first),
        _statement_entry("je-1", "FUNDING", 100_000, None),
    ]
    after = [_statement_entry("je-4", "REVERSAL", 40_000, second), *before]
    account_id = "acct-reversed"

    def sync(balance: int, entries: list[JavaLedgerEntryItem]) -> None:
        sync_account_view_into_finvigil(
            ExternalLedgerAccountView(
                account_id=account_id,
                holder_name="Alice",
                status="ACTIVE",
                balance_cents=balance,
                postings=entries,
            ),
            target_db_url=db_url,
        )

    sync(20_000, before)
    for _ in range(2):  # the second time nothing may change
        sync(60_000, after)
        with session_scope(db_url, readonly=True) as session:
            features = extract_account_features(session, account_id)
            stored = {
                p.entry_id: p.running_balance_cents
                for p in session.scalars(select(Posting).where(Posting.account_id == account_id))
            }
            settled = {
                t.tx_id
                for t in session.scalars(select(Transaction))
                if t.typology != UNSETTLED_PAYMENT_TYPOLOGY
            }
            alerts = [a.alert_summary for a in session.scalars(select(AmlAlert))]
        assert set(features.cited_tx_ids) == settled
        assert stored == {"je-1": 100_000, "je-2": 60_000, "je-3": 20_000, "je-4": 60_000}
        assert settled == {"je-1", first or "je-2"}
        assert len(alerts) == 1 and "REVERSED" in alerts[0]


def test_statement_import_leaves_a_reversal_without_its_transfer_out(tmp_path: Path) -> None:
    """A reversal of a transfer that is not in the statement is not income."""
    db_url = f"sqlite:///{tmp_path / 'lonely.db'}"
    init_db(db_url)
    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id="acct-lonely",
            holder_name="Alice",
            status="ACTIVE",
            balance_cents=90_000,
            postings=[
                _statement_entry("je-9", "REVERSAL", 50_000, None),
                _statement_entry("je-8", "TRANSFER", -10_000, None),
                _statement_entry("je-7", "FUNDING", 50_000, None),
            ],
        ),
        target_db_url=db_url,
    )
    with session_scope(db_url, readonly=True) as session:
        ids = {t.tx_id for t in session.scalars(select(Transaction))}
        balances = {p.entry_id: p.running_balance_cents for p in session.scalars(select(Posting))}
    assert ids == {"je-8", "je-7"}
    assert balances == {"je-8": 40_000, "je-7": 50_000}


def test_historical_view_has_no_balance_for_imported_accounts(tmp_path: Path) -> None:
    """Imported rows hold today's balance, so an earlier date must not show it."""
    db_url = f"sqlite:///{tmp_path / 'imported.db'}"
    init_db(db_url)
    sync_account_view_into_finvigil(
        ExternalLedgerAccountView(
            account_id="acct-imported",
            holder_name="Alice",
            status="ACTIVE",
            balance_cents=70_000,
            postings=[
                _statement_entry("je-2", "TRANSFER", -30_000, None),
                _statement_entry("je-1", "FUNDING", 100_000, None),
            ],
        ),
        target_db_url=db_url,
    )
    state = run_investigation(
        "Investigate", account_id="acct-imported", as_of_step=100, db_url=db_url
    )
    findings = state["ledger_findings"]
    assert findings is not None
    assert findings["tx_ids"] == ["je-1"]
    assert findings["account"]["balance_cents"] is None
    assert any("only stores the current balance" in note for note in findings["historical_notes"])
