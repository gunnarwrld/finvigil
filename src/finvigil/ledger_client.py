"""Read-only HTTP and PostgreSQL bridge connecting FinVigil to Java 21 payments-lab (ledger_sentinel_ai)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from finvigil.config import settings
from finvigil.db.models import Account, AmlAlert, JournalEntry, Posting, Transaction
from finvigil.db.session import session_scope

UNSETTLED_PAYMENT_TYPOLOGY = "PAYMENTS_LAB_UNSETTLED"


@dataclass(frozen=True)
class PaymentStatusPolicy:
    """Settlement and alert visibility rule for a Java payments-lab payment status."""

    normalized_status: str
    is_settled: bool
    requires_alert: bool
    alert_severity: str | None = None


def classify_java_payment_status(status: str | None) -> PaymentStatusPolicy:
    """Classify a Java payments-lab payment status using one rule across both import paths.

    Only POSTED payments settle into transactions. DECLINED, REVIEW_REQUIRED, REVERSED,
    and any unknown status are treated as not settled and remain visible as alerts.
    """
    normalized = (status or "").strip().upper() or "UNKNOWN"
    if normalized == "POSTED":
        return PaymentStatusPolicy(
            normalized_status=normalized,
            is_settled=True,
            requires_alert=False,
            alert_severity=None,
        )
    if normalized == "REVERSED":
        return PaymentStatusPolicy(
            normalized_status=normalized,
            is_settled=False,
            requires_alert=True,
            alert_severity="MEDIUM",
        )
    return PaymentStatusPolicy(
        normalized_status=normalized,
        is_settled=False,
        requires_alert=True,
        alert_severity="HIGH",
    )


def _payment_alert_id(payment_id: str) -> str:
    """Build a stable alert_id within AmlAlert.alert_id's 48-character column limit."""
    candidate = f"ALT-PL-{payment_id}"
    if len(candidate) <= 48:
        return candidate
    return f"ALT-PL-{hashlib.sha256(payment_id.encode()).hexdigest()[:32]}"


def _find_payment_alert(session: Session, payment_id: str) -> AmlAlert | None:
    """Locate an existing payment alert under either the stable ID or the legacy 8-char ID."""
    stable_id = _payment_alert_id(payment_id)
    alert = session.get(AmlAlert, stable_id)
    if alert is not None:
        return alert
    legacy_id = f"ALT-PL-{payment_id[:8]}"
    if legacy_id != stable_id:
        legacy = session.get(AmlAlert, legacy_id)
        if legacy is not None and payment_id in legacy.alert_summary:
            return legacy
    return None


def _upsert_payment_alert(
    session: Session,
    *,
    payment_id: str,
    account_id: str,
    amount_cents: int,
    policy: PaymentStatusPolicy,
    decline_reason: str | None,
    flagged_settled: bool,
    seen_alert_ids: set[str],
) -> None:
    """Maintain alert visibility for non-settled attempts and clear stale waiting alerts once posted."""
    existing = _find_payment_alert(session, payment_id)
    amount_str = f"EUR {amount_cents / 100.0:,.2f}"

    if not policy.is_settled:
        rule = f"PAYMENTS_LAB_{policy.normalized_status}"[:64]
        reason_text = decline_reason or "none"
        summary = (
            f"Java payments-lab payment {payment_id} of {amount_str} has status "
            f"{policy.normalized_status} (not settled; reason={reason_text})."
        )
        if existing is not None:
            existing.account_id = account_id
            existing.trigger_rule = rule
            existing.severity = policy.alert_severity or "HIGH"
            existing.alert_summary = summary
            return
        alert_id = _payment_alert_id(payment_id)
        if alert_id in seen_alert_ids:
            return
        seen_alert_ids.add(alert_id)
        session.add(
            AmlAlert(
                alert_id=alert_id,
                account_id=account_id,
                trigger_rule=rule,
                severity=policy.alert_severity or "HIGH",
                alert_summary=summary,
                created_at=datetime.now(UTC),
            )
        )
        return

    # Settled (POSTED): update any prior waiting/pending alert so it no longer says it waits.
    if existing is not None:
        existing.account_id = account_id
        existing.trigger_rule = "PAYMENTS_LAB_POSTED"
        existing.severity = "HIGH" if flagged_settled else "LOW"
        existing.alert_summary = (
            f"Java payments-lab payment {payment_id} of {amount_str} is now POSTED and settled."
        )
    elif flagged_settled:
        alert_id = _payment_alert_id(payment_id)
        if alert_id in seen_alert_ids:
            return
        seen_alert_ids.add(alert_id)
        session.add(
            AmlAlert(
                alert_id=alert_id,
                account_id=account_id,
                trigger_rule="PAYMENTS_LAB_POSTED",
                severity="HIGH",
                alert_summary=(
                    f"Java payments-lab payment {payment_id} of {amount_str} "
                    "is POSTED and flagged for AML review."
                ),
                created_at=datetime.now(UTC),
            )
        )


def _mark_legacy_unsettled_transaction(session: Session, payment_id: str) -> None:
    """Keep any previously stored row for an unsettled payment out of totals without deleting evidence."""
    existing_tx = session.get(Transaction, payment_id)
    if existing_tx is not None:
        existing_tx.typology = UNSETTLED_PAYMENT_TYPOLOGY
        existing_tx.is_flagged_aml = True


class JavaLedgerEntryItem(BaseModel):
    """Single statement posting item from payments-lab GET /v1/accounts/{accountId}/entries."""

    journal_entry_id: str = Field(alias="journalEntryId")
    kind: str  # FUNDING | TRANSFER | REVERSAL
    transfer_id: str | None = Field(default=None, alias="transferId")
    amount_minor: int = Field(alias="amountMinor")
    currency: str = "EUR"
    created_at: str = Field(alias="createdAt")

    model_config = {"populate_by_name": True}


class JavaLedgerTransferView(BaseModel):
    """Transfer representation from payments-lab GET /v1/transfers/{transferId}."""

    transfer_id: str = Field(alias="id")
    status: str  # POSTED | DECLINED | REVIEW_REQUIRED | REVERSED
    decline_reason: str | None = Field(default=None, alias="declineReason")
    source_account_id: str = Field(alias="sourceAccountId")
    destination_account_id: str = Field(alias="destinationAccountId")
    amount_minor: int = Field(alias="amountMinor")
    currency: str = "EUR"
    reference: str | None = None
    created_at: str = Field(alias="createdAt")

    model_config = {"populate_by_name": True}


class ExternalLedgerAccountView(BaseModel):
    """Read-only projection fetched from Java payments-lab (/v1/accounts/{accountId})."""

    account_id: str
    holder_name: str
    status: str
    balance_cents: int
    currency: str = "EUR"
    created_at: str | None = None
    postings: list[JavaLedgerEntryItem] = Field(default_factory=list)


class JavaLedgerReadOnlyClient:
    """HTTP client matching the OpenAPI 3.1 contract of Java 21 payments-lab (ledger_sentinel_ai)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.base_url = (base_url or settings.java_ledger_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.java_ledger_api_key
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def check_readiness(self) -> dict[str, Any]:
        """Check GET /health/ready on the Java payments-lab server."""
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(f"{self.base_url}/health/ready")
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

    def fetch_account_view(self, account_id: str, *, max_entries: int = 100) -> ExternalLedgerAccountView:
        """Fetch account balance/status and statement postings from Java payments-lab."""
        with httpx.Client(timeout=self.timeout_seconds, headers=self._headers()) as client:
            acct_resp = client.get(f"{self.base_url}/v1/accounts/{account_id}")
            acct_resp.raise_for_status()
            acct_data = acct_resp.json()

            items: list[JavaLedgerEntryItem] = []
            cursor: str | None = None
            while len(items) < max_entries:
                params: dict[str, Any] = {"limit": min(50, max_entries - len(items))}
                if cursor:
                    params["cursor"] = cursor
                entries_resp = client.get(
                    f"{self.base_url}/v1/accounts/{account_id}/entries",
                    params=params,
                )
                entries_resp.raise_for_status()
                page = entries_resp.json()
                for raw_item in page.get("items", []):
                    items.append(JavaLedgerEntryItem.model_validate(raw_item))
                cursor = page.get("nextCursor")
                if not cursor:
                    break

        resolved_id = str(acct_data.get("id") or acct_data.get("accountId") or account_id)
        balance_minor = int(
            acct_data.get("balanceMinor")
            if "balanceMinor" in acct_data
            else acct_data.get("balanceCents", 0)
        )
        return ExternalLedgerAccountView(
            account_id=resolved_id,
            holder_name=str(acct_data.get("holderName", f"payments-lab:{resolved_id[:8]}")),
            status=str(acct_data.get("status", "ACTIVE")),
            balance_cents=balance_minor,
            currency=str(acct_data.get("currency", "EUR")),
            created_at=acct_data.get("createdAt"),
            postings=items,
        )

    def fetch_transfer(self, transfer_id: str) -> JavaLedgerTransferView:
        """Fetch a single transfer from GET /v1/transfers/{transferId}."""
        with httpx.Client(timeout=self.timeout_seconds, headers=self._headers()) as client:
            resp = client.get(f"{self.base_url}/v1/transfers/{transfer_id}")
            resp.raise_for_status()
            return JavaLedgerTransferView.model_validate(resp.json())


def build_statement_posting_id(
    account_id: str,
    journal_entry_id: str,
    direction: str,
    amount_cents: int,
) -> str:
    """Derive a stable, position-independent posting ID within Posting.posting_id (64 chars).

    Java payments-lab's GET /v1/accounts/{accountId}/entries item payload carries
    journalEntryId, kind, transferId, amountMinor, currency, and createdAt without a
    separate postingId. Assuming a single journal entry does not hold two identical-direction,
    identical-amount postings for the same account, (account_id, journal_entry_id, direction,
    amount_cents) uniquely identifies each statement posting.
    """
    payload = f"{account_id}\x1f{journal_entry_id}\x1f{direction}\x1f{amount_cents}".encode()
    return f"PL-POST-{hashlib.sha256(payload).hexdigest()[:32]}"


def _pair_statement_reversals(postings: list[JavaLedgerEntryItem]) -> dict[str, str]:
    """Map each REVERSAL journal entry of a newest-first statement to the TRANSFER entry it undoes.

    The transfer id decides when both entries carry it. An older Java ledger does not return it:
    then the nearest earlier TRANSFER of exactly the opposite amount is taken, which gives the same
    totals even if several transfers have that amount. A reversal whose transfer is not in the
    statement stays out of the result.
    """
    pairs: dict[str, str] = {}
    open_transfers: list[JavaLedgerEntryItem] = []
    for entry in reversed(postings):
        kind = entry.kind.strip().upper()
        if kind == "TRANSFER":
            open_transfers.append(entry)
        elif kind == "REVERSAL":
            for candidate in reversed(open_transfers):
                if candidate.amount_minor != -entry.amount_minor:
                    continue
                if entry.transfer_id and candidate.transfer_id not in (None, "", entry.transfer_id):
                    continue
                pairs[entry.journal_entry_id] = candidate.journal_entry_id
                open_transfers.remove(candidate)
                break
    return pairs


def sync_account_view_into_finvigil(
    view: ExternalLedgerAccountView,
    *,
    transfers: list[JavaLedgerTransferView] | None = None,
    target_db_url: str | None = None,
) -> str:
    """Ingest a read-only Java payments-lab account + entries/transfers into FinVigil for AML investigation."""
    with session_scope(target_db_url, readonly=False) as session:
        known_accounts: set[str] = set()
        seen_alert_ids: set[str] = set()

        def _ensure_account(
            acct_id: str,
            *,
            holder_name: str,
            account_type: str = "RETAIL",
            country_code: str = "EU",
            kyc_tier: int = 1,
            account_age_days: int = 60,
            status: str = "ACTIVE",
            balance_cents: int = 0,
        ) -> Account | None:
            if acct_id in known_accounts:
                return session.get(Account, acct_id)
            acct = session.get(Account, acct_id)
            if acct is None:
                acct = Account(
                    account_id=acct_id,
                    holder_name=holder_name,
                    account_type=account_type,
                    country_code=country_code,
                    kyc_tier=kyc_tier,
                    account_age_days=account_age_days,
                    status=status,
                    balance_cents=balance_cents,
                    balance_eur=round(balance_cents / 100.0, 2),
                    created_at=datetime.now(UTC),
                )
                session.add(acct)
            known_accounts.add(acct_id)
            return acct

        existing = session.get(Account, view.account_id)
        if existing is None:
            _ensure_account(
                view.account_id,
                holder_name=view.holder_name,
                status=view.status,
                balance_cents=view.balance_cents,
            )
        else:
            existing.status = view.status
            existing.balance_cents = view.balance_cents
            existing.balance_eur = round(view.balance_cents / 100.0, 2)
            known_accounts.add(view.account_id)

        for sys_id, sys_name in (
            ("SYSTEM-FUNDING", "payments-lab SYSTEM Funding"),
            ("EXTERNAL-COUNTERPARTY", "payments-lab Counterparty"),
        ):
            _ensure_account(
                sys_id,
                holder_name=sys_name,
                account_type="CORPORATE",
                country_code="CY",
                kyc_tier=2,
                account_age_days=365,
            )

        # Map transfers if provided, otherwise synthesize from statement entries
        seen_tx_ids: set[str] = set()
        excluded_transfer_ids: set[str] = set()
        # Only a statement without transfer records needs its reversals matched by entry.
        reversal_pairs = {} if transfers else _pair_statement_reversals(view.postings)
        undone_entry_ids = set(reversal_pairs.values())
        entry_tx_ids = {e.journal_entry_id: e.transfer_id or e.journal_entry_id for e in view.postings}
        if transfers:
            for step_idx, tr in enumerate(transfers, start=100):
                for cp_id in (tr.source_account_id, tr.destination_account_id):
                    _ensure_account(
                        cp_id,
                        holder_name=f"payments-lab:{cp_id[:8]}",
                        country_code="CY" if cp_id != view.account_id else "EU",
                    )
                policy = classify_java_payment_status(tr.status)
                if not policy.is_settled:
                    excluded_transfer_ids.add(tr.transfer_id)
                    _mark_legacy_unsettled_transaction(session, tr.transfer_id)
                    _upsert_payment_alert(
                        session,
                        payment_id=tr.transfer_id,
                        account_id=tr.source_account_id,
                        amount_cents=tr.amount_minor,
                        policy=policy,
                        decline_reason=tr.decline_reason,
                        flagged_settled=False,
                        seen_alert_ids=seen_alert_ids,
                    )
                    continue

                is_drain = tr.source_account_id == view.account_id and tr.amount_minor >= 2_500_000
                flagged = (850_000 <= tr.amount_minor < 1_000_000) or is_drain
                existing_tx = session.get(Transaction, tr.transfer_id)
                if existing_tx is None and tr.transfer_id not in seen_tx_ids:
                    seen_tx_ids.add(tr.transfer_id)
                    session.add(
                        Transaction(
                            tx_id=tr.transfer_id,
                            step_hour=step_idx,
                            tx_type="CASH_OUT" if is_drain else "TRANSFER",
                            amount_cents=tr.amount_minor,
                            amount_eur=round(tr.amount_minor / 100.0, 2),
                            sender_account_id=tr.source_account_id,
                            receiver_account_id=tr.destination_account_id,
                            sender_old_balance_cents=tr.amount_minor + view.balance_cents,
                            sender_new_balance_cents=view.balance_cents,
                            receiver_old_balance_cents=0,
                            receiver_new_balance_cents=tr.amount_minor,
                            sender_old_balance=round((tr.amount_minor + view.balance_cents) / 100.0, 2),
                            sender_new_balance=round(view.balance_cents / 100.0, 2),
                            receiver_old_balance=0.0,
                            receiver_new_balance=round(tr.amount_minor / 100.0, 2),
                            counterparty_country="CY" if is_drain else "EU",
                            memo=tr.reference or f"payments-lab transfer ({policy.normalized_status})",
                            is_flagged_aml=flagged,
                            typology="PAYMENTS_LAB_TRANSFER",
                            created_at=datetime.now(UTC),
                        )
                    )
                elif existing_tx is not None and existing_tx.typology == UNSETTLED_PAYMENT_TYPOLOGY:
                    existing_tx.typology = "PAYMENTS_LAB_TRANSFER"
                    existing_tx.tx_type = "CASH_OUT" if is_drain else "TRANSFER"
                    existing_tx.amount_cents = tr.amount_minor
                    existing_tx.amount_eur = round(tr.amount_minor / 100.0, 2)
                    existing_tx.memo = (
                        tr.reference or f"payments-lab transfer ({policy.normalized_status})"
                    )
                    existing_tx.is_flagged_aml = flagged

                _upsert_payment_alert(
                    session,
                    payment_id=tr.transfer_id,
                    account_id=tr.source_account_id,
                    amount_cents=tr.amount_minor,
                    policy=policy,
                    decline_reason=tr.decline_reason,
                    flagged_settled=False,
                    seen_alert_ids=seen_alert_ids,
                )
        else:
            for step_idx, entry in enumerate(reversed(view.postings), start=100):
                if entry.kind.strip().upper() == "REVERSAL":
                    # An earlier version stored the reversal as money from outside.
                    _mark_legacy_unsettled_transaction(session, entry.journal_entry_id)
                    continue
                tx_id = entry.transfer_id or entry.journal_entry_id
                abs_cents = abs(entry.amount_minor)
                undone = entry.journal_entry_id in undone_entry_ids
                if undone:
                    _mark_legacy_unsettled_transaction(session, tx_id)
                    _upsert_payment_alert(
                        session,
                        payment_id=tx_id,
                        account_id=view.account_id,
                        amount_cents=abs_cents,
                        policy=classify_java_payment_status("REVERSED"),
                        decline_reason=None,
                        flagged_settled=False,
                        seen_alert_ids=seen_alert_ids,
                    )
                if tx_id in seen_tx_ids or session.get(Transaction, tx_id) is not None:
                    continue
                seen_tx_ids.add(tx_id)
                is_credit = entry.amount_minor > 0
                sender_id = "SYSTEM-FUNDING" if is_credit else view.account_id
                receiver_id = view.account_id if is_credit else "EXTERNAL-COUNTERPARTY"
                is_drain = (not is_credit) and abs_cents >= 2_500_000
                flagged = (850_000 <= abs_cents < 1_000_000) or is_drain
                session.add(
                    Transaction(
                        tx_id=tx_id,
                        step_hour=step_idx,
                        tx_type="CASH_OUT" if is_drain else "TRANSFER",
                        amount_cents=abs_cents,
                        amount_eur=round(abs_cents / 100.0, 2),
                        sender_account_id=sender_id,
                        receiver_account_id=receiver_id,
                        sender_old_balance_cents=abs_cents + view.balance_cents,
                        sender_new_balance_cents=view.balance_cents,
                        receiver_old_balance_cents=0,
                        receiver_new_balance_cents=abs_cents,
                        sender_old_balance=round((abs_cents + view.balance_cents) / 100.0, 2),
                        sender_new_balance=round(view.balance_cents / 100.0, 2),
                        receiver_old_balance=0.0,
                        receiver_new_balance=round(abs_cents / 100.0, 2),
                        counterparty_country="CY" if is_drain else "EU",
                        memo=f"payments-lab journal entry {entry.journal_entry_id} ({entry.kind})",
                        is_flagged_aml=flagged or undone,
                        typology=UNSETTLED_PAYMENT_TYPOLOGY if undone else "PAYMENTS_LAB_JOURNAL",
                        created_at=datetime.now(UTC),
                    )
                )

        # Reconstruct running balance from newest-first statement entries
        existing_postings = list(
            session.scalars(select(Posting).where(Posting.account_id == view.account_id)).all()
        )
        existing_by_id: dict[str, Posting] = {p.posting_id: p for p in existing_postings}
        existing_by_source: dict[tuple[str, str, int], Posting] = {
            (p.entry_id, p.direction, int(p.amount_cents)): p for p in existing_postings
        }

        running_cents = view.balance_cents
        seen_je_ids: set[str] = set()
        seen_posting_ids: set[str] = set()
        for entry in view.postings:
            # A matched reversal is a real movement: its posting hangs on the transfer it undoes.
            undone_entry_id = reversal_pairs.get(entry.journal_entry_id)
            tx_ref = entry_tx_ids[undone_entry_id or entry.journal_entry_id]
            if tx_ref in excluded_transfer_ids or (
                entry.kind.strip().upper() == "REVERSAL" and undone_entry_id is None
            ):
                running_cents -= entry.amount_minor
                continue
            direction = "CREDIT" if entry.amount_minor > 0 else "DEBIT"
            abs_cents = abs(entry.amount_minor)
            posting_id = build_statement_posting_id(
                view.account_id,
                entry.journal_entry_id,
                direction,
                abs_cents,
            )
            source_key = (entry.journal_entry_id, direction, abs_cents)
            existing_posting = existing_by_id.get(posting_id) or existing_by_source.get(source_key)

            if existing_posting is not None or posting_id in seen_posting_ids:
                if (
                    existing_posting is not None
                    and existing_posting.running_balance_cents != running_cents
                ):
                    existing_posting.running_balance_cents = running_cents
                    existing_posting.running_balance_eur = round(running_cents / 100.0, 2)
                running_cents -= entry.amount_minor
                continue

            seen_posting_ids.add(posting_id)
            if (
                entry.journal_entry_id not in seen_je_ids
                and session.get(JournalEntry, entry.journal_entry_id) is None
            ):
                seen_je_ids.add(entry.journal_entry_id)
                session.add(
                    JournalEntry(
                        entry_id=entry.journal_entry_id,
                        tx_id=tx_ref,
                        description=f"payments-lab {entry.kind}",
                        is_balanced=True,
                    )
                )
            new_posting = Posting(
                posting_id=posting_id,
                entry_id=entry.journal_entry_id,
                account_id=view.account_id,
                direction=direction,
                amount_cents=abs_cents,
                amount_eur=round(abs_cents / 100.0, 2),
                running_balance_cents=running_cents,
                running_balance_eur=round(running_cents / 100.0, 2),
            )
            session.add(new_posting)
            existing_by_id[posting_id] = new_posting
            existing_by_source[source_key] = new_posting
            running_cents -= entry.amount_minor

    return view.account_id


def sync_from_java_ledger_postgres(
    *,
    java_db_url: str | None = None,
    target_db_url: str | None = None,
) -> dict[str, int]:
    """Read accounts, postings, and payments from Java payments-lab PostgreSQL 18 (V1..V6 schema)."""
    source_url = java_db_url or settings.java_ledger_database_url
    engine = create_engine(source_url, future=True)

    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(text("SET TRANSACTION READ ONLY"))

        accounts_rows = conn.execute(
            text(
                """
                SELECT a.id, COALESCE(c.name, 'SYS-' || a.kind) AS holder_name,
                       a.kind, a.currency, a.status, a.balance_minor, a.created_at
                FROM accounts a
                LEFT JOIN callers c ON c.id = a.owner_id
                """
            )
        ).mappings().all()

        postings_rows = conn.execute(
            text(
                """
                SELECT p.id, p.journal_entry_id, p.account_id, p.currency, p.amount_minor,
                       je.kind AS entry_kind, je.created_at
                FROM postings p
                JOIN journal_entries je ON je.id = p.journal_entry_id
                ORDER BY p.id ASC
                """
            )
        ).mappings().all()

        payments_rows = conn.execute(
            text(
                """
                SELECT id, source_account_id, dest_account_id, currency, amount_minor,
                       reference, status, decline_reason, journal_entry_id, created_at
                FROM payments
                ORDER BY created_at ASC
                """
            )
        ).mappings().all()

    synced_accounts = 0
    synced_postings = 0
    synced_payments = 0

    with session_scope(target_db_url, readonly=False) as session:
        running_balances: dict[str, int] = {}
        seen_alert_ids: set[str] = set()
        for row in accounts_rows:
            acct_id = str(row["id"])
            bal_cents = int(row["balance_minor"])
            running_balances[acct_id] = 0
            existing_acct = session.get(Account, acct_id)
            if existing_acct is None:
                session.add(
                    Account(
                        account_id=acct_id,
                        holder_name=str(row["holder_name"]),
                        account_type="CORPORATE" if row["kind"] == "SYSTEM" else "RETAIL",
                        country_code="EU",
                        kyc_tier=3 if row["kind"] == "SYSTEM" else 1,
                        account_age_days=365 if row["kind"] == "SYSTEM" else 60,
                        status=str(row["status"]),
                        balance_cents=bal_cents,
                        balance_eur=round(bal_cents / 100.0, 2),
                        created_at=datetime.now(UTC),
                    )
                )
                synced_accounts += 1
            else:
                existing_acct.status = str(row["status"])
                existing_acct.balance_cents = bal_cents
                existing_acct.balance_eur = round(bal_cents / 100.0, 2)

        settled_payment_by_je_id: dict[str, str] = {}
        unsettled_je_ids: set[str] = set()
        seen_tx_ids: set[str] = set()
        for idx, pay in enumerate(payments_rows, start=200):
            tx_id = str(pay["id"])
            amt_cents = int(pay["amount_minor"])
            policy = classify_java_payment_status(str(pay["status"]))
            je_id_val = str(pay["journal_entry_id"]) if pay["journal_entry_id"] is not None else None
            decline_reason = str(pay["decline_reason"]) if pay["decline_reason"] is not None else None

            if not policy.is_settled:
                if je_id_val:
                    unsettled_je_ids.add(je_id_val)
                _mark_legacy_unsettled_transaction(session, tx_id)
                _upsert_payment_alert(
                    session,
                    payment_id=tx_id,
                    account_id=str(pay["source_account_id"]),
                    amount_cents=amt_cents,
                    policy=policy,
                    decline_reason=decline_reason,
                    flagged_settled=False,
                    seen_alert_ids=seen_alert_ids,
                )
                continue

            if je_id_val:
                settled_payment_by_je_id[je_id_val] = tx_id
            flagged_settled = amt_cents >= 900_000
            existing_tx = session.get(Transaction, tx_id)
            if existing_tx is None and tx_id not in seen_tx_ids:
                seen_tx_ids.add(tx_id)
                session.add(
                    Transaction(
                        tx_id=tx_id,
                        step_hour=idx,
                        tx_type="TRANSFER",
                        amount_cents=amt_cents,
                        amount_eur=round(amt_cents / 100.0, 2),
                        sender_account_id=str(pay["source_account_id"]),
                        receiver_account_id=str(pay["dest_account_id"]),
                        sender_old_balance_cents=amt_cents,
                        sender_new_balance_cents=0,
                        receiver_old_balance_cents=0,
                        receiver_new_balance_cents=amt_cents,
                        sender_old_balance=round(amt_cents / 100.0, 2),
                        sender_new_balance=0.0,
                        receiver_old_balance=0.0,
                        receiver_new_balance=round(amt_cents / 100.0, 2),
                        memo=str(pay["reference"] or f"payments-lab transfer ({policy.normalized_status})"),
                        is_flagged_aml=flagged_settled,
                        typology="PAYMENTS_LAB_LIVE",
                        created_at=datetime.now(UTC),
                    )
                )
                synced_payments += 1
            elif existing_tx is not None and existing_tx.typology == UNSETTLED_PAYMENT_TYPOLOGY:
                existing_tx.typology = "PAYMENTS_LAB_LIVE"
                existing_tx.amount_cents = amt_cents
                existing_tx.amount_eur = round(amt_cents / 100.0, 2)
                existing_tx.memo = str(
                    pay["reference"] or f"payments-lab transfer ({policy.normalized_status})"
                )
                existing_tx.is_flagged_aml = flagged_settled
                synced_payments += 1

            _upsert_payment_alert(
                session,
                payment_id=tx_id,
                account_id=str(pay["source_account_id"]),
                amount_cents=amt_cents,
                policy=policy,
                decline_reason=decline_reason,
                flagged_settled=flagged_settled,
                seen_alert_ids=seen_alert_ids,
            )

        # Pair debit and credit legs per journal entry so funding entries do not self-transfer.
        je_legs: dict[str, dict[str, str]] = {}
        for p_row in postings_rows:
            je_key = str(p_row["journal_entry_id"])
            legs = je_legs.setdefault(je_key, {})
            if int(p_row["amount_minor"]) < 0:
                legs["debit"] = str(p_row["account_id"])
            elif int(p_row["amount_minor"]) > 0:
                legs["credit"] = str(p_row["account_id"])

        seen_je_ids: set[str] = set()
        for p_row in postings_rows:
            acct_id = str(p_row["account_id"])
            je_id = str(p_row["journal_entry_id"])
            entry_kind = str(p_row["entry_kind"]).strip().upper()
            signed_cents = int(p_row["amount_minor"])
            running_balances[acct_id] = running_balances.get(acct_id, 0) + signed_cents

            # Skip postings belonging to reversed/unsettled payments or reversal entries
            # so reversed money is never counted twice in settled transactions.
            if je_id in unsettled_je_ids or entry_kind == "REVERSAL":
                continue

            posting_id = f"PG-POST-{p_row['id']}"
            if session.get(Posting, posting_id) is not None:
                continue

            abs_cents = abs(signed_cents)
            run_cents = running_balances[acct_id]
            if je_id not in seen_je_ids and session.get(JournalEntry, je_id) is None:
                seen_je_ids.add(je_id)
                linked_tx_id = settled_payment_by_je_id.get(je_id)
                if linked_tx_id is None:
                    linked_tx_id = je_id
                    if linked_tx_id not in seen_tx_ids and session.get(Transaction, linked_tx_id) is None:
                        seen_tx_ids.add(linked_tx_id)
                        legs = je_legs.get(je_id, {})
                        sender_id = legs.get("debit", acct_id)
                        receiver_id = legs.get("credit", acct_id)
                        session.add(
                            Transaction(
                                tx_id=linked_tx_id,
                                step_hour=150,
                                tx_type="CASH_IN" if entry_kind == "FUNDING" else "TRANSFER",
                                amount_cents=abs_cents,
                                amount_eur=round(abs_cents / 100.0, 2),
                                sender_account_id=sender_id,
                                receiver_account_id=receiver_id,
                                sender_old_balance_cents=abs_cents,
                                sender_new_balance_cents=0,
                                receiver_old_balance_cents=0,
                                receiver_new_balance_cents=abs_cents,
                                sender_old_balance=round(abs_cents / 100.0, 2),
                                sender_new_balance=0.0,
                                receiver_old_balance=0.0,
                                receiver_new_balance=round(abs_cents / 100.0, 2),
                                memo=f"payments-lab journal {p_row['entry_kind']}",
                                is_flagged_aml=False,
                                typology="PAYMENTS_LAB_JOURNAL",
                                created_at=datetime.now(UTC),
                            )
                        )
                session.add(
                    JournalEntry(
                        entry_id=je_id,
                        tx_id=linked_tx_id,
                        description=f"payments-lab {p_row['entry_kind']}",
                        is_balanced=True,
                    )
                )
            session.add(
                Posting(
                    posting_id=posting_id,
                    entry_id=je_id,
                    account_id=acct_id,
                    direction="CREDIT" if signed_cents > 0 else "DEBIT",
                    amount_cents=abs_cents,
                    amount_eur=round(abs_cents / 100.0, 2),
                    running_balance_cents=run_cents,
                    running_balance_eur=round(run_cents / 100.0, 2),
                )
            )
            synced_postings += 1

    return {
        "synced_accounts": synced_accounts,
        "synced_postings": synced_postings,
        "synced_payments": synced_payments,
    }
