"""Idempotent ledger action API for account freeze execution after authenticated human approval."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from finvigil.db.models import Account, AuditActionLog, IdempotencyRecord
from finvigil.db.session import session_scope


class IdempotencyKeyReuseError(ValueError):
    """The key already belongs to a different decision."""


class InvalidCaseStateError(ValueError):
    """This case cannot accept a new decision."""


class AccountFreezeReceipt(BaseModel):
    """Receipt returned by an idempotent account freeze action."""

    action_id: str
    case_id: str
    account_id: str
    action_type: str = "FREEZE_ACCOUNT"
    previous_status: str
    new_status: str
    approved_by: str
    case_file_sha256: str
    idempotency_key: str
    was_replayed: bool = False
    executed_at: str


def build_idempotency_key(
    case_id: str,
    account_id: str,
    action_type: str = "FREEZE_ACCOUNT",
) -> str:
    """Generate a deterministic idempotency key from (case_id, account_id, action_type)."""
    raw = f"{case_id.strip()}::{account_id.strip()}::{action_type.strip().upper()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return f"idem-{account_id}-{digest}"


def execute_idempotent_freeze(
    *,
    case_id: str,
    account_id: str,
    approved_by: str,
    case_file_sha256: str,
    reason: str,
    idempotency_key: str | None = None,
    db_url: str | None = None,
) -> AccountFreezeReceipt:
    """Freeze a ledger account idempotently so retried agent/API calls cannot freeze twice."""
    return record_freeze_decision(
        case_id=case_id,
        account_id=account_id,
        approved_by=approved_by,
        case_file_sha256=case_file_sha256,
        reason=reason,
        idempotency_key=idempotency_key,
        db_url=db_url,
        approved=True,
    )


def record_freeze_decision(
    *,
    case_id: str,
    account_id: str,
    approved_by: str,
    case_file_sha256: str,
    reason: str,
    idempotency_key: str | None,
    db_url: str | None,
    approved: bool,
) -> AccountFreezeReceipt:
    """Commit a decision, its receipt and any account change in one transaction."""
    action = "FREEZE_ACCOUNT" if approved else "REJECT_FREEZE"
    key = idempotency_key or build_idempotency_key(case_id, account_id, action)
    payload = json.dumps([case_id, account_id, action, case_file_sha256], separators=(",", ":"))
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    def replay(record: IdempotencyRecord) -> AccountFreezeReceipt:
        if record.request_fingerprint != fingerprint:
            raise IdempotencyKeyReuseError("Idempotency key belongs to a different request.")
        receipt = AccountFreezeReceipt.model_validate_json(record.response_payload_json)
        receipt.was_replayed = True
        return receipt

    try:
        with session_scope(db_url) as session:
            if session.get_bind().dialect.name == "sqlite":
                session.execute(text("BEGIN IMMEDIATE"))
            account = session.get(Account, account_id, with_for_update=True)
            existing = session.get(IdempotencyRecord, key)
            if existing is not None:
                return replay(existing)
            if account is None:
                raise ValueError(f"Unknown account '{account_id}'.")
            # A ledger commit can survive a crash before the checkpoint commit.
            if (
                session.scalar(
                    select(IdempotencyRecord).where(IdempotencyRecord.case_id == case_id)
                )
                is not None
            ):
                raise InvalidCaseStateError("Case already decided.")

            previous = account.status
            if approved and previous != "FROZEN":
                account.status = "FROZEN"
            receipt = AccountFreezeReceipt(
                action_id=f"ACT-{uuid.uuid4().hex[:12].upper()}",
                case_id=case_id,
                account_id=account_id,
                action_type=action,
                previous_status=previous,
                new_status=account.status,
                approved_by=approved_by,
                case_file_sha256=case_file_sha256,
                idempotency_key=key,
                executed_at=datetime.now(UTC).isoformat(),
            )
            if not approved or previous != "FROZEN":
                session.add(
                    AuditActionLog(
                        **receipt.model_dump(exclude={"was_replayed", "executed_at"}),
                        reason=reason,
                    )
                )
            session.add(
                IdempotencyRecord(
                    idempotency_key=key,
                    action_type=action,
                    target_account_id=account_id,
                    case_id=case_id,
                    actor=approved_by,
                    request_fingerprint=fingerprint,
                    response_payload_json=receipt.model_dump_json(),
                )
            )
        return receipt
    except IntegrityError:
        # Different account locks can still race on the same unique key.
        with session_scope(db_url) as session:
            winner = session.get(IdempotencyRecord, key)
            if winner is None:
                raise
            return replay(winner)
