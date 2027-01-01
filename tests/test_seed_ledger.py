"""Tests for ledger seeding environment and non-destructive safeguards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from data.seed_ledger import seed_database
from sqlalchemy import create_engine, inspect, select, text

from finvigil.config import settings
from finvigil.db.models import Account, AuditActionLog, IdempotencyRecord, PolicyChunk
from finvigil.db.session import init_db, session_scope


def _seed_existing_records(db_url: str) -> None:
    """Create a small populated database with account, audit, and idempotency records."""
    init_db(db_url)
    with session_scope(db_url, readonly=False) as session:
        session.add(
            Account(
                account_id="CUST-KEEP-1",
                holder_name="Existing Customer",
                account_type="RETAIL",
                country_code="SE",
                kyc_tier=2,
                account_age_days=500,
                status="FROZEN",
                balance_cents=123_456,
                balance_eur=1234.56,
            )
        )
        session.add(
            IdempotencyRecord(
                idempotency_key="idem-keep-1",
                action_type="FREEZE_ACCOUNT",
                target_account_id="CUST-KEEP-1",
                case_id="CASE-KEEP-1",
                actor="officer:anna.lindqvist@nordea.example",
                request_fingerprint="a" * 64,
                response_payload_json='{"status":"FROZEN"}',
            )
        )
        session.add(
            AuditActionLog(
                action_id="ACT-KEEP-1",
                case_id="CASE-KEEP-1",
                account_id="CUST-KEEP-1",
                action_type="FREEZE_ACCOUNT",
                approved_by="officer:anna.lindqvist@nordea.example",
                case_file_sha256="b" * 64,
                idempotency_key="idem-keep-1",
                previous_status="ACTIVE",
                new_status="FROZEN",
                reason="Confirmed fraud.",
            )
        )


def test_seed_empty_local_database_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeding an empty local database works with the default call."""
    monkeypatch.setattr(settings, "environment", "local")
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    db_url = f"sqlite:///{tmp_path / 'empty.db'}"

    summary = seed_database(db_url=db_url, seed=42)

    assert summary["accounts"] > 500
    assert summary["transactions"] > 1500
    assert summary["policies"] >= 4
    with session_scope(db_url, readonly=True) as session:
        assert session.get(Account, "4471") is not None


def test_seed_refuses_populated_database_without_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary seeding refuses a populated database and leaves existing records intact."""
    monkeypatch.setattr(settings, "environment", "local")
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    db_url = f"sqlite:///{tmp_path / 'populated.db'}"
    _seed_existing_records(db_url)

    with pytest.raises(RuntimeError, match="reset"):
        seed_database(db_url=db_url, seed=42)

    with session_scope(db_url, readonly=True) as session:
        acct = session.get(Account, "CUST-KEEP-1")
        audit = session.get(AuditActionLog, "ACT-KEEP-1")
        idem = session.get(IdempotencyRecord, "idem-keep-1")
        assert acct is not None
        assert acct.status == "FROZEN"
        assert acct.balance_cents == 123_456
        assert audit is not None
        assert audit.case_id == "CASE-KEEP-1"
        assert idem is not None
        assert idem.case_id == "CASE-KEEP-1"
        assert session.get(Account, "4471") is None


def test_seed_checks_non_account_tables_before_init_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any populated managed table blocks seeding before init_db creates missing tables."""
    monkeypatch.setattr(settings, "environment", "local")
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    db_file = tmp_path / "partial.db"
    db_url = f"sqlite:///{db_file}"

    engine = create_engine(db_url, future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE audit_action_logs ("
                "action_id VARCHAR(64) PRIMARY KEY, "
                "case_id VARCHAR(64) NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO audit_action_logs (action_id, case_id) "
                "VALUES ('ACT-ONLY-1', 'CASE-ONLY-1')"
            )
        )

    with pytest.raises(RuntimeError, match="audit_action_logs"):
        seed_database(db_url=db_url, seed=42)

    table_names = set(inspect(engine).get_table_names())
    assert table_names == {"audit_action_logs"}


def test_seed_explicit_reset_replaces_populated_local_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit local reset replaces existing rows with the synthetic ledger."""
    monkeypatch.setattr(settings, "environment", "local")
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    db_url = f"sqlite:///{tmp_path / 'reset.db'}"
    _seed_existing_records(db_url)

    summary = seed_database(db_url=db_url, seed=42, reset=True)

    assert summary["accounts"] > 500
    assert summary["transactions"] > 1500
    with session_scope(db_url, readonly=True) as session:
        assert session.get(Account, "CUST-KEEP-1") is None
        assert session.get(AuditActionLog, "ACT-KEEP-1") is None
        assert session.get(IdempotencyRecord, "idem-keep-1") is None
        assert session.get(Account, "4471") is not None
        assert session.scalars(select(PolicyChunk)).all()


@pytest.mark.parametrize("environment", ["staging", "production", "qa", ""])
@pytest.mark.parametrize("reset", [False, True])
def test_seed_refuses_non_local_environments_before_touching_db(
    environment: str,
    reset: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging, production, and unknown environments reject seeding even with reset."""
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    db_file = tmp_path / "never_created.db"
    db_url = f"sqlite:///{db_file}"

    with pytest.raises(RuntimeError, match="local|test"):
        seed_database(db_url=db_url, seed=42, reset=reset)

    assert not db_file.exists()


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_seed_cli_refuses_hardened_environments_even_with_reset(
    environment: str,
    tmp_path: Path,
) -> None:
    """CLI exits non-zero with a clear message in staging and production even with --reset."""
    db_file = tmp_path / f"{environment}.db"
    env = os.environ.copy()
    env["FINVIGIL_ENVIRONMENT"] = environment
    env["FINVIGIL_AUTH_TOKENS_JSON"] = '{"tok-prod-only-999":"officer:prod.reviewer@example"}'
    env["FINVIGIL_DATABASE_URL"] = f"sqlite:///{db_file}"
    env["PYTHONPATH"] = f"src{os.pathsep}."

    res = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "data.seed_ledger", "--reset"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert res.returncode != 0
    assert environment in res.stderr.lower()
    assert not db_file.exists()


def test_seed_cli_refuses_populated_and_allows_explicit_reset(tmp_path: Path) -> None:
    """CLI refuses a populated local DB without --reset and reseeds when --reset is passed."""
    db_file = tmp_path / "cli_local.db"
    db_url = f"sqlite:///{db_file}"
    _seed_existing_records(db_url)

    env = os.environ.copy()
    env["FINVIGIL_ENVIRONMENT"] = "local"
    env["FINVIGIL_DATABASE_URL"] = db_url
    env["PYTHONPATH"] = f"src{os.pathsep}."

    refused = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "data.seed_ledger"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert refused.returncode != 0
    assert "reset" in refused.stderr.lower()

    with session_scope(db_url, readonly=True) as session:
        assert session.get(Account, "CUST-KEEP-1") is not None
        assert session.get(AuditActionLog, "ACT-KEEP-1") is not None
        assert session.get(IdempotencyRecord, "idem-keep-1") is not None

    reset_ok = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "data.seed_ledger", "--reset"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert reset_ok.returncode == 0
    with session_scope(db_url, readonly=True) as session:
        assert session.get(Account, "CUST-KEEP-1") is None
        assert session.get(Account, "4471") is not None
