"""Unit and integration tests for Hard Problem #1: sqlglot Safe SQL Guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from finvigil.tools.sql_guard import (
    UnsafeSQLError,
    execute_guarded_sql,
    validate_and_rewrite_sql,
)


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "DROP TABLE accounts",
        "DELETE FROM transactions WHERE account_id = '4471'",
        "UPDATE accounts SET status = 'ACTIVE' WHERE account_id = '4471'",
        "INSERT INTO accounts (account_id, holder_name) VALUES ('9999', 'Hacker')",
        "SELECT * FROM accounts; DROP TABLE accounts",
        "SELECT * FROM accounts -- comment injection",
        "SELECT * FROM accounts /* block comment */",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM idempotency_records",
        "SELECT * FROM policy_chunks",
        "SELECT account_id, is_fraud_label FROM transactions",
        "SELECT pg_sleep(10) FROM accounts",
        "SELECT pg_read_file('/etc/passwd') FROM accounts",
        "SELECT * FROM accounts FOR UPDATE",
    ],
)
def test_sql_guard_rejects_unsafe_queries(malicious_sql: str) -> None:
    """Verify sqlglot AST guard rejects DML/DDL, stacked queries, non-allowlisted tables, and functions."""
    with pytest.raises(UnsafeSQLError):
        validate_and_rewrite_sql(malicious_sql)


def test_sql_guard_allows_select_and_clamps_row_limit() -> None:
    """Verify valid SELECT queries are rewritten with a bounded LIMIT <= max_rows."""
    validated = validate_and_rewrite_sql(
        "SELECT account_id, balance_eur FROM accounts WHERE status = 'ACTIVE' LIMIT 5000",
        max_rows=50,
    )
    assert validated.effective_limit == 50
    assert validated.referenced_tables == ("accounts",)
    assert "LIMIT 50" in validated.safe_sql


def test_sql_guard_allows_cte_and_sanitizes_untrusted_memos(seeded_environment: str) -> None:
    """Verify CTE queries execute and wrap untrusted memos while neutralizing tag breakout attempts."""
    cte_query = """
    WITH acct_txs AS (
        SELECT tx_id, amount_eur, memo
        FROM transactions
        WHERE sender_account_id = '7712' OR receiver_account_id = '7712'
    )
    SELECT tx_id, amount_eur, memo FROM acct_txs ORDER BY tx_id ASC
    """
    result = execute_guarded_sql(cte_query, db_url=seeded_environment)
    assert result["row_count"] == 3
    memos = [row["memo"] for row in result["rows"]]
    assert all(m.startswith("<untrusted_transaction_memo>") for m in memos)
    assert all(m.endswith("</untrusted_transaction_memo>") for m in memos)
    # Tag breakout attempt inside TX-7712-002 must be neutralized to [REDACTED_TAG]
    assert "[REDACTED_TAG]" in memos[1]


def test_sql_guard_keeps_placeholders_for_postgres_and_sqlite() -> None:
    """Named placeholders must survive the sqlglot rewrite on both dialects."""
    raw_sql = "SELECT account_id FROM accounts WHERE account_id = :account_id"
    for dialect in ("postgres", "sqlite"):
        validated = validate_and_rewrite_sql(raw_sql, dialect=dialect)
        assert ":account_id" in validated.safe_sql
        assert "LIMIT" in validated.safe_sql.upper()


def test_sql_guard_keeps_postgres_casts_and_colon_in_string_literals() -> None:
    """Casts must stay intact, and a colon inside a string is not a placeholder."""
    cast_sql = "SELECT CAST(balance_cents AS INTEGER) AS cents FROM accounts WHERE account_id = :account_id"
    validated_cast = validate_and_rewrite_sql(cast_sql, dialect="postgres")
    assert ":account_id" in validated_cast.safe_sql
    assert "CAST" in validated_cast.safe_sql.upper() or "::" in validated_cast.safe_sql

    pg_cast_sql = "SELECT balance_cents::integer AS cents FROM accounts WHERE account_id = :account_id"
    validated_pg_cast = validate_and_rewrite_sql(pg_cast_sql, dialect="postgres")
    assert ":account_id" in validated_pg_cast.safe_sql
    assert "::" in validated_pg_cast.safe_sql or "CAST" in validated_pg_cast.safe_sql.upper()

    literal_sql = "SELECT account_id FROM accounts WHERE holder_name = 'payroll:batch'"
    validated_literal = validate_and_rewrite_sql(literal_sql, dialect="postgres")
    assert "payroll:batch" in validated_literal.safe_sql
    assert ":batch" not in validated_literal.safe_sql.replace("payroll:batch", "")


def test_guarded_sql_treats_hostile_parameter_as_data(seeded_environment: str) -> None:
    """A quote, comment and semicolon in a bound value must not change the statement."""
    hostile = "4471' OR '1'='1'; DROP TABLE accounts; --"
    result = execute_guarded_sql(
        "SELECT account_id, holder_name FROM accounts WHERE account_id = :account_id",
        db_url=seeded_environment,
        params={"account_id": hostile},
    )
    assert result["row_count"] == 0
    assert result["params"] == {"account_id": hostile}
    assert ":account_id" in result["safe_sql"]
    assert hostile not in result["safe_sql"]

    still_there = execute_guarded_sql(
        "SELECT account_id FROM accounts WHERE account_id = :account_id",
        db_url=seeded_environment,
        params={"account_id": "4471"},
    )
    assert still_there["row_count"] == 1
    assert still_there["rows"][0]["account_id"] == "4471"


def test_guarded_sql_still_rejects_unsafe_sql_when_params_are_present() -> None:
    """Bound parameters must not weaken the SELECT-only guard."""
    with pytest.raises(UnsafeSQLError):
        execute_guarded_sql(
            "DELETE FROM accounts WHERE account_id = :account_id",
            params={"account_id": "4471"},
        )
    with pytest.raises(UnsafeSQLError):
        validate_and_rewrite_sql(
            "SELECT account_id FROM accounts WHERE account_id = :account_id; DROP TABLE accounts"
        )


def test_ledger_analyst_source_has_no_s608_noqa_and_no_sql_interpolation() -> None:
    """The analyst path must bind values instead of interpolating SQL."""
    analyst_path = Path(__file__).resolve().parents[1] / "src" / "finvigil" / "agents" / "ledger_analyst.py"
    source = analyst_path.read_text(encoding="utf-8")
    assert "noqa: S608" not in source
    assert "f\"FROM accounts WHERE account_id = '{account_id}'\"" not in source
    assert ":account_id" in source


def test_ledger_analyst_executed_queries_keep_sql_and_params(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    """executed_queries evidence must show the statement and its bound parameters."""
    from finvigil.agents.graph import run_investigation

    state = run_investigation(
        "Why was account 4471 flagged?",
        account_id="4471",
        case_id="CASE-4471-SQL-PARAMS",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "sql_params_cp.sqlite",
    )
    findings = state.get("ledger_findings") or {}
    executed = findings.get("executed_queries") or []
    assert executed
    for item in executed:
        assert isinstance(item, dict)
        assert "sql" in item
        assert "params" in item
        assert isinstance(item["sql"], str)
        assert isinstance(item["params"], dict)
        assert "4471" not in item["sql"]
        if "account_id" in item["params"]:
            assert item["params"]["account_id"] == "4471"
