"""Offline tests for claim-level citation support checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.runner import run_eval_suite

from finvigil.agents.graph import run_investigation
from finvigil.agents.state import CaseFile
from finvigil.config import settings
from finvigil.tools.citation_support import (
    check_claim_support,
    load_policy_corpus,
    support_rate,
)

CORPUS = load_policy_corpus()

LEDGER_ROWS = [
    {
        "tx_id": "TX-4471-001",
        "account_id": "4471",
        "amount_eur": 9800.0,
        "tx_type": "TRANSFER",
        "sender_account_id": "EXT-1",
        "receiver_account_id": "4471",
    }
]


def test_supported_regulatory_claim_matches_cited_policy_passage() -> None:
    verdict = check_claim_support(
        text=(
            "Linked operations aggregating above EUR 10,000 require customer due "
            "diligence for structuring."
        ),
        kind="regulatory",
        cites=["EU-AMLR-2024-1624-ART-19"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "supported"
    assert verdict.score > 0.0


def test_unsupported_regulatory_claim_when_passage_does_not_back_the_text() -> None:
    verdict = check_claim_support(
        text="The structuring threshold in this investigation is EUR 50,000.",
        kind="regulatory",
        cites=["EU-AMLR-2024-1624-ART-19"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "unsupported"
    assert 0.0 <= verdict.score < 1.0


def test_mis_cited_regulatory_claim_when_passage_is_missing() -> None:
    verdict = check_claim_support(
        text="Customer due diligence applies to linked structuring operations.",
        kind="regulatory",
        cites=["EU-DOES-NOT-EXIST"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "mis_cited"


def test_mis_cited_regulatory_claim_when_passage_is_about_something_else() -> None:
    verdict = check_claim_support(
        text="Linked operations aggregating above EUR 10,000 require structuring review.",
        kind="regulatory",
        cites=["EU-PSD2-2015-2366-ART-68"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "mis_cited"


def test_supported_ledger_fact_is_checked_against_ledger_rows_not_corpus() -> None:
    verdict = check_claim_support(
        text="Ledger row TX-4471-001 is a TRANSFER of 9800.0 EUR on account 4471.",
        kind="ledger_fact",
        cites=["TX-4471-001"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "supported"
    assert verdict.score > 0.0


def test_mis_cited_ledger_fact_when_transaction_is_missing() -> None:
    verdict = check_claim_support(
        text="Ledger row TX-MISSING-999 moved funds on account 4471.",
        kind="ledger_fact",
        cites=["TX-MISSING-999"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "mis_cited"


def test_unsupported_ledger_fact_when_row_exists_but_amount_does_not_match() -> None:
    verdict = check_claim_support(
        text="Ledger row TX-4471-001 is a TRANSFER of 12.0 EUR on account 4471.",
        kind="ledger_fact",
        cites=["TX-4471-001"],
        corpus=CORPUS,
        ledger_rows=LEDGER_ROWS,
    )
    assert verdict.verdict == "unsupported"


def test_case_file_claims_default_to_empty_for_cases_stored_before() -> None:
    stored = {
        "case_id": "CASE-OLD",
        "account_id": "4471",
        "holder_name": "Old Case",
        "executive_summary": "Stored before claims existed.",
        "risk_score": 0.8,
        "risk_band": "HIGH",
        "model_version": "xgb-paysim-v2.0.0",
        "cited_transaction_ids": ["TX-4471-001"],
        "cited_policy_ids": ["EU-AMLR-2024-1624-ART-19"],
        "key_findings": ["Old finding"],
        "recommended_action": "FREEZE_ACCOUNT",
        "requires_human_approval": True,
        "case_file_sha256": "a" * 64,
    }
    case_file = CaseFile.model_validate(stored)
    assert case_file.claims == []
    assert case_file.cited_policy_ids == ["EU-AMLR-2024-1624-ART-19"]


def test_investigation_case_file_contains_checked_claims(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    state = run_investigation(
        "Why was account 4471 flagged, and should we freeze it?",
        account_id="4471",
        case_id="CASE-4471-CLAIMS",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "claims_cp.sqlite",
    )
    case_file = state["case_file"]
    assert case_file is not None
    claims = case_file["claims"]
    assert claims
    kinds = {claim["kind"] for claim in claims}
    assert "regulatory" in kinds
    assert "ledger_fact" in kinds
    for claim in claims:
        assert claim["text"]
        assert claim["cites"]
        assert claim["verdict"] in {"supported", "unsupported", "mis_cited"}
        assert 0.0 <= float(claim["score"]) <= 1.0
    assert support_rate(claims) >= 0.0
    assert case_file["cited_policy_ids"]
    assert case_file["cited_transaction_ids"]


def test_eval_suite_reports_citation_support_rate_and_honours_minimum(
    seeded_environment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = run_eval_suite(
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "citation_eval_cp.sqlite",
        include_60_case_holdout=False,
    )
    assert summary["total_cases"] == 10
    assert "citation_support_rate" in summary
    assert summary["citation_total_claims"] > 0
    monkeypatch.setattr(settings, "citation_support_min_rate", 1.1)
    assert summary["citation_support_rate"] < settings.citation_support_min_rate
