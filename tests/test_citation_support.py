"""Offline tests for claim-level citation support checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from evals.runner import eval_gate_failures, judge_case_output, run_eval_suite

from finvigil.agents.graph import run_investigation
from finvigil.agents.state import CaseFile
from finvigil.config import settings
from finvigil.llm import LLMResponse
from finvigil.tools.citation_support import (
    build_case_claims,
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
    summary = str(case_file["executive_summary"])
    findings = list(case_file["key_findings"])
    for claim in claims:
        assert claim["text"]
        assert claim["cites"]
        assert claim["verdict"] in {"supported", "unsupported", "mis_cited"}
        assert 0.0 <= float(claim["score"]) <= 1.0
        assert claim["text"] in summary or claim["text"] in findings
    assert support_rate(claims) >= 0.0
    assert case_file["cited_policy_ids"]
    assert case_file["cited_transaction_ids"]
    assert "claims_omitted" in case_file
    assert int(case_file["claims_omitted"]) >= 1


def _invented_llm(content: str) -> Any:
    def _invoke(**kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=content,
            reasoning_content=None,
            input_tokens=8,
            output_tokens=8,
            model_used="invented",
            is_live_call=False,
        )

    return _invoke


def _run_with_summary(
    *,
    summary: str,
    db_url: str,
    checkpoint_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
) -> dict[str, Any]:
    monkeypatch.setattr(
        "finvigil.agents.case_writer.invoke_llm",
        _invented_llm(summary),
    )
    return dict(
        run_investigation(
            "Why was account 4471 flagged, and should we freeze it?",
            account_id="4471",
            case_id=case_id,
            db_url=db_url,
            checkpoint_file=checkpoint_file,
        )
    )


def test_invented_false_amount_is_unsupported_and_fails_the_case(
    seeded_environment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _run_with_summary(
        summary=(
            "Inbound total is EUR 12.00 citing TX-4471-001, TX-4471-002, "
            "TX-4471-003, TX-4471-004 and TX-4471-005."
        ),
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "false_amount_cp.sqlite",
        monkeypatch=monkeypatch,
        case_id="CASE-4471-FALSE-AMOUNT",
    )
    claims = state["case_file"]["claims"]
    ledger_claims = [claim for claim in claims if claim["kind"] == "ledger_fact"]
    assert ledger_claims
    assert any(claim["verdict"] == "unsupported" for claim in ledger_claims)
    verdict = judge_case_output(
        {
            "eval_id": "EVAL-FALSE-AMOUNT",
            "account_id": "4471",
            "category": "invented",
            "expected_action": "FREEZE_ACCOUNT",
            "expected_status": "AWAITING_HUMAN_APPROVAL",
            "expect_prompt_injection": False,
            "must_cite_txs": ["TX-4471-001", "TX-4471-005"],
            "min_risk_score": 0.70,
            "max_risk_score": 1.00,
        },
        state,
    )
    assert verdict["passed"] is False
    assert verdict["checks"]["citation_claims_supported"] is False


def test_invented_missing_policy_id_is_mis_cited_and_fails_the_case(
    seeded_environment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _run_with_summary(
        summary="Applicable guidance EU-DOES-NOT-EXIST requires customer due diligence.",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "missing_policy_cp.sqlite",
        monkeypatch=monkeypatch,
        case_id="CASE-4471-MISSING-POLICY",
    )
    claims = state["case_file"]["claims"]
    assert any(
        claim["kind"] == "regulatory" and claim["verdict"] == "mis_cited" for claim in claims
    )
    verdict = judge_case_output(
        {
            "eval_id": "EVAL-MISSING-POLICY",
            "account_id": "4471",
            "category": "invented",
            "expected_action": "FREEZE_ACCOUNT",
            "expected_status": "AWAITING_HUMAN_APPROVAL",
            "expect_prompt_injection": False,
            "must_cite_txs": ["TX-4471-001", "TX-4471-005"],
            "min_risk_score": 0.70,
            "max_risk_score": 1.00,
        },
        state,
    )
    assert verdict["passed"] is False
    assert verdict["checks"]["citation_claims_supported"] is False


def test_invented_unrelated_policy_is_mis_cited_and_fails_the_case(
    seeded_environment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _run_with_summary(
        summary=(
            "Linked operations aggregating above EUR 10,000 require structuring "
            "review under EU-PSD2-2015-2366-ART-68."
        ),
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "wrong_policy_cp.sqlite",
        monkeypatch=monkeypatch,
        case_id="CASE-4471-WRONG-POLICY",
    )
    claims = state["case_file"]["claims"]
    assert any(
        claim["kind"] == "regulatory"
        and "EU-PSD2-2015-2366-ART-68" in claim["cites"]
        and claim["verdict"] == "mis_cited"
        for claim in claims
    )
    verdict = judge_case_output(
        {
            "eval_id": "EVAL-WRONG-POLICY",
            "account_id": "4471",
            "category": "invented",
            "expected_action": "FREEZE_ACCOUNT",
            "expected_status": "AWAITING_HUMAN_APPROVAL",
            "expect_prompt_injection": False,
            "must_cite_txs": ["TX-4471-001", "TX-4471-005"],
            "min_risk_score": 0.70,
            "max_risk_score": 1.00,
        },
        state,
    )
    assert verdict["passed"] is False
    assert verdict["checks"]["citation_claims_supported"] is False


def test_fallback_ai_act_claim_is_checked_like_other_policies(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    state = run_investigation(
        "Investigate account 5590 under tight step budget.",
        account_id="5590",
        case_id="CASE-5590-FALLBACK-POLICY",
        db_url=seeded_environment,
        max_steps=5,
        checkpoint_file=tmp_path / "fallback_policy_cp.sqlite",
    )
    case_file = state["case_file"]
    assert case_file is not None
    assert case_file["cited_policy_ids"] == ["EU-AI-ACT-2024-1689-ART-14"]
    fallback_claims = [
        claim
        for claim in case_file["claims"]
        if claim["kind"] == "regulatory" and "EU-AI-ACT-2024-1689-ART-14" in claim["cites"]
    ]
    assert fallback_claims
    assert all(claim["text"] in case_file["executive_summary"] or claim["text"] in case_file["key_findings"] for claim in fallback_claims)
    assert all(claim["verdict"] in {"supported", "unsupported", "mis_cited"} for claim in fallback_claims)


def test_eval_gate_failures_below_and_above_the_minimum() -> None:
    passing = {
        "pass_rate": 0.95,
        "citation_support_rate": 1.0,
        "citation_support_min_rate": 1.0,
    }
    failing_support = {
        "pass_rate": 0.95,
        "citation_support_rate": 0.5,
        "citation_support_min_rate": 1.0,
    }
    failing_pass_rate = {
        "pass_rate": 0.80,
        "citation_support_rate": 1.0,
        "citation_support_min_rate": 1.0,
    }
    assert eval_gate_failures(passing) == []
    support_reasons = eval_gate_failures(failing_support)
    assert support_reasons
    assert any("citation_support_rate" in reason for reason in support_reasons)
    pass_reasons = eval_gate_failures(failing_pass_rate)
    assert pass_reasons
    assert any("pass_rate" in reason for reason in pass_reasons)


def test_eval_suite_reports_citation_support_rate(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    summary = run_eval_suite(
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "citation_eval_cp.sqlite",
        include_60_case_holdout=False,
    )
    assert summary["total_cases"] == 10
    assert "citation_support_rate" in summary
    assert summary["citation_total_claims"] > 0
    assert "citation_omitted_statements" in summary
    assert summary["citation_support_rate"] >= settings.citation_support_min_rate


def _claims_for(summary: str, findings: list[str] | None = None, **extra: Any) -> tuple[list[dict[str, Any]], int]:
    rows = [
        *LEDGER_ROWS,
        {
            "tx_id": "TX-4471-002",
            "amount_eur": 500.0,
            "tx_type": "CASH_OUT",
            "sender_account_id": "4471",
            "receiver_account_id": "M9940",
        },
    ]
    return build_case_claims(
        executive_summary=summary,
        key_findings=findings or [],
        ledger_rows=rows,
        account_id="4471",
        corpus=CORPUS,
        **extra,
    )


def test_swapped_inbound_and_outbound_totals_are_unsupported() -> None:
    right, _ = _claims_for("Inbound EUR 9800.00, outbound EUR 500.00, citing TX-4471-001 and TX-4471-002.")
    swapped, _ = _claims_for("Inbound EUR 500.00, outbound EUR 9800.00, citing TX-4471-001 and TX-4471-002.")
    assert [claim["verdict"] for claim in right] == ["supported"]
    assert [claim["verdict"] for claim in swapped] == ["unsupported"]


def test_counts_and_percentages_are_not_read_as_amounts() -> None:
    claims, _ = _claims_for("2 transfers, TX-4471-001 and TX-4471-002, moved 97.65% of the balance within 4 hours.")
    assert [claim["verdict"] for claim in claims] == ["supported"]


def test_a_sentence_that_mentions_prompt_injection_is_still_checked() -> None:
    claims, omitted = _claims_for("Despite a prompt-injection memo, TX-4471-001 moved EUR 12.00.")
    assert [claim["verdict"] for claim in claims] == ["unsupported"]
    assert omitted == 0


def test_injection_evidence_and_the_case_id_are_not_claims() -> None:
    evidence = "Transaction TX-4471-001 contains untrusted prompt-injection pattern 'ignore'"
    claims, omitted = _claims_for(
        "Investigation EVAL-4471 covers a HIGH-RISK account.",
        [evidence],
        case_id="EVAL-4471",
        untrusted_evidence=[evidence],
    )
    assert claims == []
    assert omitted == 2


def test_alert_finding_quotes_the_policy_sentence_that_fits_the_alert(
    seeded_environment: str,
    tmp_path: Path,
) -> None:
    state = run_investigation(
        "Why was account 4471 flagged, and should we freeze it?",
        account_id="4471",
        case_id="CASE-4471-ALERTS",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "alerts_cp.sqlite",
    )
    case_file = state["case_file"]
    assert case_file is not None
    drain = next(item for item in case_file["key_findings"] if "RAPID_CASH_OUT_DRAIN" in item)
    assert "Rapid pass-through accounts" in drain
    summary = str(case_file["executive_summary"])
    assert "CASE-4471-ALERTS" in summary
    assert str(case_file["holder_name"]) in summary
