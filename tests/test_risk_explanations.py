import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from evals.runner import eval_gate_failures, explanation_consistent
from ml.features import FEATURE_NAMES
from sqlalchemy import select
from xgboost import Booster
from xgboost.sklearn import XGBClassifier

from finvigil.agents.graph import run_investigation
from finvigil.config import settings
from finvigil.db.models import Account
from finvigil.db.session import session_scope
from finvigil.tools import risk_model

# A fixed copy: CI trains ml/artifacts again, and scores then differ slightly between systems.
FIXED_MODEL = Path(__file__).parent / "fixtures" / "explained_model.json"


def test_all_seeded_scores_reconstruct(seeded_environment: str) -> None:
    with session_scope(seeded_environment, readonly=True) as session:
        ids = session.scalars(select(Account.account_id)).all()
    for aid in ids:
        result = risk_model.score_account_risk(aid, db_url=seeded_environment)
        assert result.explanation_method == "xgboost_treeshap"
        assert result.base_value is not None
        margin = result.base_value + sum(result.feature_contributions.values())
        assert abs(1 / (1 + math.exp(-margin)) - result.risk_score) < 1e-4


@pytest.mark.parametrize(
    ("values", "score", "signs", "leader"),
    [
        ([2, 400, 8, 0, 0.5, 0.4, 0, 0.9, 0.5], 0.8645, "0-0-0+0-+", "max_single_drain_ratio"),
        ([2, 400, 8, 3, 0.5, 0.3, 0, 0.9, 0.5], 0.8818, "0-0+0+0-+", "max_single_drain_ratio"),
        ([1, 60, 8, 0, 0.5, 0.05, 0, 0.9, 0.95], 0.0302, "0+0-0-0+-", "account_age_days"),
    ],
)
def test_probe(values: list[float], score: float, signs: str, leader: str) -> None:
    clf = XGBClassifier()
    clf.load_model(str(FIXED_MODEL))
    result = risk_model.explain_feature_vector(clf, dict(zip(FEATURE_NAMES, values, strict=True)))
    assert round(result.probability, 4) == score
    assert (
        "".join(
            "+" if v > 0 else "-" if v < 0 else "0" for v in result.feature_contributions.values()
        )
        == signs
    )
    assert result.reason_codes[0].feature == leader
    assert all(r.feature != "kyc_tier" and "Benign" not in r.text for r in result.reason_codes)
    assert [r.contribution for r in result.reason_codes] == sorted(
        [v for v in result.feature_contributions.values() if v > 0.05], reverse=True
    )[:3]


@pytest.mark.parametrize("aid", ["4471", "9201"])
def test_case_drivers(aid: str, seeded_environment: str, tmp_path: Path) -> None:
    state = run_investigation(
        f"Investigate {aid}",
        account_id=aid,
        case_id=f"why-{aid}",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "case.sqlite",
    )
    risk = state["risk_assessment"]
    case = state["case_file"]
    assert risk and case
    assert case["explanation_method"] == "xgboost_treeshap"
    assert explanation_consistent(case, risk)
    assert case["rule_indicators"] == risk["rule_indicators"]
    assert risk["top_risk_drivers"] == [r["text"] for r in case["reason_codes"]]
    if aid == "4471":
        assert case["recommended_action"] == "FREEZE_ACCOUNT"
        assert case["reason_codes"]
        assert any(line.startswith("Model driver") for line in case["key_findings"])
        assert any(line.startswith("Rule indicator") for line in case["key_findings"])
        assert not explanation_consistent({**case, "reason_codes": []}, risk)
        assert not explanation_consistent(
            {**case, "key_findings": ["Benign reserve retention"]}, risk
        )
    else:
        assert case["risk_score"] < 0.65


@pytest.mark.parametrize("raises", [True, False])
def test_failure_preserves_prediction(
    raises: bool, monkeypatch: pytest.MonkeyPatch, seeded_environment: str, tmp_path: Path
) -> None:
    expected = risk_model.score_account_risk("4471", db_url=seeded_environment)
    original = Booster.predict

    def broken(self: Booster, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("pred_contribs"):
            if raises:
                raise RuntimeError("explanation failure")
            return np.zeros((1, 1, len(FEATURE_NAMES) + 1))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Booster, "predict", broken)
    state = run_investigation(
        "Investigate 4471",
        account_id="4471",
        case_id="unavailable",
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "case.sqlite",
    )
    case = state["case_file"]
    assert case and case["risk_score"] == expected.risk_score
    assert case["recommended_action"] == "FREEZE_ACCOUNT"
    assert case["explanation_method"] == "unavailable" and not case["reason_codes"]
    assert "Model explanation unavailable for this score." in case["key_findings"]
    assert "Benign" not in str(case["key_findings"])
    assert not explanation_consistent(case, state["risk_assessment"] or {})
    assert eval_gate_failures(
        {
            "pass_rate": 1,
            "citation_support_rate": 1,
            "citation_support_min_rate": 1,
            "explanation_consistency_rate": 0.99,
        }
    )


def test_validation_metadata(seeded_environment: str) -> None:
    metadata = json.loads(settings.risk_model_path.with_name("model_metadata.json").read_text())
    importance = metadata["global_feature_importance_shap"]
    assert set(importance) == set(FEATURE_NAMES)
    assert importance["max_single_drain_ratio"] > 0
    assert importance["kyc_tier"] == 0
    assert any("kyc_tier" in line for line in metadata["shap_warnings"])
