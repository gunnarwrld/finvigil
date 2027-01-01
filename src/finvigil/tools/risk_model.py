"""Deterministic XGBoost fraud/AML risk model client with point-in-time as_of_step cutoff."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Literal

import numpy as np
from ml.features import FEATURE_NAMES, REASON_CODE_TEXT, extract_account_features
from ml.train import train_and_register_model
from pydantic import BaseModel, Field
from xgboost import DMatrix
from xgboost.sklearn import XGBClassifier

from finvigil.config import settings
from finvigil.db.session import session_scope

_cached_model: XGBClassifier | None = None
_cached_path: Path | None = None


class ReasonCode(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: Literal["positive"]
    text: str


class Explanation(BaseModel):
    feature_contributions: dict[str, float] = Field(default_factory=dict)
    base_value: float | None = None
    explanation_method: Literal["xgboost_treeshap", "unavailable"] = "unavailable"
    reason_codes: list[ReasonCode] = Field(default_factory=list)


class ExplainedPrediction(Explanation):
    probability: float


def explain_feature_vector(clf: XGBClassifier, features: dict[str, float]) -> ExplainedPrediction:
    """Predict and explain one ordered row without accessing the ledger or model cache."""
    row = np.array([[features[name] for name in FEATURE_NAMES]], dtype=np.float32)
    probability = float(clf.predict_proba(row)[0, 1])
    try:
        matrix = DMatrix(row, feature_names=list(FEATURE_NAMES), nthread=1)
        values = clf.get_booster().predict(matrix, pred_contribs=True, strict_shape=True)[0, 0]
        base = float(values[-1])
        effects = dict(zip(FEATURE_NAMES, map(float, values[:-1]), strict=True))
        reconstructed = 1 / (1 + math.exp(-(base + sum(effects.values()))))
        if not math.isfinite(reconstructed) or abs(reconstructed - probability) >= 1e-4:
            return ExplainedPrediction(probability=probability)
        reasons = []
        for name, effect in sorted(effects.items(), key=lambda item: item[1], reverse=True)[:3]:
            if effect <= 0.05:
                break
            value = features[name]
            shown = f"{value:.2%}" if name.endswith("_ratio") else f"{value:g}"
            reasons.append(
                ReasonCode(
                    feature=name,
                    value=value,
                    contribution=effect,
                    direction="positive",
                    text=f"{REASON_CODE_TEXT[name][0]} (value {shown})",
                )
            )
        return ExplainedPrediction(
            probability=probability,
            base_value=base,
            feature_contributions=effects,
            explanation_method="xgboost_treeshap",
            reason_codes=reasons,
        )
    except Exception:
        # The prediction remains valid even when the explanation backend fails.
        return ExplainedPrediction(probability=probability)


class RiskScoreResult(Explanation):
    """Deterministic output from the versioned XGBoost risk model."""

    account_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    exceeds_freeze_threshold: bool
    freeze_threshold: float
    model_version: str
    as_of_step: int
    features: dict[str, float]
    rule_indicators: list[str] = Field(default_factory=list)
    top_risk_drivers: list[str]
    cited_transaction_ids: list[str]


def _load_xgb_model(artifact_path: Path | None = None) -> XGBClassifier:
    """Load or lazy-train the versioned XGBoost model artifact."""
    global _cached_model, _cached_path
    target = artifact_path or settings.risk_model_path
    if _cached_model is not None and _cached_path == target and target.exists():
        return _cached_model

    if not target.exists():
        train_and_register_model(artifact_path=target, log_to_mlflow=False)

    clf = XGBClassifier()
    clf.load_model(str(target))
    _cached_model = clf
    _cached_path = target
    return clf


def score_account_risk(
    account_id: str,
    *,
    as_of_step: int | None = None,
    db_url: str | None = None,
    artifact_path: Path | None = None,
) -> RiskScoreResult:
    """Compute point-in-time features from the ledger and evaluate the versioned XGBoost model."""
    clf = _load_xgb_model(artifact_path)

    with session_scope(db_url, readonly=True) as session:
        feat_vec = extract_account_features(session, account_id, as_of_step=as_of_step)

    prediction = explain_feature_vector(clf, feat_vec.features)
    if prediction.explanation_method == "unavailable":
        logging.getLogger(__name__).warning("XGBoost feature explanation unavailable")
    score = round(prediction.probability, 4)

    if score >= 0.85:
        band: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "CRITICAL"
    elif score >= settings.freeze_risk_threshold:
        band = "HIGH"
    elif score >= 0.35:
        band = "MEDIUM"
    else:
        band = "LOW"

    feats = feat_vec.features
    indicators: list[str] = []
    if feats["structuring_tx_count"] >= 2:
        indicators.append(
            f"Structuring/smurfing pattern: {int(feats['structuring_tx_count'])} sub-10k EUR transfers"
        )
    if feats["max_single_drain_ratio"] >= 0.70:
        indicators.append(
            f"Rapid balance depletion: max single outbound drain ratio {feats['max_single_drain_ratio']:.1%}"
        )
    if feats["high_risk_corridor_ratio"] >= 0.40:
        indicators.append(
            f"High-risk counterparty jurisdiction exposure ({feats['high_risk_corridor_ratio']:.1%} of txs)"
        )
    if feats["remaining_balance_ratio"] <= 0.20:
        indicators.append(
            f"Near-zero balance retention ({feats['remaining_balance_ratio']:.1%} remaining)"
        )
    if feats["kyc_tier"] <= 1.0 and feats["account_age_days"] < 150:
        indicators.append(
            f"Low KYC tier ({int(feats['kyc_tier'])}) on young account ({int(feats['account_age_days'])} days)"
        )

    return RiskScoreResult(
        account_id=account_id,
        risk_score=score,
        risk_band=band,
        exceeds_freeze_threshold=score >= settings.freeze_risk_threshold,
        freeze_threshold=settings.freeze_risk_threshold,
        model_version=settings.risk_model_version,
        as_of_step=feat_vec.max_step_hour,
        features=feats,
        rule_indicators=indicators,
        top_risk_drivers=[reason.text for reason in prediction.reason_codes],
        explanation_method=prediction.explanation_method,
        feature_contributions=prediction.feature_contributions,
        base_value=prediction.base_value,
        reason_codes=prediction.reason_codes,
        cited_transaction_ids=feat_vec.cited_tx_ids,
    )
