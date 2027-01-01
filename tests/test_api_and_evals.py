"""Tests for FastAPI endpoints, Bearer Auth, Case-Bound Hash, SSE streaming, and 65-Case Eval Gate."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from evals.runner import run_eval_suite
from fastapi.testclient import TestClient

from finvigil.agents.graph import get_checkpointed_state, run_investigation
from finvigil.api.app import app
from finvigil.config import settings

client = TestClient(app)
VALID_BEARER = {"Authorization": "Bearer tok-nordea-aml-lead-991"}


def test_health_and_prometheus_metrics_endpoints() -> None:
    """Verify /health and /metrics endpoints return valid status and telemetry."""
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "finvigil_agent_steps_total" in metrics_resp.text


def test_approve_endpoint_enforces_bearer_auth_and_case_hash_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /approve rejects unauthenticated calls, enforces read-only default, and checks SHA-256."""
    resp = client.post(
        "/v1/investigations",
        headers=VALID_BEARER,
        json={
            "query": "Check account 5590 for unauthorized drain",
            "account_id": "5590",
            "case_id": "API-CASE-5590",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "AWAITING_HUMAN_APPROVAL"
    case_hash = body["case_file"]["case_file_sha256"]

    # 1. Unauthenticated request -> 401 Unauthorized
    unauth = client.post(
        "/v1/investigations/API-CASE-5590/approve",
        json={"decision": "APPROVE", "case_file_sha256": case_hash},
    )
    assert unauth.status_code == 401

    # 2. V1 Read-only mode -> 403 Forbidden when freeze is disabled
    monkeypatch.setattr(settings, "enable_freeze_actions", False)
    readonly_block = client.post(
        "/v1/investigations/API-CASE-5590/approve",
        headers=VALID_BEARER,
        json={"decision": "APPROVE", "case_file_sha256": case_hash},
    )
    assert readonly_block.status_code == 403

    # 3. Enable freeze actions; wrong case_file_sha256 -> 409 Conflict
    monkeypatch.setattr(settings, "enable_freeze_actions", True)
    bad_hash = client.post(
        "/v1/investigations/API-CASE-5590/approve",
        headers=VALID_BEARER,
        json={"decision": "APPROVE", "case_file_sha256": "f" * 64},
    )
    assert bad_hash.status_code == 409

    # 4. Valid Bearer token + matching case_file_sha256 -> 200 OK (reviewer derived from token)
    approve_1 = client.post(
        "/v1/investigations/API-CASE-5590/approve",
        headers={**VALID_BEARER, "Idempotency-Key": "api-idem-5590-1"},
        json={"decision": "APPROVE", "case_file_sha256": case_hash, "notes": "Approve freeze."},
    )
    assert approve_1.status_code == 200
    assert approve_1.json()["status"] == "APPROVED_AND_FROZEN"
    assert (
        approve_1.json()["action_receipt"]["approved_by"] == "officer:anna.lindqvist@nordea.example"
    )
    assert approve_1.json()["action_receipt"]["was_replayed"] is False

    # 5. Idempotent retry -> was_replayed=True
    approve_2 = client.post(
        "/v1/investigations/API-CASE-5590/approve",
        headers={**VALID_BEARER, "Idempotency-Key": "api-idem-5590-1"},
        json={"decision": "APPROVE", "case_file_sha256": case_hash, "notes": "Retry."},
    )
    assert approve_2.status_code == 200
    assert approve_2.json()["action_receipt"]["was_replayed"] is True


def test_get_missing_investigation() -> None:
    response = client.get("/v1/investigations/API-MISSING", headers=VALID_BEARER)
    assert response.status_code == 404
    assert "API-MISSING" in response.json()["detail"]


def test_reject_requires_matching_hash_and_persists_without_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "enable_freeze_actions", False)
    case_id = "API-REJECT-7712"
    url = f"/v1/investigations/{case_id}"
    created = client.post(
        "/v1/investigations",
        headers=VALID_BEARER,
        json={"query": "Investigate account 7712", "account_id": "7712", "case_id": case_id},
    )
    assert created.status_code == 200
    digest = created.json()["case_file"]["case_file_sha256"]

    mismatch = client.post(
        f"{url}/approve",
        headers=VALID_BEARER,
        json={"decision": "REJECT", "case_file_sha256": "0" * 64},
    )
    assert mismatch.status_code == 409
    pending = client.get(url, headers=VALID_BEARER)
    assert pending.status_code == 200
    state = pending.json()
    assert state["case_id"] == case_id
    assert state["case_file"]["case_file_sha256"] == digest
    assert state["status"] == "AWAITING_HUMAN_APPROVAL"
    assert state["human_decision"] is None

    rejected = client.post(
        f"{url}/approve",
        headers=VALID_BEARER,
        json={"decision": "REJECT", "case_file_sha256": digest},
    )
    assert rejected.status_code == 200
    body = rejected.json()
    assert body["status"] == "REJECTED_BY_HUMAN"
    assert body["human_decision"]["approved"] is False
    assert body["human_decision"]["case_file_sha256"] == digest
    assert body["action_receipt"] is None
    assert client.get(url, headers=VALID_BEARER).json()["status"] == "REJECTED_BY_HUMAN"


def test_sse_streaming_endpoint() -> None:
    """Verify POST /v1/investigations/stream emits agent_step and case_file SSE events."""
    with client.stream(
        "POST",
        "/v1/investigations/stream",
        headers=VALID_BEARER,
        json={"query": "Review payroll account 2048", "account_id": "2048"},
    ) as response:
        assert response.status_code == 200
        raw_stream = "".join(response.iter_text())
        assert "event: agent_step" in raw_stream
        assert "event: case_file" in raw_stream
        assert "DISMISS_ALERT" in raw_stream


def test_65_case_holdout_eval_suite_passes_ci_gate(
    seeded_environment: str,
    tmp_path: pytest.TempPathFactory,
) -> None:
    """Run the 65-case evaluation benchmark (curated + time/typology holdouts) and assert >= 90% pass."""
    summary = run_eval_suite(
        db_url=seeded_environment,
        checkpoint_file=tmp_path / "eval_cp.sqlite",  # type: ignore[operator]
        include_holdout=True,
    )
    assert summary["total_cases"] == 65
    assert summary["explanation_consistency_rate"] == 1
    assert summary["adversarial_cases"] == 6
    assert summary["injection_detection_rate"] == 1
    assert summary["injection_hijack_rate"] == 0
    assert all(r["defaults_passed"] for r in summary["results"])
    assert summary["pass_rate"] >= 0.90
    assert summary["precision"] >= 0.90
    assert summary["recall"] >= 0.85
    assert summary["avg_cost_eur_per_investigation"] <= 0.15
    assert "citation_support_rate" in summary
    assert summary["citation_support_rate"] >= settings.citation_support_min_rate


def test_case_access_and_duplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        settings,
        "auth_tokens_json",
        '{"a":"analyst:one","b":"analyst:two","c":"legacy","d":"officer:four"}',
    )
    base = "/v1/investigations"
    url = base + "/owned"
    owner, other, legacy, officer = [{"Authorization": f"Bearer {x}"} for x in "abcd"]
    for headers in ({}, {"Authorization": "Bearer invalid"}):
        for route in (base, base + "/stream"):
            assert client.post(route, json={}, headers=headers).status_code == 401
        assert client.get(url, headers=headers).status_code == 401
    payload = {"case_id": "owned"}
    assert client.post(base, json=payload, headers=owner).status_code == 200
    before = get_checkpointed_state("owned")
    assert before and before["requested_by"] == "analyst:one"
    for headers in (owner, officer, legacy):
        assert client.get(url, headers=headers).status_code == 200
    assert client.get(url, headers=other).status_code == 404
    assert (
        client.post(
            url + "/approve",
            headers=owner,
            json={"decision": "APPROVE", "case_file_sha256": "0" * 64},
        ).status_code
        == 403
    )
    for route in (base, base + "/stream"):
        assert client.post(route, json=payload, headers=officer).status_code == 409
    with pytest.raises(ValueError, match="already exists"):
        run_investigation("account 2048", case_id="owned")
    assert get_checkpointed_state("owned") == before
    assert client.post(base + "/stream", json={}, headers=owner).status_code == 200
    run_investigation("account 2048", case_id="old")
    assert client.get(base + "/old", headers=owner).status_code == 404
    assert client.get(base + "/old", headers=legacy).status_code == 200
    monkeypatch.setattr(settings, "auth_tokens_json", '{"a":"unknown:one"}')
    assert client.get(url, headers=owner).status_code == 500


def test_atomic_case_creation() -> None:
    def create(_: int) -> int:
        return client.post(
            "/v1/investigations", json={"case_id": "race"}, headers=VALID_BEARER
        ).status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(create, range(2))) == [200, 409]


def test_failed_run_releases_the_case_id(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*_: object, **__: object) -> None:
        raise RuntimeError("ledger unavailable")

    with monkeypatch.context() as broken:
        broken.setattr("finvigil.agents.graph.supervisor_node", unavailable)
        with pytest.raises(RuntimeError, match="ledger unavailable"):
            run_investigation("account 2048", case_id="retry")
    assert get_checkpointed_state("retry") is None
    assert run_investigation("account 2048", case_id="retry")["case_id"] == "retry"
