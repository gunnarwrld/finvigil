"""State transitions and ledger effects of officer decisions."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from data.seed_ledger import seed_database
from fastapi.testclient import TestClient
from sqlalchemy import select

from finvigil.agents.graph import build_investigation_graph
from finvigil.api.app import app
from finvigil.auth import compute_case_file_hash
from finvigil.config import settings
from finvigil.db.models import Account, AuditActionLog
from finvigil.db.session import session_scope

client = TestClient(app)
base = "/v1/investigations"
auth = {"Authorization": "Bearer reviewer"}


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    seed_database(db_url=url, seed=42)
    monkeypatch.setattr(settings, "database_url", url)
    monkeypatch.setattr(settings, "readonly_database_url", url)
    monkeypatch.setattr(settings, "checkpoint_db_path", tmp_path / "cases.sqlite")
    monkeypatch.setattr(settings, "auth_tokens_json", '{"reviewer":"officer:one","other":"two"}')
    monkeypatch.setattr(settings, "enable_freeze_actions", True)


def create(case: str, account: str = "4471") -> str:
    response = client.post(base, json={"case_id": case, "account_id": account}, headers=auth)
    assert response.status_code == 200
    return str(response.json()["case_file"]["case_file_sha256"])


def decide(case: str, digest: str, key: str, decision: str = "APPROVE") -> int:
    return client.post(
        f"{base}/{case}/approve",
        headers={**auth, "Idempotency-Key": key},
        json={"decision": decision, "case_file_sha256": digest, "notes": "checked"},
    ).status_code


@pytest.mark.parametrize("account", ["2048", "4471"])
def test_terminal_state(account: str) -> None:
    digest = create("closed", account)
    if account == "4471":
        assert decide("closed", digest, "reject", "REJECT") == 200
        with session_scope() as session:
            (row,) = session.scalars(select(AuditActionLog))
            assert (row.action_type, row.approved_by, row.reason) == (
                "REJECT_FREEZE",
                "officer:one",
                "checked",
            )
    before = client.get(base + "/closed", headers=auth).json()
    assert decide("closed", digest, "late") == 409
    assert client.get(base + "/closed", headers=auth).json() == before
    with session_scope() as session:
        target = session.get(Account, account)
        assert target and target.status == "ACTIVE"


def test_key_reuse() -> None:
    first = create("first")
    second = create("second", "5590")
    assert decide("first", first, "same") == 200
    assert decide("second", second, "same") == 422
    assert client.get(base + "/second", headers=auth).json()["status"] == "AWAITING_HUMAN_APPROVAL"
    with session_scope() as session:
        target = session.get(Account, "5590")
        assert target and target.status == "ACTIVE"
    assert decide("second", second, "different") == 200


@pytest.mark.parametrize("key", ["same", "different"])
def test_concurrent_decisions(key: str) -> None:
    digest = create("race")
    with ThreadPoolExecutor(2) as pool:
        results = sorted(pool.map(lambda k: decide("race", digest, k), ["same", key]))
    assert results == [200, 200 if key == "same" else 409]
    other = create("other")
    assert decide("other", other, "noop") == 200
    with session_scope() as session:
        (row,) = session.scalars(select(AuditActionLog))
        assert row.previous_status == "ACTIVE"


def test_four_eyes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "require_four_eyes", True)
    digest = create("dual")
    assert decide("dual", digest, "self") == 403
    assert (
        client.post(
            base + "/dual/approve",
            headers={"Authorization": "Bearer other"},
            json={"decision": "APPROVE", "case_file_sha256": digest},
        ).status_code
        == 200
    )


def test_full_case_hash() -> None:
    digest = create("full")
    case = client.get(base + "/full", headers=auth).json()["case_file"]
    assert compute_case_file_hash(dict(reversed(case.items()))) == digest
    assert compute_case_file_hash({**case, "case_file_sha256": "0" * 64}) == digest
    for field in case.keys() - {"case_file_sha256"}:
        edited = {**case, field: "edited"}
        assert compute_case_file_hash(edited) != digest, field
    case["claims"][0]["text"] += " edited"
    assert compute_case_file_hash(case) != digest


def test_saved_case_edit_invalidates_review() -> None:
    digest = create("edited")
    case = client.get(base + "/edited", headers=auth).json()["case_file"]
    case["executive_summary"] += " changed"
    graph = build_investigation_graph()
    graph.update_state(
        {"configurable": {"thread_id": "edited"}}, {"case_file": case}, as_node="case_writer"
    )
    assert decide("edited", digest, "stale") == 409
    assert decide("edited", compute_case_file_hash(case), "new") == 409
    with session_scope() as session:
        assert session.scalar(select(AuditActionLog)) is None


@pytest.mark.parametrize("version", [1, 2])
def test_prior_digest_requires_review(version: int) -> None:
    create("prior")
    case = client.get(base + "/prior", headers=auth).json()["case_file"]
    for field in ("case_file_sha256", "reason_codes", "explanation_method", "rule_indicators"):
        case.pop(field)
    if version == 1:
        case.pop("narrative_guard_passed")
        case.pop("narrative_guard_reasons")
    old = json.dumps({"hash_version": version, "case_file": case}, ensure_ascii=False,
                     sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(old.encode()).hexdigest()
    case["case_file_sha256"] = digest
    build_investigation_graph().update_state(
        {"configurable": {"thread_id": "prior"}}, {"case_file": case}, as_node="case_writer"
    )
    assert decide("prior", digest, "stale") == 409
