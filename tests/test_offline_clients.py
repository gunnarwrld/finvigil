"""Exercise the HTTP clients without contacting a ledger or model provider."""

import json
from functools import partial
from unittest.mock import Mock

import httpx
import pytest

from finvigil.config import settings
from finvigil.ledger_client import JavaLedgerReadOnlyClient
from finvigil.llm import invoke_llm


@pytest.fixture
def http_handler(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handler = Mock()
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))
    return handler


def test_ledger_reads_paginated_account(http_handler: Mock) -> None:
    entry = {"kind": "FUNDING", "amountMinor": 125, "createdAt": "2026-01-01T00:00:00Z"}
    http_handler.side_effect = [
        httpx.Response(200, json={"id": "A", "balanceMinor": 250, "holderName": "Test"}),
        httpx.Response(
            200, json={"items": [dict(entry, journalEntryId="one")], "nextCursor": "next"}
        ),
        httpx.Response(200, json={"items": [dict(entry, journalEntryId="two")]}),
    ]
    ledger = JavaLedgerReadOnlyClient("https://ledger.invalid/", api_key="fixture")
    view = ledger.fetch_account_view("A", max_entries=2)
    assert view.balance_cents == 250
    assert view.holder_name == "Test"
    assert [(p.journal_entry_id, p.amount_minor) for p in view.postings] == [
        ("one", 125),
        ("two", 125),
    ]
    requests = [call.args[0] for call in http_handler.call_args_list]
    assert all(
        r.method == "GET" and r.headers["Authorization"] == "Bearer fixture" for r in requests
    )
    assert [(r.url.path, dict(r.url.params)) for r in requests] == [
        ("/v1/accounts/A", {}),
        ("/v1/accounts/A/entries", {"limit": "2"}),
        ("/v1/accounts/A/entries", {"limit": "1", "cursor": "next"}),
    ]


def test_ledger_propagates_missing_account(http_handler: Mock) -> None:
    http_handler.return_value = httpx.Response(404)
    ledger = JavaLedgerReadOnlyClient("https://ledger.invalid", api_key="")
    with pytest.raises(httpx.HTTPStatusError) as error:
        ledger.fetch_account_view("missing")
    assert error.value.response.status_code == 404
    assert error.value.request.url.path == "/v1/accounts/missing"
    assert "Authorization" not in error.value.request.headers
    http_handler.assert_called_once()


def test_offline_llm_never_requests_http(
    http_handler: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "llm_provider", "offline")
    result = invoke_llm(system_prompt="Check", user_prompt="Case 1", fallback_output="OK.")
    http_handler.assert_not_called()
    assert result.content == "OK."
    assert result.is_live_call is False
    assert (result.input_tokens, result.output_tokens) == (3, 2)


@pytest.mark.parametrize("status", [200, 503])
def test_llm_mock_provider(
    http_handler: Mock, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_base_url", "https://model.invalid/v1/")
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    http_handler.return_value = httpx.Response(
        status,
        json={
            "choices": [{"message": {"content": "<think>test</think> Review"}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 8},
        },
    )
    result = invoke_llm(system_prompt="Check", user_prompt="Case 1", fallback_output="OK.")
    http_handler.assert_called_once()
    request = http_handler.call_args.args[0]
    assert request.method == "POST"
    assert request.url == "https://model.invalid/v1/chat/completions"
    assert json.loads(request.content)["messages"] == [
        {"role": "system", "content": "Check"},
        {"role": "user", "content": "Case 1"},
    ]
    if status == 200:
        assert result.is_live_call is True
        assert result.content == "Review"
        assert result.reasoning_content == "test"
        assert (result.input_tokens, result.output_tokens) == (15, 8)
    else:
        assert result.is_live_call is False
        assert result.content == "OK."
        assert result.model_used == "test-model-fallback"
        assert (result.input_tokens, result.output_tokens) == (3, 2)
