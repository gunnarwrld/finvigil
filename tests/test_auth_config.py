"""Tests for staging/production fail-closed auth token configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from finvigil.config import DEFAULT_DEMO_AUTH_TOKENS_JSON, Settings


def test_local_dev_allows_default_demo_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local development keeps the documented demo Bearer token defaults."""
    monkeypatch.delenv("FINVIGIL_ENVIRONMENT", raising=False)
    monkeypatch.delenv("FINVIGIL_AUTH_TOKENS_JSON", raising=False)

    local_settings = Settings(environment="local")
    assert local_settings.auth_tokens_json == DEFAULT_DEMO_AUTH_TOKENS_JSON
    assert "tok-nordea-aml-lead-991" in local_settings.auth_tokens_json


def test_test_environment_allows_default_demo_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The test environment keeps local-dev convenience demo tokens."""
    monkeypatch.delenv("FINVIGIL_AUTH_TOKENS_JSON", raising=False)

    test_settings = Settings(environment="test")
    assert test_settings.auth_tokens_json == DEFAULT_DEMO_AUTH_TOKENS_JSON


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_hardened_environments_reject_default_demo_tokens(
    environment: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging and production refuse to boot on the documented demo tokens."""
    monkeypatch.delenv("FINVIGIL_AUTH_TOKENS_JSON", raising=False)

    with pytest.raises(ValidationError, match="demo Bearer tokens"):
        Settings(environment=environment)  # type: ignore[arg-type]


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_hardened_environments_reject_unset_auth_tokens(
    environment: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging and production refuse to boot when auth tokens are unset."""
    monkeypatch.setenv("FINVIGIL_AUTH_TOKENS_JSON", "   ")

    with pytest.raises(ValidationError, match="must be set"):
        Settings(environment=environment)  # type: ignore[arg-type]


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_hardened_environments_accept_non_demo_tokens(
    environment: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging and production boot when environment-specific tokens are configured."""
    custom_tokens = '{"tok-prod-officer-778": "officer:prod.reviewer@example"}'
    monkeypatch.setenv("FINVIGIL_AUTH_TOKENS_JSON", custom_tokens)

    hardened_settings = Settings(environment=environment)  # type: ignore[arg-type]
    assert hardened_settings.auth_tokens_json == custom_tokens
