"""Production Compose must require the API configuration supplied by the operator."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_requires_external_auth_settings() -> None:
    compose = yaml.safe_load((ROOT / "infra/docker-compose.yml").read_text(encoding="utf-8"))
    environment = compose["services"]["finvigil-api"]["environment"]
    assert environment["FINVIGIL_ENVIRONMENT"] == "production"
    variable = "FINVIGIL_AUTH_TOKENS_JSON"
    binding = environment.get(variable, "")
    assert binding.startswith("${" + variable + ":?") and binding.endswith("}")
