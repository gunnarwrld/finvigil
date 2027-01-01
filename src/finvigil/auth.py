"""Authentication and case-binding verification for Human-in-the-Loop freeze approval."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from fastapi import Header, HTTPException

from finvigil.config import settings


def compute_case_file_hash(case_file: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest binding an approval to the exact CaseFile reviewed."""
    canonical_fields = {
        "case_id": case_file.get("case_id"),
        "account_id": case_file.get("account_id"),
        "risk_score": case_file.get("risk_score"),
        "model_version": case_file.get("model_version"),
        "cited_transaction_ids": sorted(str(x) for x in case_file.get("cited_transaction_ids", [])),
        "recommended_action": case_file.get("recommended_action"),
    }
    serialized = json.dumps(canonical_fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def verify_analyst_token(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str:
    """Authenticate Bearer token and return the verified analyst or officer identity."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing or malformed Authorization Bearer token.",
        )

    supplied_token = authorization.removeprefix("Bearer ").strip()
    if not supplied_token:
        raise HTTPException(status_code=401, detail="Empty Bearer token.")

    try:
        token_map: dict[str, str] = json.loads(settings.auth_tokens_json)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Invalid auth configuration.") from exc

    if not isinstance(token_map, dict) or any(
        not isinstance(identity, str)
        or not identity.split(":", 1)[-1].strip()
        or (":" in identity and not identity.startswith(("analyst:", "officer:")))
        for identity in token_map.values()
    ):
        raise HTTPException(status_code=500, detail="Invalid auth configuration.")

    for configured_token, identity in token_map.items():
        if hmac.compare_digest(supplied_token.encode("utf-8"), configured_token.encode("utf-8")):
            return identity

    raise HTTPException(
        status_code=401,
        detail="Invalid Bearer token.",
    )


def verify_compliance_officer_token(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str:
    """Unprefixed identities retain their original officer access."""
    identity = verify_analyst_token(authorization)
    if identity.startswith("analyst:"):
        raise HTTPException(status_code=403, detail="Officer access required.")
    return identity
