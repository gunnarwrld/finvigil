"""Deterministic claim-level citation support checks.

This is a lexical overlap check against the fixed policy corpus or ledger rows.
It does not use a model or the network.

What it can see:
- whether a cited policy chunk or transaction id exists
- whether the claim text shares tokens with the cited passage or ledger row
- whether numbers in the claim appear in the cited source

What it cannot see:
- paraphrase, implication, or legal interpretation
- whether a retrieved passage is the best authority for the case
- facts that are not written in the claim text or the cited source
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from finvigil.config import PROJECT_ROOT

ClaimKind = Literal["regulatory", "ledger_fact"]
ClaimVerdictName = Literal["supported", "unsupported", "mis_cited"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "this",
        "that",
        "with",
        "by",
        "from",
        "as",
        "be",
        "under",
        "its",
        "it",
    }
)

# Below this overlap the cited passage is treated as being about something else.
_TOPIC_OVERLAP_MIN = 0.18
# At or above this overlap, and with matching numbers, the claim is supported.
_SUPPORT_OVERLAP_MIN = 0.28


@dataclass(frozen=True)
class ClaimSupport:
    """Verdict for one claim citation check."""

    verdict: ClaimVerdictName
    score: float


def load_policy_corpus(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load the fixed AML policy corpus keyed by chunk_id."""
    corpus_path = path or (PROJECT_ROOT / "data" / "aml_policies.json")
    rows = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus: dict[str, dict[str, str]] = {}
    for row in rows:
        chunk_id = str(row["chunk_id"])
        corpus[chunk_id] = {
            "chunk_id": chunk_id,
            "section_title": str(row.get("section_title", "")),
            "keywords": str(row.get("keywords", "")),
            "content": str(row.get("content", "")),
        }
    return corpus


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _numbers(text: str) -> set[str]:
    values: set[str] = set()
    for raw in _NUMBER_RE.findall(text.replace(",", "")):
        if "." in raw:
            values.add(raw.rstrip("0").rstrip(".") if "." in raw else raw)
            values.add(str(float(raw)))
        else:
            values.add(raw)
            values.add(str(float(raw)))
    return values


def _overlap_score(claim_text: str, source_text: str) -> float:
    claim_tokens = _tokens(claim_text)
    if not claim_tokens:
        return 0.0
    source_tokens = _tokens(source_text)
    return round(len(claim_tokens & source_tokens) / len(claim_tokens), 4)


def _passage_text(chunk: dict[str, str]) -> str:
    return " ".join(
        [
            chunk.get("chunk_id", ""),
            chunk.get("section_title", ""),
            chunk.get("keywords", ""),
            chunk.get("content", ""),
        ]
    )


def _ledger_row_text(row: dict[str, Any]) -> str:
    parts = [
        str(row.get("tx_id", "")),
        str(row.get("tx_type", "")),
        str(row.get("amount_eur", "")),
        str(row.get("amount_cents", "")),
        str(row.get("sender_account_id", "")),
        str(row.get("receiver_account_id", "")),
        str(row.get("account_id", "")),
        str(row.get("memo", "")),
    ]
    return " ".join(parts)


def _check_regulatory(
    text: str,
    cites: list[str],
    corpus: dict[str, dict[str, str]],
) -> ClaimSupport:
    if not cites:
        return ClaimSupport("mis_cited", 0.0)

    cited_passages: list[str] = []
    for chunk_id in cites:
        chunk = corpus.get(chunk_id)
        if chunk is None:
            return ClaimSupport("mis_cited", 0.0)
        cited_passages.append(_passage_text(chunk))

    cited_text = " ".join(cited_passages)
    cited_score = _overlap_score(text, cited_text)
    best_other = 0.0
    cited_ids = set(cites)
    for chunk_id, chunk in corpus.items():
        if chunk_id in cited_ids:
            continue
        best_other = max(best_other, _overlap_score(text, _passage_text(chunk)))

    claim_numbers = _numbers(text)
    source_numbers = _numbers(cited_text)
    numbers_match = not claim_numbers or claim_numbers <= source_numbers

    if cited_score < _TOPIC_OVERLAP_MIN and best_other >= cited_score:
        return ClaimSupport("mis_cited", cited_score)
    if cited_score < _TOPIC_OVERLAP_MIN:
        return ClaimSupport("mis_cited", cited_score)
    if not numbers_match:
        return ClaimSupport("unsupported", cited_score)
    if cited_score >= _SUPPORT_OVERLAP_MIN:
        return ClaimSupport("supported", cited_score)
    return ClaimSupport("unsupported", cited_score)


def _row_for_tx(tx_id: str, ledger_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in ledger_rows:
        if str(row.get("tx_id", "")) == tx_id:
            return row
    return None


def _check_ledger_fact(
    text: str,
    cites: list[str],
    ledger_rows: list[dict[str, Any]],
) -> ClaimSupport:
    if not cites:
        return ClaimSupport("mis_cited", 0.0)

    matched_rows: list[dict[str, Any]] = []
    for tx_id in cites:
        row = _row_for_tx(tx_id, ledger_rows)
        if row is None:
            return ClaimSupport("mis_cited", 0.0)
        matched_rows.append(row)

    source_text = " ".join(_ledger_row_text(row) for row in matched_rows)
    score = _overlap_score(text, source_text)
    claim_numbers = _numbers(text)
    source_numbers = _numbers(source_text)
    # Account ids and tx ids contain digits; compare the amount-like numbers that
    # also appear as standalone values in the claim.
    amount_numbers = {n for n in claim_numbers if "." in n or float(n) >= 100}
    source_amounts = {n for n in source_numbers if "." in n or float(n) >= 100}
    if amount_numbers and not amount_numbers <= source_amounts:
        return ClaimSupport("unsupported", score)

    cited_ids_in_text = all(tx_id.lower() in text.lower() for tx_id in cites)
    if cited_ids_in_text and score >= _TOPIC_OVERLAP_MIN:
        return ClaimSupport("supported", max(score, _SUPPORT_OVERLAP_MIN))
    if score >= _SUPPORT_OVERLAP_MIN:
        return ClaimSupport("supported", score)
    return ClaimSupport("unsupported", score)


def check_claim_support(
    *,
    text: str,
    kind: ClaimKind,
    cites: list[str],
    corpus: dict[str, dict[str, str]],
    ledger_rows: list[dict[str, Any]],
) -> ClaimSupport:
    """Return a deterministic support verdict for one claim.

    Regulatory claims are checked against the fixed policy corpus. Ledger facts
    are checked against ledger rows. This is lexical overlap only.
    """
    if kind == "regulatory":
        return _check_regulatory(text, cites, corpus)
    if kind == "ledger_fact":
        return _check_ledger_fact(text, cites, ledger_rows)
    raise ValueError(f"Unknown claim kind: {kind}")


def support_rate(claims: list[dict[str, Any]]) -> float:
    """Return the share of claims whose verdict is supported."""
    if not claims:
        return 1.0
    supported = sum(1 for claim in claims if claim.get("verdict") == "supported")
    return round(supported / len(claims), 4)


def _first_sentence(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    for sep in (". ", ".\n"):
        if sep in stripped:
            return stripped.split(sep, 1)[0].strip() + "."
    return stripped


def build_case_claims(
    *,
    cited_policy_ids: list[str],
    cited_transaction_ids: list[str],
    policy_citations: list[dict[str, Any]],
    ledger_rows: list[dict[str, Any]],
    account_id: str,
    corpus: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Build per-claim citations from the case writer inputs and check each one."""
    policy_corpus = corpus or load_policy_corpus()
    citations_by_id = {
        str(item["chunk_id"]): item for item in policy_citations if "chunk_id" in item
    }
    claims: list[dict[str, Any]] = []

    for chunk_id in cited_policy_ids:
        chunk = policy_corpus.get(chunk_id) or citations_by_id.get(chunk_id) or {}
        title = str(chunk.get("section_title") or chunk_id)
        excerpt = _first_sentence(str(chunk.get("content") or ""))
        text = f"{title}. {excerpt}".strip()
        support = check_claim_support(
            text=text,
            kind="regulatory",
            cites=[chunk_id],
            corpus=policy_corpus,
            ledger_rows=ledger_rows,
        )
        claims.append(
            {
                "text": text,
                "kind": "regulatory",
                "cites": [chunk_id],
                "verdict": support.verdict,
                "score": support.score,
            }
        )

    rows_by_id = {str(row.get("tx_id")): row for row in ledger_rows}
    for tx_id in cited_transaction_ids:
        row = rows_by_id.get(tx_id)
        if row is None:
            text = f"Ledger row {tx_id} is cited for account {account_id}."
        else:
            text = (
                f"Ledger row {tx_id} is a {row.get('tx_type', 'UNKNOWN')} of "
                f"{row.get('amount_eur', '')} EUR on account {account_id}."
            )
        support = check_claim_support(
            text=text,
            kind="ledger_fact",
            cites=[tx_id],
            corpus=policy_corpus,
            ledger_rows=ledger_rows,
        )
        claims.append(
            {
                "text": text,
                "kind": "ledger_fact",
                "cites": [tx_id],
                "verdict": support.verdict,
                "score": support.score,
            }
        )
    return claims
