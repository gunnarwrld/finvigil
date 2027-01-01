"""Deterministic claim-level citation support checks.

This is a lexical overlap check against the fixed policy corpus or ledger rows.
It does not use a model or the network. It is not entailment.

Claims come from the case file itself: sentences of the executive summary and
entries of the key findings. The claim text is that sentence or entry, word for
word. A claim cites the policy ids and transaction ids named in its own text.

What it can see:
- whether a named policy id or transaction id exists
- whether a regulatory sentence shares tokens with the cited passage
- whether another corpus passage fits a regulatory sentence clearly better
- whether amounts in a sentence with transaction ids match the cited rows
- whether an inbound or outbound total matches the total computed from all rows

What it cannot see:
- paraphrase, implication, or legal interpretation
- whether a policy applies to the case: a sentence that quotes its policy scores high
- which of several policies named in one sentence backs it: they are read together
- whether a retrieved passage is the best authority for the case
- facts that are not written in the claim text or the cited source

What is not a claim with a source is left out of the rate:
- a sentence or finding that names no policy id and no transaction id, such as the
  quantitative drivers of the model and the prompt-injection warning
- the evidence lines about untrusted memo text

The case file and the eval report record how many statements were left out, so
the support rate is not a check of every sentence in the case file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from finvigil.config import PROJECT_ROOT

ClaimKind = Literal["regulatory", "ledger_fact"]
ClaimVerdictName = Literal["supported", "unsupported", "mis_cited"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TX_ID_RE = re.compile(r"\bTX-[A-Z0-9-]+\b")
_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+\b")
# Upper-case ids of this program that are not policies.
_OTHER_ID_PREFIXES = ("TX-", "ALT-")
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_EUR_AMOUNT_RE = re.compile(
    rf"(?:EUR|€)\s*({_NUMBER})|(?<![\w.,-])({_NUMBER})\s*(?:EUR|€)", re.IGNORECASE
)
# An amount without a currency: 39,450 or 39450.00, but not 5, 97.65% or 0.9492.
_PLAIN_AMOUNT_RE = re.compile(
    r"(?<![\w.,-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2})(?![\d,]|\s*%)"
)
_FLOW_TOTAL_RE = re.compile(
    rf"\b(inbound|outbound)(?:\s+totals?)?(?:\s+(?:is|was|of))?\s*:?\s*(?:EUR|€)\s*({_NUMBER})",
    re.IGNORECASE,
)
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
# Another passage must beat the cited one by this margin to count as clearly better.
_CLEARLY_BETTER_MARGIN = 0.08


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


def split_summary_sentences(text: str) -> list[str]:
    """Split an executive summary into sentences, keeping decimals intact."""
    stripped = text.strip()
    if not stripped:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(stripped) if part.strip()]


def named_transaction_ids(text: str) -> list[str]:
    """Return transaction ids named in the text, in order, without duplicates."""
    seen: set[str] = set()
    found: list[str] = []
    for tx_id in _TX_ID_RE.findall(text):
        if tx_id not in seen:
            seen.add(tx_id)
            found.append(tx_id)
    return found


def named_policy_ids(text: str) -> list[str]:
    """Return policy ids named in the text, in order, without duplicates.

    An id that is not in the corpus counts too, so that an invented one is found. It needs
    a digit or at least four parts: "HIGH-RISK" is a word, not an id.
    """
    found: list[str] = []
    for item in _ID_RE.findall(text):
        looks_like_id = any(char.isdigit() for char in item) or item.count("-") >= 3
        if looks_like_id and not item.startswith(_OTHER_ID_PREFIXES) and item not in found:
            found.append(item)
    return found


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _to_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _eur_amounts(text: str) -> list[float]:
    """Return amounts written with EUR or €."""
    return [_to_float(prefix or suffix) for prefix, suffix in _EUR_AMOUNT_RE.findall(text)]


def _amount_values(text: str) -> list[float]:
    """Return amounts of money. Ids, counts, percentages and scores are not amounts."""
    return _eur_amounts(text) + [_to_float(raw) for raw in _PLAIN_AMOUNT_RE.findall(text)]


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


def best_passage_sentence(about: str, chunk: dict[str, str]) -> str:
    """Return the sentence of a policy passage that shares most words with `about`."""
    sentences = split_summary_sentences(chunk.get("content", ""))
    return max(sentences, key=lambda item: len(_tokens(about) & _tokens(item)), default="")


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


def _row_amount(row: dict[str, Any]) -> float | None:
    if row.get("amount_eur") is not None:
        return float(row["amount_eur"])
    if row.get("amount_cents") is not None:
        return round(int(row["amount_cents"]) / 100.0, 2)
    return None


def ledger_flow_totals(
    ledger_rows: list[dict[str, Any]],
    account_id: str,
) -> tuple[float, float]:
    """Return inbound and outbound totals computed from all ledger rows."""
    inbound = 0.0
    outbound = 0.0
    for row in ledger_rows:
        amount = _row_amount(row)
        if amount is None:
            continue
        if str(row.get("receiver_account_id", "")) == account_id:
            inbound += amount
        if str(row.get("sender_account_id", "")) == account_id:
            outbound += amount
    return round(inbound, 2), round(outbound, 2)


def _amount_allowed(amount: float, allowed: list[float]) -> bool:
    return any(abs(amount - item) < 0.001 for item in allowed)


def _check_regulatory(
    text: str,
    cites: list[str],
    corpus: dict[str, dict[str, str]],
    ledger_rows: list[dict[str, Any]],
    account_id: str,
    flow_totals: tuple[float, float] | None = None,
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

    if best_other >= cited_score + _CLEARLY_BETTER_MARGIN and best_other >= _TOPIC_OVERLAP_MIN:
        return ClaimSupport("mis_cited", cited_score)
    if cited_score < _TOPIC_OVERLAP_MIN:
        return ClaimSupport("mis_cited", cited_score)

    inbound, outbound = (
        flow_totals if flow_totals is not None else ledger_flow_totals(ledger_rows, account_id)
    )
    case_amounts = [inbound, outbound]
    for row in ledger_rows:
        amount = _row_amount(row)
        if amount is not None:
            case_amounts.append(amount)
    cited_amounts = _eur_amounts(cited_text)
    for amount in _eur_amounts(text):
        if _amount_allowed(amount, cited_amounts):
            continue
        if _amount_allowed(amount, case_amounts):
            continue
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
    account_id: str,
    flow_totals: tuple[float, float] | None = None,
) -> ClaimSupport:
    if not cites:
        return ClaimSupport("mis_cited", 0.0)

    matched_rows: list[dict[str, Any]] = []
    for tx_id in cites:
        row = _row_for_tx(tx_id, ledger_rows)
        if row is None:
            return ClaimSupport("mis_cited", 0.0)
        matched_rows.append(row)

    score = _overlap_score(text, " ".join(_ledger_row_text(row) for row in matched_rows))
    inbound, outbound = (
        flow_totals if flow_totals is not None else ledger_flow_totals(ledger_rows, account_id)
    )
    row_amounts = [amount for row in matched_rows if (amount := _row_amount(row)) is not None]
    for amount in _amount_values(text):
        if not _amount_allowed(amount, [inbound, outbound, *row_amounts]):
            return ClaimSupport("unsupported", score)
    for direction, raw in _FLOW_TOTAL_RE.findall(text):
        party = "receiver_account_id" if direction.lower() == "inbound" else "sender_account_id"
        total = inbound if direction.lower() == "inbound" else outbound
        same_way = [
            amount
            for row in matched_rows
            if str(row.get(party, "")) == account_id and (amount := _row_amount(row)) is not None
        ]
        if not _amount_allowed(_to_float(raw), [total, *same_way]):
            return ClaimSupport("unsupported", score)
    return ClaimSupport("supported", score)


def check_claim_support(
    *,
    text: str,
    kind: ClaimKind,
    cites: list[str],
    corpus: dict[str, dict[str, str]],
    ledger_rows: list[dict[str, Any]],
    account_id: str = "",
    flow_totals: tuple[float, float] | None = None,
) -> ClaimSupport:
    """Return a deterministic support verdict for one claim.

    Regulatory claims are checked against the fixed policy corpus. Ledger facts
    are checked against ledger rows. This is lexical overlap only.
    """
    if kind == "regulatory":
        return _check_regulatory(text, cites, corpus, ledger_rows, account_id, flow_totals)
    if kind == "ledger_fact":
        return _check_ledger_fact(text, cites, ledger_rows, account_id, flow_totals)
    raise ValueError(f"Unknown claim kind: {kind}")


def support_rate(claims: list[dict[str, Any]]) -> float:
    """Return the share of claims whose verdict is supported."""
    if not claims:
        return 1.0
    supported = sum(1 for claim in claims if claim.get("verdict") == "supported")
    return round(supported / len(claims), 4)


def _claims_from_statement(
    text: str,
    *,
    corpus: dict[str, dict[str, str]],
    ledger_rows: list[dict[str, Any]],
    account_id: str,
    case_id: str,
    flow_totals: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    policy_ids = [item for item in named_policy_ids(text) if item != case_id]
    tx_ids = named_transaction_ids(text)
    if policy_ids:
        support = check_claim_support(
            text=text,
            kind="regulatory",
            cites=policy_ids,
            corpus=corpus,
            ledger_rows=ledger_rows,
            account_id=account_id,
            flow_totals=flow_totals,
        )
        claims.append(
            {
                "text": text,
                "kind": "regulatory",
                "cites": policy_ids,
                "verdict": support.verdict,
                "score": support.score,
            }
        )
    if tx_ids:
        support = check_claim_support(
            text=text,
            kind="ledger_fact",
            cites=tx_ids,
            corpus=corpus,
            ledger_rows=ledger_rows,
            account_id=account_id,
            flow_totals=flow_totals,
        )
        claims.append(
            {
                "text": text,
                "kind": "ledger_fact",
                "cites": tx_ids,
                "verdict": support.verdict,
                "score": support.score,
            }
        )
    return claims


def build_case_claims(
    *,
    executive_summary: str,
    key_findings: list[str],
    ledger_rows: list[dict[str, Any]],
    account_id: str,
    corpus: dict[str, dict[str, str]] | None = None,
    case_id: str = "",
    untrusted_evidence: Sequence[str] = (),
    flow_totals: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build claims from the case-file summary and findings, then check each one.

    Returns the claims and the number of statements left out. `untrusted_evidence` holds the
    findings that quote memo text: they report what a memo says and are not claims. The caller
    chooses the case id, which can look like a policy id, so it is passed in.
    """
    policy_corpus = corpus or load_policy_corpus()
    statements = split_summary_sentences(executive_summary) + [
        finding.strip() for finding in key_findings if finding.strip()
    ]
    claims: list[dict[str, Any]] = []
    omitted = 0
    for statement in statements:
        found = (
            []
            if statement in untrusted_evidence
            else _claims_from_statement(
                statement,
                corpus=policy_corpus,
                ledger_rows=ledger_rows,
                account_id=account_id,
                case_id=case_id,
                flow_totals=flow_totals,
            )
        )
        omitted += not found
        claims.extend(found)
    return claims, omitted
