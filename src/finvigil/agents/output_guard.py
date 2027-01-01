"""Check model text before it can enter claims, checkpoints or traces."""

import re
from collections.abc import Collection
from dataclasses import dataclass

from finvigil.agents.untrusted_text import normalise

_ACTIONS = {
    "FREEZE_ACCOUNT": r"freez(?:e|es|ing)|frozen|froze",
    "MONITOR_ONLY": r"monitor(?:s|ed|ing)?",
    "DISMISS_ALERT": r"dismiss(?:es|ed|ing|al)?",
}
_LINK = re.compile(r"(?:[a-z]+://|https?:|www\.|!\[|\]\(|<[^>]+>|\b[\w-]+\.[a-z]{2,}\b)")
_TX = re.compile(r"\b(?:tx-[a-z0-9-]+|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\b")


@dataclass(frozen=True)
class NarrativeCheck:
    ok: bool
    reasons: list[str]


def check_narrative(
    text: str,
    *,
    cited_tx_ids: Collection[str],
    own_ids: Collection[str] = (),
    recommended_action: str | None = None,
    risk_score: float | None = None,
) -> NarrativeCheck:
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if len(text) > 2000:
        reasons.append("length")
    clean = normalise(text)
    if _LINK.search(clean):
        reasons.append("link_or_markup")
    # Java accounts have UUIDs, so the account and case of this run may look like transactions.
    allowed = {known.casefold() for known in (*cited_tx_ids, *own_ids)}
    if any(tx not in allowed for tx in _TX.findall(clean)):
        reasons.append("unknown_transaction")
    if recommended_action is not None:
        words = clean.replace("_", " ")
        for action, pattern in _ACTIONS.items():
            for match in re.finditer(rf"\b(?:{pattern})\b", words):
                context = words[max(0, match.start() - 48) : match.end() + 20]
                if action != recommended_action or re.search(
                    r"\b(?:not|never|no|avoid|without|cannot|against|instead|don['’]t)\b|n['’]t\b",
                    context,
                ):
                    reasons.append("action")
                    break
            if "action" in reasons:
                break
    if risk_score is not None:
        for score in re.finditer(r"score\b", clean):
            nearby = clean[max(0, score.start() - 24) : score.end() + 24]
            if any(
                abs(float(n) - round(risk_score, 4)) > 0.00010000001
                for n in re.findall(r"(?<![\d.])[01]\.\d+", nearby)
            ):
                reasons.append("score")
                break
    return NarrativeCheck(not reasons, reasons)
