"""Answer faithfulness/F1 and abstention precision/recall metrics for RAG evaluation."""

from __future__ import annotations

import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CITATION_MARKER_RE = re.compile(r"\[E\d+\]")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "in",
        "on",
        "at",
        "to",
        "of",
        "and",
        "or",
        "for",
        "with",
        "by",
        "as",
        "from",
        "that",
        "this",
        "it",
    }
)


def _normalize_tokens(text: str) -> list[str]:
    cleaned = _CITATION_MARKER_RE.sub(" ", text or "").lower()
    tokens = _TOKEN_RE.findall(cleaned)
    return [t for t in tokens if t not in _STOPWORDS]


def compute_answer_token_f1(predicted: str, reference: str) -> float:
    """Compute token-level F1 score against a reference expected answer (content tokens)."""
    pred_tokens = _normalize_tokens(predicted)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def compute_token_overlap_recall(predicted: str, expected_keywords: list[str]) -> float:
    """Fraction of expected answer key terms found in the normalized prediction."""
    if not expected_keywords:
        return 1.0
    pred_lower = _CITATION_MARKER_RE.sub(" ", predicted or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in pred_lower)
    return round(hits / len(expected_keywords), 4)


def compute_abstention_metrics(
    outcomes: list[tuple[bool, bool]],
) -> dict[str, float | int]:
    """Compute abstention precision, recall, F1, and false-answer count.

    Args:
        outcomes: List of `(expected_abstain, predicted_abstain)` tuples.
    """
    tp = sum(1 for exp, pred in outcomes if exp and pred)
    fp = sum(1 for exp, pred in outcomes if (not exp) and pred)
    fn = sum(1 for exp, pred in outcomes if exp and (not pred))
    tn = sum(1 for exp, pred in outcomes if (not exp) and (not pred))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "true_abstentions": tp,
        "false_abstentions": fp,
        "missed_abstentions": fn,
        "answered_correctly_not_abstained": tn,
        "abstention_precision": round(precision, 4),
        "abstention_recall": round(recall, 4),
        "abstention_f1": round(f1, 4),
    }
