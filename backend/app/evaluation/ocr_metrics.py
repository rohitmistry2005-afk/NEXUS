"""OCR quality evaluation metrics: Character Error Rate (CER) and Word Error Rate (WER)."""

from __future__ import annotations

from typing import Any


def _edit_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Standard Levenshtein edit distance over character or word token sequences."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute whitespace-normalized Character Error Rate (CER)."""
    ref = " ".join((reference or "").split())
    hyp = " ".join((hypothesis or "").split())
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = _edit_distance(ref, hyp)
    return round(dist / len(ref), 6)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute whitespace-tokenized Word Error Rate (WER)."""
    ref_words = (reference or "").split()
    hyp_words = (hypothesis or "").split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = _edit_distance(ref_words, hyp_words)
    return round(dist / len(ref_words), 6)


def summarize_ocr_evaluation(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate CER, WER, confidence, and latency statistics across evaluated OCR fixtures."""
    if not records:
        return {
            "total_cases": 0,
            "mean_cer": 0.0,
            "mean_wer": 0.0,
            "max_cer": 0.0,
            "max_wer": 0.0,
        }
    cers = [float(r["cer"]) for r in records]
    wers = [float(r["wer"]) for r in records]
    latencies = [float(r.get("latency_ms", 0.0)) for r in records]
    return {
        "total_cases": len(records),
        "mean_cer": round(sum(cers) / len(cers), 4),
        "mean_wer": round(sum(wers) / len(wers), 4),
        "max_cer": round(max(cers), 4),
        "max_wer": round(max(wers), 4),
        "exact_match_count": sum(1 for c in cers if c == 0.0),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }
