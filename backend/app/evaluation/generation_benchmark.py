"""Latency percentile and summary calculation helpers for RAG benchmarks."""

from __future__ import annotations

import math


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_vals[lo], 3)
    frac = rank - lo
    interp = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac
    return round(interp, 3)


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float | int]:
    if not latencies_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(latencies_ms),
        "min_ms": round(min(latencies_ms), 3),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "p50_ms": percentile(latencies_ms, 50.0),
        "p95_ms": percentile(latencies_ms, 95.0),
        "max_ms": round(max(latencies_ms), 3),
    }
