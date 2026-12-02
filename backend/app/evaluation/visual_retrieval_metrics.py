"""Visual retrieval quality metrics wrapper built atop NEXUS retrieval metrics."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.generation_benchmark import summarize_latencies
from backend.app.evaluation.retrieval_metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)


def evaluate_visual_queries(
    cases: list[dict[str, Any]],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Aggregate Recall@K, Precision@K, MRR, nDCG@K, and latency over labelled visual queries."""
    if not cases:
        return {"total_queries": 0}

    metrics: dict[str, Any] = {
        "total_queries": len(cases),
        "mrr": round(
            sum(compute_mrr(c["ranked_ids"], set(c["relevant_ids"])) for c in cases) / len(cases),
            4,
        ),
    }
    for k in ks:
        rec = sum(
            compute_recall_at_k(c["ranked_ids"], set(c["relevant_ids"]), k) for c in cases
        ) / len(cases)
        prec = sum(
            compute_precision_at_k(c["ranked_ids"], set(c["relevant_ids"]), k) for c in cases
        ) / len(cases)
        ndcg = sum(
            compute_ndcg_at_k(c["ranked_ids"], set(c["relevant_ids"]), k) for c in cases
        ) / len(cases)
        metrics[f"recall@{k}"] = round(rec, 4)
        metrics[f"precision@{k}"] = round(prec, 4)
        metrics[f"ndcg@{k}"] = round(ndcg, 4)

    latencies = [float(c.get("latency_ms", 0.0)) for c in cases]
    metrics["latency_summary_ms"] = summarize_latencies(latencies)
    return metrics
