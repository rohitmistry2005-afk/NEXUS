"""Information retrieval evaluation metrics (Precision@K, Recall@K, MRR, NDCG@K)."""

from __future__ import annotations

import math


def compute_precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return round(hits / len(top_k), 4)


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & relevant_ids)
    return round(hits / len(relevant_ids), 4)


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return round(1.0 / idx, 4)
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        rel = 1.0 if item in relevant_ids else 0.0
        if rel > 0.0:
            dcg += rel / math.log2(idx + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)
