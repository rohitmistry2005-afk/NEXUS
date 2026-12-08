"""Deterministic Reciprocal Rank Fusion (RRF) for heterogeneous retrieval channels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def reciprocal_rank_fusion(
    *,
    channels: Sequence[tuple[str, Sequence[dict[str, Any]], float]],
    k: int = 60,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse ranked evidence lists across incompatible score spaces via weighted RRF.

    score_RRF(d) = sum_{r in channels} w_r / (k + rank_r(d))
    where rank_r(d) is 1-based within each channel.
    """
    if k < 1:
        k = 60

    merged: dict[str, dict[str, Any]] = {}
    channel_ranks: dict[str, dict[str, int]] = {}
    rrf_totals: dict[str, float] = {}
    source_channels: dict[str, list[str]] = {}

    for channel_name, items, weight in channels:
        w = max(0.0, float(weight))
        if w <= 0.0 or not items:
            continue
        seen_in_channel: set[str] = set()
        rank_pos = 0
        for raw in items:
            cid = str(raw.get("chunk_id") or "")
            if not cid or cid in seen_in_channel:
                continue
            seen_in_channel.add(cid)
            rank_pos += 1
            contrib = w / float(k + rank_pos)
            rrf_totals[cid] = rrf_totals.get(cid, 0.0) + contrib
            channel_ranks.setdefault(cid, {})[channel_name] = rank_pos
            ch_list = source_channels.setdefault(cid, [])
            if channel_name not in ch_list:
                ch_list.append(channel_name)

            if cid not in merged:
                merged[cid] = dict(raw)
            else:
                # Preserve non-null provenance fields & dense score / qdrant point id when merging
                existing = merged[cid]
                if not existing.get("qdrant_point_id") and raw.get("qdrant_point_id"):
                    existing["qdrant_point_id"] = raw["qdrant_point_id"]
                if existing.get("dense_score") is None and raw.get("dense_score") is not None:
                    existing["dense_score"] = raw["dense_score"]
                if existing.get("bm25_score") is None and raw.get("bm25_score") is not None:
                    existing["bm25_score"] = raw["bm25_score"]
                if existing.get("model_version") == "fts5-unicode61" and raw.get("model_version"):
                    existing["model_version"] = raw["model_version"]
                    existing["model_revision"] = raw.get("model_revision", "")
                    existing["active_index_generation"] = raw.get(
                        "active_index_generation", existing.get("active_index_generation", 0)
                    )

    fused: list[dict[str, Any]] = []
    for cid, item in merged.items():
        ranks_for_item = channel_ranks[cid]
        best_rank = min(ranks_for_item.values())
        rrf_val = round(float(rrf_totals[cid]), 8)
        dense_r = ranks_for_item.get("dense")
        bm25_r = ranks_for_item.get("bm25")
        out = dict(item)
        out["retrieval_mode"] = "hybrid"
        out["retrieval_channels"] = list(source_channels[cid])
        out["dense_rank"] = dense_r
        out["bm25_rank"] = bm25_r
        out["rrf_score"] = rrf_val
        out["score"] = rrf_val
        out["_sort_best_rank"] = best_rank
        fused.append(out)

    fused.sort(
        key=lambda row: (
            -float(row["rrf_score"]),
            int(row["_sort_best_rank"]),
            str(row.get("source_id") or ""),
            str(row.get("chunk_id") or ""),
        )
    )

    for row in fused:
        row.pop("_sort_best_rank", None)

    limited = fused[:top_k] if top_k is not None else fused
    for idx, row in enumerate(limited, start=1):
        row["rank"] = idx
    return limited
