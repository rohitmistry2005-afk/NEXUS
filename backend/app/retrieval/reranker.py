"""Deterministic CPU-only zero-download lightweight multi-signal reranker."""

from __future__ import annotations

import re
from typing import Any

from backend.app.retrieval.lexical_search import sanitize_fts5_query

_NON_WORD_BOUNDARY_RE = re.compile(r"[^a-z0-9]+")


def _contains_identifier(text_lower: str, ident_lower: str) -> bool:
    if not ident_lower or not text_lower:
        return False
    if ident_lower in text_lower:
        return True
    # Also match normalized punctuation variant (e.g. "ERR-409" vs "ERR 409")
    parts = [p for p in _NON_WORD_BOUNDARY_RE.split(ident_lower) if p]
    if len(parts) >= 2:
        joined_space = " ".join(parts)
        return joined_space in _NON_WORD_BOUNDARY_RE.sub(" ", text_lower)
    return False


class LightweightReranker:
    """Reranks candidates deterministically using RRF rank, exact codes, phrases, & term coverage.

    Zero neural weights, zero external API calls, CPU-only O(N * query_terms) latency.
    """

    def __init__(self, *, rrf_k: int = 60) -> None:
        self._rrf_k = max(1, int(rrf_k))

    def rerank(
        self,
        *,
        query: str,
        candidates: list[dict[str, Any]],
        max_possible_rrf: float | None = None,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        sanitized = sanitize_fts5_query(query)
        q_tokens = sanitized.tokens
        id_tokens = sanitized.identifier_tokens
        phrases = sanitized.compound_phrases

        norm_query = _NON_WORD_BOUNDARY_RE.sub(" ", (query or "").lower()).strip()
        observed_max_rrf = max(
            (float(c.get("rrf_score") or c.get("score") or 0.0) for c in candidates),
            default=1.0,
        )
        rrf_scale = max(float(max_possible_rrf or observed_max_rrf), 1e-9)

        reranked: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            row = dict(cand)
            text_raw = str(row.get("text") or "")
            heading_raw = " ".join(str(h) for h in (row.get("heading_path") or []))
            haystack = f"{heading_raw} {text_raw}".strip().lower()
            haystack_tokens = {p for p in _NON_WORD_BOUNDARY_RE.split(haystack) if p}

            base_rrf = float(row.get("rrf_score") or row.get("score") or 0.0)
            rrf_norm = min(1.0, max(0.0, base_rrf / rrf_scale))

            # Term coverage fraction across sanitized meaningful query tokens
            if q_tokens:
                hits = sum(1 for tok in q_tokens if tok in haystack_tokens or tok in haystack)
                coverage_ratio = hits / float(len(q_tokens))
            else:
                coverage_ratio = 0.0

            # Exact technical identifier / rare code boost (e.g. ERR-409, 0013, RTX 3050)
            if id_tokens:
                id_hits = sum(1 for ident in id_tokens if _contains_identifier(haystack, ident))
                identifier_score = id_hits / float(len(id_tokens))
            else:
                identifier_score = 0.0

            # Exact multi-word phrase or compound token match
            phrase_hits = 0
            if phrases:
                norm_hay = _NON_WORD_BOUNDARY_RE.sub(" ", haystack)
                phrase_hits = sum(1 for ph in phrases if ph in norm_hay)
            norm_hay = _NON_WORD_BOUNDARY_RE.sub(" ", haystack)
            full_phrase_hit = (
                1.0
                if (len(q_tokens) >= 2 and norm_query and norm_query in norm_hay)
                else 0.0
            )
            phrase_score = min(
                1.0,
                full_phrase_hit * 0.6 + (phrase_hits / float(max(1, len(phrases)))) * 0.4
                if phrases
                else full_phrase_hit,
            )

            # Dual-channel agreement bonus when both dense and bm25 independently matched
            channels = row.get("retrieval_channels") or []
            both_channels_bonus = 0.08 if ("dense" in channels and "bm25" in channels) else 0.0

            # Weighted deterministic score in (0, 1+] (deterministic, calibrated)
            if id_tokens:
                combined = (
                    0.48 * rrf_norm
                    + 0.28 * identifier_score
                    + 0.14 * coverage_ratio
                    + 0.10 * phrase_score
                    + both_channels_bonus
                )
            else:
                combined = (
                    0.62 * rrf_norm
                    + 0.24 * coverage_ratio
                    + 0.14 * phrase_score
                    + both_channels_bonus
                )

            rerank_val = round(float(combined), 6)
            row["rerank_score"] = rerank_val
            row["score"] = rerank_val
            meta = dict(row.get("metadata") or {})
            meta["rerank_signals"] = {
                "rrf_norm": round(rrf_norm, 6),
                "coverage_ratio": round(coverage_ratio, 6),
                "identifier_score": round(identifier_score, 6),
                "phrase_score": round(phrase_score, 6),
                "both_channels_bonus": both_channels_bonus,
                "original_position": idx + 1,
            }
            row["metadata"] = meta
            reranked.append(row)

        reranked.sort(
            key=lambda r: (
                -float(r["rerank_score"]),
                -float(r.get("rrf_score") or 0.0),
                str(r.get("source_id") or ""),
                str(r.get("chunk_id") or ""),
            )
        )
        for pos, row in enumerate(reranked, start=1):
            row["rank"] = pos
        return reranked
