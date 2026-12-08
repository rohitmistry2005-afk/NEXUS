"""Hybrid Retrieval Engine combining dense vector search, FTS5 BM25, RRF, rerank, & dedup."""

from __future__ import annotations

import time
from typing import Any, Literal

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationError, VisualModelUnavailableError
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.structured_data import StructuredTable
from backend.app.database.models.visual_asset import VisualVectorReference
from backend.app.database.session import DatabaseManager
from backend.app.ml.model_download import verify_local_visual_model
from backend.app.retrieval.evidence_deduplicator import ModalityAwareDeduplicator
from backend.app.retrieval.lexical_search import LexicalSearchService, validate_retrieval_scope
from backend.app.retrieval.reranker import LightweightReranker
from backend.app.retrieval.rrf_fusion import reciprocal_rank_fusion
from backend.app.retrieval.semantic_search import SemanticRetriever
from backend.app.retrieval.table_search import TableSearchService
from backend.app.retrieval.visual_search import VisualRetriever


class HybridSearchService:
    """Coordinates dense MiniLM + SQLite FTS5 BM25 + RRF + lightweight rerank + dedup."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        dense_retriever: SemanticRetriever,
        lexical_retriever: LexicalSearchService | None = None,
        visual_retriever: VisualRetriever | None = None,
        table_search_service: TableSearchService | None = None,
        resource_guard: ResourceGuard | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._dense = dense_retriever
        self._lexical = lexical_retriever or LexicalSearchService(
            settings=settings, db=db, resource_guard=resource_guard
        )
        self._visual = visual_retriever
        self._tables = table_search_service
        self._reranker = LightweightReranker(rrf_k=settings.rrf_k)
        self._deduplicator = ModalityAwareDeduplicator(
            text_overlap_threshold=settings.hybrid_dedup_text_overlap_threshold,
            temporal_overlap_ratio=settings.hybrid_dedup_temporal_overlap_ratio,
        )

    def _has_published_visuals(
        self, *, knowledge_base_id: str | None, source_ids: list[str] | None
    ) -> bool:
        if self._visual is None or not self._settings.vision_enabled:
            return False
        vis_store = getattr(self._visual, "_vector_store", None)
        if vis_store is not None:
            try:
                if vis_store.count_points(self._settings.qdrant_visual_collection_name) == 0:
                    return False
            except Exception:
                return True
        with self._db.session_scope() as session:
            stmt = select(VisualVectorReference.id).where(
                VisualVectorReference.index_status == "PUBLISHED"
            )
            if knowledge_base_id:
                stmt = stmt.where(VisualVectorReference.knowledge_base_id == knowledge_base_id)
            if source_ids:
                stmt = stmt.where(VisualVectorReference.source_id.in_(source_ids))
            return session.scalar(stmt.limit(1)) is not None

    def search(
        self,
        *,
        query: str,
        mode: Literal["hybrid", "dense", "lexical"] | None = None,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        modalities: list[str] | None = None,
        min_score: float | None = None,
        dense_min_score: float | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_k: int | None = None,
        use_reranker: bool | None = None,
        use_deduplication: bool = True,
        include_visual: bool = False,
        visual_top_k: int = 3,
        include_tables: bool = False,
        table_top_k: int = 3,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError("Search query must be a non-empty string.")

        eff_mode = (mode or self._settings.hybrid_default_mode).strip().lower()
        if eff_mode not in ("hybrid", "dense", "lexical"):
            raise ValidationError("mode must be one of 'hybrid', 'dense', or 'lexical'.")
        if eff_mode == "hybrid" and not self._settings.hybrid_retrieval_enabled:
            eff_mode = "dense"

        limit = top_k if top_k is not None else self._settings.semantic_search_default_top_k
        if limit < 1 or limit > self._settings.semantic_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.semantic_search_max_top_k}."
            )

        validate_retrieval_scope(
            self._db,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
            scope_label="hybrid retrieval",
        )

        eff_k = int(rrf_k if rrf_k is not None else self._settings.rrf_k)
        w_dense = float(
            dense_weight if dense_weight is not None else self._settings.hybrid_dense_weight
        )
        w_bm25 = float(
            bm25_weight if bm25_weight is not None else self._settings.hybrid_bm25_weight
        )
        rerank_active = (
            self._settings.reranker_enabled if use_reranker is None else bool(use_reranker)
        )
        candidate_k = min(
            self._settings.semantic_search_max_top_k,
            max(limit, limit * self._settings.hybrid_candidate_multiplier),
        )

        norm_mods = (
            {m.strip().lower() for m in modalities if m and m.strip()} if modalities else None
        )
        dense_results: list[dict[str, Any]] = []
        lexical_results: list[dict[str, Any]] = []
        dense_elapsed_ms = 0.0
        lexical_elapsed_ms = 0.0
        filtered_dense = 0
        filtered_lexical = 0
        sanitized_expr = ""
        warnings: list[str] = []

        # Lexical-only skips MiniLM & CLIP completely (zero neural weight load)
        if eff_mode in ("lexical", "hybrid") and w_bm25 > 0.0:
            lex_out = self._lexical.search(
                query=cleaned,
                top_k=candidate_k if eff_mode == "hybrid" else limit,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                modalities=list(norm_mods) if norm_mods else None,
                min_score=min_score if eff_mode == "lexical" else None,
                require_kb_scope=require_kb_scope,
            )
            lexical_results = list(lex_out.get("results") or [])
            lexical_elapsed_ms = float(lex_out.get("elapsed_ms") or 0.0)
            filtered_lexical = int(lex_out.get("filtered_stale_or_orphaned") or 0)
            sanitized_expr = str(lex_out.get("sanitized_match_expression") or "")

        if eff_mode in ("dense", "hybrid") and w_dense > 0.0:
            dense_out = self._dense.search(
                query=cleaned,
                top_k=candidate_k if eff_mode == "hybrid" else limit,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                min_score=dense_min_score if dense_min_score is not None else min_score,
                require_kb_scope=require_kb_scope,
            )
            raw_dense = list(dense_out.get("results") or [])
            if norm_mods:
                raw_dense = [
                    r
                    for r in raw_dense
                    if str(r.get("modality") or "document").lower() in norm_mods
                ]
            dense_results = raw_dense
            dense_elapsed_ms = float(dense_out.get("elapsed_ms") or 0.0)
            filtered_dense = int(dense_out.get("filtered_stale_or_orphaned") or 0)

        t_post = time.perf_counter()
        if eff_mode == "dense":
            ranked = [dict(r) for r in dense_results]
            for pos, row in enumerate(ranked, start=1):
                row["retrieval_mode"] = "dense"
                row["retrieval_channels"] = ["dense"]
                row["dense_rank"] = pos
                row["rank"] = pos
        elif eff_mode == "lexical":
            ranked = [dict(r) for r in lexical_results]
            if rerank_active and ranked:
                ranked = LightweightReranker(rrf_k=eff_k).rerank(
                    query=cleaned,
                    candidates=ranked,
                )
            for pos, row in enumerate(ranked, start=1):
                row["retrieval_mode"] = "lexical"
                row["retrieval_channels"] = ["bm25"]
                row["rank"] = pos
        else:
            ranked = reciprocal_rank_fusion(
                channels=[
                    ("dense", dense_results, w_dense),
                    ("bm25", lexical_results, w_bm25),
                ],
                k=eff_k,
                top_k=None,
            )
            if rerank_active and ranked:
                max_rrf = (w_dense / float(eff_k + 1) if w_dense > 0 else 0.0) + (
                    w_bm25 / float(eff_k + 1) if w_bm25 > 0 else 0.0
                )
                ranked = LightweightReranker(rrf_k=eff_k).rerank(
                    query=cleaned,
                    candidates=ranked,
                    max_possible_rrf=max_rrf,
                )

        dedup_dropped = 0
        if use_deduplication and ranked:
            ranked, dedup_dropped = self._deduplicator.deduplicate(ranked)

        final_results = ranked[:limit]
        for idx, row in enumerate(final_results, start=1):
            row["rank"] = idx
        post_ms = round((time.perf_counter() - t_post) * 1000.0, 2)

        # Optional separate visual channel (never score-merged with text/BM25; honors short-circuit)
        visual_results: list[dict[str, Any]] = []
        visual_ms = 0.0
        if include_visual and visual_top_k > 0 and eff_mode != "lexical":
            if self._has_published_visuals(
                knowledge_base_id=knowledge_base_id, source_ids=source_ids
            ):
                if not verify_local_visual_model(self._settings).verified:
                    warnings.append("Visual search unavailable: CLIP model verification failed.")
                elif self._visual is not None:
                    try:
                        vis_out = self._visual.search_by_text(
                            query=cleaned,
                            top_k=visual_top_k,
                            knowledge_base_id=knowledge_base_id,
                            source_ids=source_ids,
                            require_kb_scope=require_kb_scope,
                        )
                        visual_results = list(vis_out.get("results") or [])
                        visual_ms = float(vis_out.get("elapsed_ms") or 0.0)
                    except VisualModelUnavailableError as exc:
                        warnings.append(f"Visual search unavailable: {exc.message}")
            else:
                if not verify_local_visual_model(self._settings).verified:
                    warnings.append("Visual search unavailable: CLIP model verification failed.")

        table_results: list[dict[str, Any]] = []
        if (
            include_tables
            and table_top_k > 0
            and self._tables is not None
            and eff_mode != "lexical"
        ):
            with self._db.session_scope() as session:
                t_stmt = select(StructuredTable.id).where(
                    StructuredTable.processing_status == "INDEXED"
                )
                if knowledge_base_id:
                    t_stmt = t_stmt.where(StructuredTable.knowledge_base_id == knowledge_base_id)
                if source_ids:
                    t_stmt = t_stmt.where(StructuredTable.source_id.in_(source_ids))
                has_tables = session.scalar(t_stmt.limit(1)) is not None
            if has_tables:
                try:
                    tbl_out = self._tables.search_tables(
                        query=cleaned,
                        knowledge_base_id=knowledge_base_id,
                        source_ids=source_ids,
                        top_k=table_top_k,
                        require_kb_scope=require_kb_scope,
                    )
                    table_results = list(tbl_out.get("results") or [])
                except Exception as exc:
                    warnings.append(f"Structured table discovery skipped: {exc}")

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "query": cleaned,
            "mode": eff_mode,
            "retrieval_mode": eff_mode,
            "sanitized_match_expression": sanitized_expr,
            "knowledge_base_id": knowledge_base_id,
            "top_k": limit,
            "total_results": len(final_results),
            "total_candidates": len(dense_results) + len(lexical_results),
            "dense_candidates": len(dense_results),
            "lexical_candidates": len(lexical_results),
            "deduplicated_count": dedup_dropped,
            "filtered_stale_or_orphaned": filtered_dense + filtered_lexical,
            "rrf_k": eff_k,
            "reranker_applied": bool(rerank_active and eff_mode != "dense"),
            "results": final_results,
            "visual_results": visual_results,
            "table_results": table_results,
            "timings_ms": {
                "dense_ms": dense_elapsed_ms,
                "lexical_ms": lexical_elapsed_ms,
                "fusion_rerank_dedup_ms": post_ms,
                "visual_ms": visual_ms,
                "total_ms": total_ms,
            },
            "warnings": warnings,
        }
