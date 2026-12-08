"""Multimodal retrieval orchestrator executing separate MiniLM text & CLIP visual spaces."""

from __future__ import annotations

import time
from typing import Any, Literal

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import TokenLimitExceededError, VisualModelUnavailableError
from backend.app.database.models.visual_asset import VisualVectorReference
from backend.app.ml.model_download import verify_local_visual_model
from backend.app.retrieval.semantic_search import SemanticRetriever
from backend.app.retrieval.visual_search import VisualRetriever


class MultimodalRetriever:
    """Executes separate text (nexus_text_v1) and visual (nexus_visual_v1) retrieval channels.

    Raw cosine similarities across heterogeneous embedding spaces (MiniLM 384-d vs CLIP 512-d)
    are never directly merged into a single raw-score ranking.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        text_retriever: SemanticRetriever,
        visual_retriever: VisualRetriever,
        hybrid_search: Any | None = None,
    ) -> None:
        self._settings = settings
        self._text_retriever = text_retriever
        self._visual_retriever = visual_retriever
        self._hybrid_search = hybrid_search

    def search(
        self,
        *,
        query: str,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        text_top_k: int = 5,
        visual_top_k: int = 3,
        include_text: bool = True,
        include_visual: bool = True,
        require_kb_scope: bool = False,
        file_types: list[str] | None = None,
        asset_types: list[str] | None = None,
        mode: Literal["hybrid", "dense", "lexical"] | None = None,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        warnings: list[str] = []

        text_results: list[dict[str, Any]] = []
        visual_results: list[dict[str, Any]] = []
        text_elapsed_ms = 0.0
        visual_elapsed_ms = 0.0
        text_filtered = 0
        visual_filtered = 0
        dedup_count = 0
        eff_mode = (
            mode
            if mode is not None
            else (
                self._settings.hybrid_default_mode
                if self._settings.hybrid_retrieval_enabled and self._hybrid_search is not None
                else "dense"
            )
        )

        if include_text and text_top_k > 0:
            if self._hybrid_search is not None and eff_mode != "dense":
                text_out = self._hybrid_search.search(
                    query=query,
                    mode=eff_mode,
                    top_k=text_top_k,
                    knowledge_base_id=knowledge_base_id,
                    source_ids=source_ids,
                    file_types=file_types,
                    min_score=min_score,
                    require_kb_scope=require_kb_scope,
                )
                text_results = list(text_out.get("results") or [])
                text_elapsed_ms = float(
                    (text_out.get("timings_ms") or {}).get("total_ms") or 0.0
                )
                text_filtered = int(text_out.get("filtered_stale_or_orphaned") or 0)
                dedup_count = int(text_out.get("deduplicated_count") or 0)
                warnings.extend(text_out.get("warnings") or [])
            else:
                text_out = self._text_retriever.search(
                    query=query,
                    top_k=text_top_k,
                    knowledge_base_id=knowledge_base_id,
                    source_ids=source_ids,
                    file_types=file_types,
                    min_score=min_score,
                    require_kb_scope=require_kb_scope,
                )
                text_results = list(text_out.get("results") or [])
                text_elapsed_ms = float(text_out.get("elapsed_ms") or 0.0)
                text_filtered = int(text_out.get("filtered_stale_or_orphaned") or 0)

        if (
            include_visual
            and visual_top_k > 0
            and self._settings.vision_enabled
            and eff_mode != "lexical"
        ):
            should_run_visual = True
            vis_store = getattr(self._visual_retriever, "_vector_store", None)
            vis_db = getattr(self._visual_retriever, "_db", None)
            if vis_store is not None and vis_db is not None:
                try:
                    if vis_store.count_points(self._settings.qdrant_visual_collection_name) == 0:
                        should_run_visual = False
                    elif knowledge_base_id:
                        with vis_db.session_scope() as session:
                            stmt = select(VisualVectorReference.id).where(
                                VisualVectorReference.knowledge_base_id == knowledge_base_id,
                                VisualVectorReference.index_status == "PUBLISHED",
                            )
                            if source_ids:
                                stmt = stmt.where(VisualVectorReference.source_id.in_(source_ids))
                            if session.scalar(stmt.limit(1)) is None:
                                should_run_visual = False
                except Exception:
                    should_run_visual = True

            if not should_run_visual:
                vis_ver = verify_local_visual_model(self._settings)
                if not vis_ver.verified:
                    warnings.append(f"Visual search unavailable: {vis_ver.reason}")
            else:
                try:
                    vis_out = self._visual_retriever.search_by_text(
                        query=query,
                        top_k=visual_top_k,
                        knowledge_base_id=knowledge_base_id,
                        source_ids=source_ids,
                        asset_types=asset_types,
                        require_kb_scope=require_kb_scope,
                    )
                    visual_results = list(vis_out.get("results") or [])
                    visual_elapsed_ms = float(vis_out.get("elapsed_ms") or 0.0)
                    visual_filtered = int(vis_out.get("filtered_stale_or_orphaned") or 0)
                except TokenLimitExceededError:
                    warnings.append(
                        "Visual search skipped because query exceeded CLIP 77-token sequence limit."
                    )
                except VisualModelUnavailableError as exc:
                    warnings.append(f"Visual search unavailable: {exc.message}")

        return {
            "query": (query or "").strip(),
            "knowledge_base_id": knowledge_base_id,
            "score_comparability_note": (
                "Text scores (MiniLM 384-d) and visual scores (CLIP 512-d) are returned "
                "in separate spaces and are never raw-score merged."
            ),
            "text_collection_name": self._settings.qdrant_collection_name,
            "visual_collection_name": self._settings.qdrant_visual_collection_name,
            "text_results": text_results,
            "visual_results": visual_results,
            "total_text_results": len(text_results),
            "total_visual_results": len(visual_results),
            "retrieval_mode": eff_mode,
            "deduplicated_count": dedup_count,
            "filtered_stale_or_orphaned": {
                "text": text_filtered,
                "visual": visual_filtered,
            },
            "timings_ms": {
                "text_retrieval_ms": text_elapsed_ms,
                "visual_retrieval_ms": visual_elapsed_ms,
                "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
            },
            "warnings": warnings,
        }
