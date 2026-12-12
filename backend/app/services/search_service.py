"""Service facade for semantic retrieval queries (scoped RAG & global semantic search)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from backend.app.core.config import Settings
from backend.app.core.exceptions import VisualModelUnavailableError
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.session import DatabaseManager
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.hybrid_search import HybridSearchService
from backend.app.retrieval.lexical_search import LexicalSearchService
from backend.app.retrieval.multimodal_retrieval import MultimodalRetriever
from backend.app.retrieval.semantic_search import SemanticRetriever
from backend.app.retrieval.visual_search import VisualRetriever
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.clip_encoder import ClipEncoder

if TYPE_CHECKING:
    from backend.app.retrieval.table_search import TableSearchService
    from backend.app.routing.query_router import IntelligentQueryRouter


class SearchService:
    """Application service exposing dense, BM25 lexical, hybrid, and multimodal retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
        clip_encoder: ClipEncoder | None = None,
        table_search_service: TableSearchService | None = None,
        resource_guard: ResourceGuard | None = None,
        query_router: IntelligentQueryRouter | None = None,
    ) -> None:
        self._settings = settings
        self._query_router = query_router
        self._retriever = SemanticRetriever(
            settings=settings,
            db=db,
            text_encoder=text_encoder,
            vector_store=vector_store,
        )
        self._lexical_retriever = LexicalSearchService(
            settings=settings,
            db=db,
            resource_guard=resource_guard,
        )
        self._hybrid_retriever = HybridSearchService(
            settings=settings,
            db=db,
            dense_retriever=self._retriever,
            lexical_retriever=self._lexical_retriever,
            table_search_service=table_search_service,
            resource_guard=resource_guard,
        )
        self._visual_retriever = (
            VisualRetriever(
                settings=settings,
                db=db,
                clip_encoder=clip_encoder,
                vector_store=vector_store,
            )
            if clip_encoder is not None
            else None
        )
        self._multimodal_retriever = (
            MultimodalRetriever(
                settings=settings,
                text_retriever=self._retriever,
                visual_retriever=self._visual_retriever,
                hybrid_search=self._hybrid_retriever,
            )
            if self._visual_retriever is not None
            else None
        )

    def semantic_search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
        mode: str = "dense",
    ) -> dict[str, Any]:
        selected = (mode or "dense").strip().lower()
        if selected == "lexical":
            return self.lexical_search(
                query=query,
                top_k=top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                min_score=min_score,
                require_kb_scope=require_kb_scope,
            )
        if selected == "hybrid":
            return self.hybrid_search(
                query=query,
                top_k=top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                min_score=min_score,
                require_kb_scope=require_kb_scope,
            )
        return self._retriever.search(
            query=query,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )

    def lexical_search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        modalities: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        """Exact keyword/phrase/code search over SQLite FTS5 BM25 without loading neural models."""
        return self._lexical_retriever.search(
            query=query,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            modalities=modalities,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )

    def hybrid_search(
        self,
        *,
        query: str,
        mode: Literal["auto", "hybrid", "dense", "lexical"] | None = None,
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
        """Hybrid dense + BM25 FTS5 search with RRF fusion, rerank, dedup, & auto routing."""
        eff_mode: Literal["hybrid", "dense", "lexical"] | None
        eff_top_k = top_k
        eff_dense_w = dense_weight
        eff_bm25_w = bm25_weight
        eff_vis = include_visual
        eff_tbl = include_tables
        routing_payload: dict[str, Any] | None = None

        if mode == "auto":
            if self._query_router is not None:
                decision = self._query_router.route(
                    query=query,
                    knowledge_base_id=knowledge_base_id,
                    requested_top_k=top_k,
                    include_visual_requested=include_visual,
                    include_structured_requested=include_tables,
                )
                routing_payload = decision.to_dict()
                eff_mode = decision.effective_retrieval_mode
                eff_top_k = top_k or decision.recommended_top_k
                if eff_dense_w is None:
                    eff_dense_w = decision.recommended_dense_weight
                if eff_bm25_w is None:
                    eff_bm25_w = decision.recommended_bm25_weight
                eff_vis = eff_vis and decision.activate_visual
                eff_tbl = eff_tbl and decision.activate_structured
            else:
                eff_mode = (
                    self._settings.hybrid_default_mode
                    if self._settings.hybrid_retrieval_enabled
                    else "dense"
                )
        else:
            eff_mode = mode  # type: ignore[assignment]

        res = self._hybrid_retriever.search(
            query=query,
            mode=eff_mode,
            top_k=eff_top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            modalities=modalities,
            min_score=min_score,
            dense_min_score=dense_min_score,
            dense_weight=eff_dense_w,
            bm25_weight=eff_bm25_w,
            rrf_k=rrf_k,
            use_reranker=use_reranker,
            use_deduplication=use_deduplication,
            include_visual=eff_vis,
            visual_top_k=visual_top_k,
            include_tables=eff_tbl,
            table_top_k=table_top_k,
            require_kb_scope=require_kb_scope,
        )
        res["routing_decision"] = routing_payload
        return res

    def retrieve_for_rag(
        self,
        *,
        query: str,
        knowledge_base_id: str,
        top_k: int = 20,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        min_score: float | None = None,
        mode: str | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> dict[str, Any]:
        """Strictly scoped retrieval for RAG pipelines (hybrid by default when enabled)."""
        default_mode = (
            self._settings.hybrid_default_mode
            if self._settings.hybrid_retrieval_enabled
            else "dense"
        )
        selected = (mode or default_mode or "hybrid").strip().lower()
        if selected == "lexical":
            return self.lexical_search(
                query=query,
                top_k=top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                require_kb_scope=True,
            )
        if selected == "hybrid":
            return self.hybrid_search(
                query=query,
                top_k=top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                dense_min_score=min_score,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                require_kb_scope=True,
            )
        return self._retriever.search(
            query=query,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            min_score=min_score,
            require_kb_scope=True,
        )

    def _require_visual_retriever(self) -> VisualRetriever:
        if self._visual_retriever is None or not self._settings.vision_enabled:
            raise VisualModelUnavailableError("Visual search is not enabled or configured.")
        return self._visual_retriever

    def visual_text_search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        asset_types: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        return self._require_visual_retriever().search_by_text(
            query=query,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            asset_types=asset_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )

    def visual_image_search(
        self,
        *,
        image_bytes: bytes,
        expected_extension: str | None = None,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        asset_types: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        return self._require_visual_retriever().search_by_image(
            image_bytes=image_bytes,
            expected_extension=expected_extension,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            asset_types=asset_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )

    def multimodal_search(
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
        mode: str | None = None,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        if self._multimodal_retriever is None:
            selected_mode = (
                mode
                or (
                    self._settings.hybrid_default_mode
                    if self._settings.hybrid_retrieval_enabled
                    else "dense"
                )
            )
            text_out = self.semantic_search(
                query=query,
                top_k=text_top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                min_score=min_score,
                require_kb_scope=require_kb_scope,
                mode=selected_mode,
            )
            return {
                "query": query,
                "knowledge_base_id": knowledge_base_id,
                "retrieval_mode": text_out.get("retrieval_mode", selected_mode),
                "score_comparability_note": (
                    "Text/lexical search executed; visual retriever unavailable."
                ),
                "text_collection_name": self._settings.qdrant_collection_name,
                "visual_collection_name": self._settings.qdrant_visual_collection_name,
                "text_results": text_out.get("results") or [],
                "visual_results": [],
                "total_text_results": int(text_out.get("total_results") or 0),
                "total_visual_results": 0,
                "filtered_stale_or_orphaned": {
                    "text": int(text_out.get("filtered_stale_or_orphaned") or 0),
                    "visual": 0,
                },
                "deduplicated_count": int(text_out.get("deduplicated_count") or 0),
                "timings_ms": {"text_retrieval_ms": float(text_out.get("elapsed_ms") or 0.0)},
                "warnings": [
                    "Visual retriever unavailable in SearchService; returned text results only."
                ],
            }
        return self._multimodal_retriever.search(
            query=query,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            text_top_k=text_top_k,
            visual_top_k=visual_top_k,
            include_text=include_text,
            include_visual=include_visual,
            require_kb_scope=require_kb_scope,
            file_types=file_types,
            asset_types=asset_types,
            mode=mode,
            min_score=min_score,
        )
