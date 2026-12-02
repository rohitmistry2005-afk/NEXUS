"""Service facade for semantic retrieval queries (scoped RAG & global semantic search)."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import VisualModelUnavailableError
from backend.app.database.session import DatabaseManager
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.multimodal_retrieval import MultimodalRetriever
from backend.app.retrieval.semantic_search import SemanticRetriever
from backend.app.retrieval.visual_search import VisualRetriever
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.clip_encoder import ClipEncoder


class SearchService:
    """Application service exposing semantic, visual, and multimodal vector retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
        clip_encoder: ClipEncoder | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = SemanticRetriever(
            settings=settings,
            db=db,
            text_encoder=text_encoder,
            vector_store=vector_store,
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
    ) -> dict[str, Any]:
        return self._retriever.search(
            query=query,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )

    def retrieve_for_rag(
        self,
        *,
        query: str,
        knowledge_base_id: str,
        top_k: int = 20,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Strictly scoped retrieval for Phase 5 RAG pipelines (requires knowledge_base_id)."""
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
    ) -> dict[str, Any]:
        if self._multimodal_retriever is None:
            text_out = self._retriever.search(
                query=query,
                top_k=text_top_k,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                file_types=file_types,
                require_kb_scope=require_kb_scope,
            )
            return {
                "query": query,
                "knowledge_base_id": knowledge_base_id,
                "score_comparability_note": (
                    "Text-only search executed; visual retriever unavailable."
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
        )
