"""Service facade for semantic retrieval queries (scoped RAG & global semantic search)."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import Settings
from backend.app.database.session import DatabaseManager
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.semantic_search import SemanticRetriever
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


class SearchService:
    """Application service exposing semantic vector search and scoped RAG retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._retriever = SemanticRetriever(
            settings=settings,
            db=db,
            text_encoder=text_encoder,
            vector_store=vector_store,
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
