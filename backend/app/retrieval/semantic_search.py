"""Dense semantic retrieval engine with KB scoping, adaptive pagination, and hydration."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingModelUnavailableError,
    EntityNotFoundError,
    RetrievalScopeError,
    ValidationError,
)
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.session import DatabaseManager
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.result_hydrator import ResultHydrator
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


class SemanticRetriever:
    """Executes CPU query encoding, adaptive Qdrant lookup, and authoritative hydration."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._encoder = text_encoder
        self._vector_store = vector_store
        self._hydrator = ResultHydrator(settings=settings, db=db)

    def _validate_scope(
        self,
        *,
        knowledge_base_id: str | None,
        source_ids: list[str] | None,
        require_kb_scope: bool,
    ) -> set[str] | None:
        if require_kb_scope and not knowledge_base_id:
            raise RetrievalScopeError(
                "knowledge_base_id is required for scoped retrieval and RAG.",
                details={"require_kb_scope": True},
            )

        clean_source_ids = [s for s in (source_ids or []) if s]
        with self._db.session_scope() as session:
            if knowledge_base_id is not None:
                kb = session.get(KnowledgeBase, knowledge_base_id)
                if kb is None:
                    raise EntityNotFoundError(
                        f"Knowledge base '{knowledge_base_id}' not found.",
                        details={"knowledge_base_id": knowledge_base_id},
                    )
            if clean_source_ids:
                rows = list(
                    session.scalars(
                        select(Source).where(Source.id.in_(clean_source_ids))
                    ).all()
                )
                row_map = {r.id: r for r in rows}
                missing = [sid for sid in clean_source_ids if sid not in row_map]
                if missing:
                    raise RetrievalScopeError(
                        "One or more source_ids do not exist.",
                        details={"missing_source_ids": missing},
                    )
                if knowledge_base_id is not None:
                    foreign = [
                        r.id for r in rows if r.knowledge_base_id != knowledge_base_id
                    ]
                    if foreign:
                        raise RetrievalScopeError(
                            "source_ids contain sources outside the selected knowledge base.",
                            details={
                                "knowledge_base_id": knowledge_base_id,
                                "foreign_source_ids": foreign,
                            },
                        )
                return set(clean_source_ids)
        return None

    def search(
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
        started = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValidationError("Semantic search query must be a non-empty string.")

        allowed_source_ids = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )

        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"Embedding model unavailable for search: {verification.reason}",
                details={"status": verification.status},
            )

        limit = top_k if top_k is not None else self._settings.semantic_search_default_top_k
        if limit < 1 or limit > self._settings.semantic_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.semantic_search_max_top_k}."
            )

        query_vector = self._encoder.encode_query(cleaned_query)

        max_scan = max(limit, self._settings.retrieval_max_scan_candidates)
        page_size = min(
            max_scan,
            max(limit * self._settings.semantic_search_candidate_multiplier, limit + 10),
        )
        timeout_s = float(self._settings.retrieval_timeout_seconds)

        verified_candidates: list[dict[str, Any]] = []
        seen_point_ids: set[str] = set()
        seen_chunk_ids: set[str] = set()
        total_scanned = 0
        total_filtered = 0
        offset = 0
        partial_results = False

        while total_scanned < max_scan:
            if (time.perf_counter() - started) >= timeout_s and total_scanned > 0:
                partial_results = True
                break

            remaining_budget = max_scan - total_scanned
            current_limit = min(page_size, remaining_budget)
            raw_hits = self._vector_store.search(
                query_vector,
                limit=current_limit,
                offset=offset,
                knowledge_base_id=knowledge_base_id,
                source_ids=list(allowed_source_ids) if allowed_source_ids else None,
                file_types=file_types,
                min_score=min_score,
            )
            if not raw_hits:
                break

            total_scanned += len(raw_hits)
            offset += len(raw_hits)

            dedup_raw = []
            for h in raw_hits:
                if h.point_id not in seen_point_ids:
                    seen_point_ids.add(h.point_id)
                    dedup_raw.append(h)

            hydrated = self._hydrator.hydrate_batch(
                dedup_raw,
                collection_name=self._vector_store.collection_name,
                required_kb_id=knowledge_base_id,
                allowed_source_ids=allowed_source_ids,
            )
            total_filtered += hydrated.filtered_count
            for cand in hydrated.candidates:
                if cand["chunk_id"] not in seen_chunk_ids:
                    seen_chunk_ids.add(cand["chunk_id"])
                    verified_candidates.append(cand)

            if len(verified_candidates) >= limit or len(raw_hits) < current_limit:
                break

            if total_scanned >= max_scan and len(verified_candidates) < limit:
                partial_results = True
                break

        verified_candidates.sort(
            key=lambda item: (-item["score"], item["source_id"], item["sequence_index"])
        )
        results: list[dict[str, Any]] = []
        for rank, item in enumerate(verified_candidates[:limit], start=1):
            ranked = dict(item)
            ranked["rank"] = rank
            results.append(ranked)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "query": cleaned_query,
            "knowledge_base_id": knowledge_base_id,
            "top_k": limit,
            "total_results": len(results),
            "total_candidates": total_scanned,
            "filtered_stale_or_orphaned": total_filtered,
            "partial_results": partial_results,
            "model_version": self._settings.embedding_model_version,
            "collection_name": self._vector_store.collection_name,
            "elapsed_ms": elapsed_ms,
            "results": results,
        }
