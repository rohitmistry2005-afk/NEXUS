"""Dense semantic retrieval engine hydrating authoritative provenance from SQLite."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import EmbeddingModelUnavailableError, ValidationError
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.embedding_model import SourceIndexState
from backend.app.database.models.source import Source
from backend.app.database.repositories.vector_repository import VectorReferenceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


class SemanticRetriever:
    """Executes CPU query encoding, Qdrant ANN lookup, and strict SQLite hydration."""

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
        self._vec_repo = VectorReferenceRepository()

    def search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValidationError("Semantic search query must be a non-empty string.")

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
        candidate_limit = min(
            200,
            max(limit * self._settings.semantic_search_candidate_multiplier, limit + 10),
        )

        raw_hits = self._vector_store.search(
            query_vector,
            limit=candidate_limit,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            file_types=file_types,
            min_score=min_score,
        )

        point_ids = [h.point_id for h in raw_hits]
        results: list[dict[str, Any]] = []
        filtered_stale_or_orphaned = 0

        if point_ids:
            with self._db.session_scope() as session:
                refs = self._vec_repo.get_by_point_ids(
                    session,
                    collection_name=self._vector_store.collection_name,
                    point_ids=point_ids,
                )
                ref_by_pid = {r.qdrant_point_id: r for r in refs}

                chunk_ids = list({r.chunk_id for r in refs})
                src_ids = list({r.source_id for r in refs})

                chunk_by_id = (
                    {
                        c.id: c
                        for c in session.scalars(select(Chunk).where(Chunk.id.in_(chunk_ids))).all()
                    }
                    if chunk_ids
                    else {}
                )
                source_by_id = (
                    {
                        s.id: s
                        for s in session.scalars(select(Source).where(Source.id.in_(src_ids))).all()
                    }
                    if src_ids
                    else {}
                )
                state_rows = (
                    list(
                        session.scalars(
                            select(SourceIndexState).where(
                                SourceIndexState.source_id.in_(src_ids),
                                SourceIndexState.collection_name
                                == self._vector_store.collection_name,
                            )
                        ).all()
                    )
                    if src_ids
                    else []
                )
                state_by_src = {st.source_id: st for st in state_rows}

                verified_candidates: list[dict[str, Any]] = []
                seen_chunk_ids: set[str] = set()
                for hit in raw_hits:
                    ref = ref_by_pid.get(hit.point_id)
                    if ref is None or ref.index_status != "PUBLISHED":
                        filtered_stale_or_orphaned += 1
                        continue
                    chunk = chunk_by_id.get(ref.chunk_id)
                    src = source_by_id.get(ref.source_id)
                    idx_state = state_by_src.get(ref.source_id)
                    if (
                        chunk is None
                        or src is None
                        or src.status
                        not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}
                        or src.content_generation != ref.content_generation
                        or chunk.content_generation != src.content_generation
                        or idx_state is None
                        or idx_state.active_content_generation != ref.content_generation
                        or idx_state.index_status in {"DELETING", "DELETED", "INVALIDATED"}
                    ):
                        filtered_stale_or_orphaned += 1
                        continue

                    if chunk.id in seen_chunk_ids:
                        continue
                    seen_chunk_ids.add(chunk.id)

                    verified_candidates.append(
                        {
                            "score": round(float(hit.score), 6),
                            "chunk_id": chunk.id,
                            "source_id": src.id,
                            "knowledge_base_id": src.knowledge_base_id,
                            "source_filename": src.original_filename,
                            "media_type": src.media_type,
                            "file_extension": src.file_extension,
                            "text": chunk.text,
                            "token_count": chunk.token_count,
                            "sequence_index": chunk.sequence_index,
                            "page_number": chunk.page_number,
                            "heading_path": chunk.heading_path_json or [],
                            "normalized_start_offset": chunk.normalized_start_offset,
                            "normalized_end_offset": chunk.normalized_end_offset,
                            "content_generation": ref.content_generation,
                            "model_version": ref.model_version,
                            "qdrant_point_id": ref.qdrant_point_id,
                        }
                    )

                verified_candidates.sort(
                    key=lambda item: (-item["score"], item["source_id"], item["sequence_index"])
                )
                for rank, item in enumerate(verified_candidates[:limit], start=1):
                    results.append({"rank": rank, **item})

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "query": cleaned_query,
            "top_k": limit,
            "total_results": len(results),
            "total_candidates": len(raw_hits),
            "filtered_stale_or_orphaned": filtered_stale_or_orphaned,
            "model_version": self._settings.embedding_model_version,
            "collection_name": self._vector_store.collection_name,
            "elapsed_ms": elapsed_ms,
            "results": results,
        }
