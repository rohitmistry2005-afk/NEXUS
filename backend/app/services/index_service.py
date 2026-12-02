"""Business service orchestrating vector embedding jobs, status, stats, and reconciliation."""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ActiveIngestionConflictError,
    EmbeddingGenerationError,
    EmbeddingModelUnavailableError,
    EntityNotFoundError,
    SourceIntegrityError,
    ValidationError,
    VisualModelUnavailableError,
)
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    EmbeddingModelRepository,
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.jobs.dispatcher import JobDispatcher
from backend.app.jobs.queue import JobStatus, PersistentJobQueue
from backend.app.ml.model_download import (
    verify_local_embedding_model,
    verify_local_visual_model,
)
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService


class IndexService:
    """Service layer managing source vector indexing lifecycle and Qdrant/SQLite audits."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        queue: PersistentJobQueue,
        dispatcher: JobDispatcher,
        resource_guard: ResourceGuard,
        model_manager: ModelManager,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._queue = queue
        self._dispatcher = dispatcher
        self._resource_guard = resource_guard
        self._model_manager = model_manager
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._job_repo = JobRepository()
        self._model_repo = EmbeddingModelRepository()
        self._state_repo = SourceIndexStateRepository()
        self._vec_repo = VectorReferenceRepository()
        self._visual_repo = VisualAssetRepository()
        self._reconciler = VectorReconciliationService(settings, db, vector_store)

    def queue_embedding(
        self,
        *,
        source_id: str,
        force_reindex: bool = False,
        priority: int = 5,
    ) -> IngestionJob:
        """Validate source + local model readiness and enqueue a persistent text_embedding job."""
        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"Embedding model '{self._settings.embedding_model_name}' is not ready: "
                f"{verification.reason}",
                details={"status": verification.status},
            )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            if source.status not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}:
                raise SourceIntegrityError(
                    f"Source '{source_id}' must complete document ingestion before embedding.",
                    details={"source_status": source.status},
                )
            if source.content_generation < 1 or source.chunk_count <= 0:
                raise EmbeddingGenerationError(
                    f"Source '{source_id}' has no committed chunks to embed.",
                    details={"source_id": source_id, "chunk_count": source.chunk_count},
                )

            existing_active = [
                j
                for j in self._job_repo.list_active_for_source(session, source_id)
                if j.job_type in {"text_embedding", "document_ingestion"}
            ]
            if existing_active:
                raise ActiveIngestionConflictError(
                    "An active ingestion or embedding job already exists for this source.",
                    details={
                        "source_id": source_id,
                        "active_job_id": existing_active[0].id,
                        "job_type": existing_active[0].job_type,
                    },
                )

            peak_bytes = max(2 * 1024 * 1024, max(1, source.chunk_count) * 4 * 1024)
            self._resource_guard.evaluate(
                estimated_peak_storage_bytes=peak_bytes,
                is_heavy=True,
                is_storage_intensive=True,
                force_refresh=True,
            )

            try:
                job = self._job_repo.create(
                    session,
                    knowledge_base_id=source.knowledge_base_id,
                    source_id=source.id,
                    job_type="text_embedding",
                    status=JobStatus.QUEUED.value,
                    priority=max(1, min(10, priority)),
                    max_attempts=self._settings.default_max_job_attempts,
                    payload_json={
                        "source_id": source.id,
                        "content_generation": source.content_generation,
                        "chunk_count": source.chunk_count,
                        "force_reindex": force_reindex,
                        "model_version": self._settings.embedding_model_version,
                    },
                )
            except IntegrityError as exc:
                raise ActiveIngestionConflictError(
                    "An active embedding job already exists for this source.",
                    details={"source_id": source_id},
                ) from exc

        self._dispatcher.notify()
        return job

    def get_source_index_status(self, source_id: str) -> dict[str, Any]:
        """Return authoritative SQLite index state and vector reference breakdown for a source."""
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            states = self._state_repo.list_by_source(session, source_id)
            refs = self._vec_repo.list_for_source(session, source_id)
            published_count = sum(1 for r in refs if r.index_status == "PUBLISHED")
            pending_count = sum(1 for r in refs if r.index_status == "PENDING")
            invalidated_count = sum(1 for r in refs if r.index_status == "INVALIDATED")

            primary_state = next(
                (s for s in states if s.collection_name == self._vector_store.collection_name),
                states[0] if states else None,
            )
            return {
                "source_id": source.id,
                "knowledge_base_id": source.knowledge_base_id,
                "source_status": source.status,
                "source_content_generation": source.content_generation,
                "chunk_count": source.chunk_count,
                "collection_name": self._vector_store.collection_name,
                "model_version": self._settings.embedding_model_version,
                "index_status": primary_state.index_status if primary_state else "NOT_INDEXED",
                "active_indexed_generation": (
                    primary_state.active_content_generation if primary_state else 0
                ),
                "pending_indexed_generation": (
                    primary_state.pending_content_generation if primary_state else None
                ),
                "last_indexed_chunk_count": (
                    primary_state.last_indexed_chunk_count if primary_state else 0
                ),
                "is_current_generation_indexed": bool(
                    primary_state
                    and primary_state.index_status == "READY"
                    and primary_state.active_content_generation == source.content_generation
                    and source.content_generation >= 1
                ),
                "vector_counts": {
                    "published": published_count,
                    "pending": pending_count,
                    "invalidated": invalidated_count,
                },
                "last_indexed_at": (
                    primary_state.last_indexed_at
                    if primary_state and primary_state.last_indexed_at
                    else None
                ),
                "last_error": primary_state.last_error if primary_state else None,
            }

    def get_vector_stats(self) -> dict[str, Any]:
        """Return Qdrant local collection metrics paired with SQLite index state counts."""
        qdrant_stats = self._vector_store.get_stats()
        vis_col = self._settings.qdrant_visual_collection_name
        visual_qdrant_stats = self._vector_store.get_stats(collection_name=vis_col)
        with self._db.session_scope() as session:
            ref_counts = self._vec_repo.count_by_status(
                session, collection_name=self._vector_store.collection_name
            )
            visual_ref_counts = self._visual_repo.count_by_status(
                session, collection_name=vis_col
            )
            model_row = self._model_repo.get_by_version(
                session, self._settings.embedding_model_version
            )
            visual_model_row = self._model_repo.get_by_version(
                session, self._settings.clip_model_version
            )
        return {
            "qdrant": qdrant_stats,
            "visual_qdrant": visual_qdrant_stats,
            "sqlite_vector_references": ref_counts,
            "sqlite_visual_vector_references": visual_ref_counts,
            "registered_model_version": self._settings.embedding_model_version,
            "registered_visual_model_version": self._settings.clip_model_version,
            "embedding_model_record": (
                {
                    "id": model_row.id,
                    "model_name": model_row.model_name,
                    "revision": model_row.revision,
                    "dimension": model_row.dimension,
                    "status": model_row.status,
                    "weights_sha256": model_row.weights_sha256,
                }
                if model_row is not None
                else None
            ),
            "visual_model_record": (
                {
                    "id": visual_model_row.id,
                    "model_name": visual_model_row.model_name,
                    "revision": visual_model_row.revision,
                    "dimension": visual_model_row.dimension,
                    "status": visual_model_row.status,
                    "weights_sha256": visual_model_row.weights_sha256,
                }
                if visual_model_row is not None
                else None
            ),
            "model_runtime": self._model_manager.get_model_info(
                self._settings.embedding_model_name
            ),
            "visual_model_runtime": self._model_manager.get_model_info(
                self._settings.clip_model_name
            ),
        }

    def get_vector_health(self) -> dict[str, Any]:
        """Perform non-mutating SQLite <-> Qdrant consistency and model health inspection."""
        model_check = verify_local_embedding_model(self._settings)
        visual_check = verify_local_visual_model(self._settings)
        audit = self._reconciler.reconcile(dry_run=True)
        qdrant_stats = self._vector_store.get_stats()
        visual_stats = self._vector_store.get_stats(
            collection_name=self._settings.qdrant_visual_collection_name
        )
        return {
            "healthy": bool(audit["healthy"] and model_check.verified),
            "model_verified": model_check.verified,
            "model_status": model_check.status,
            "visual_model_verified": visual_check.verified,
            "visual_model_status": visual_check.status,
            "collection_name": qdrant_stats["collection_name"],
            "qdrant_points_count": qdrant_stats["points_count"],
            "visual_collection_name": visual_stats["collection_name"],
            "visual_qdrant_points_count": visual_stats["points_count"],
            "consistency": audit,
        }

    def queue_visual_embedding(
        self,
        *,
        source_id: str,
        force_reindex: bool = False,
        priority: int = 5,
    ) -> IngestionJob:
        """Validate source visual assets + local CLIP readiness and queue visual_embedding job."""
        verification = verify_local_visual_model(self._settings)
        if not verification.verified:
            raise VisualModelUnavailableError(
                f"CLIP visual model '{self._settings.clip_model_name}' is not ready: "
                f"{verification.reason}",
                details={"status": verification.status},
            )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            if source.status not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}:
                raise SourceIntegrityError(
                    f"Source '{source_id}' must complete ingestion before visual indexing.",
                    details={"source_status": source.status},
                )
            assets = self._visual_repo.list_eligible_for_indexing(
                session, source_id=source.id, content_generation=source.content_generation
            )
            if not assets:
                raise EmbeddingGenerationError(
                    f"Source '{source_id}' has no visual assets to index.",
                    details={"source_id": source_id},
                )

            existing_active = [
                j
                for j in self._job_repo.list_active_for_source(session, source_id)
                if j.job_type in {"visual_embedding", "document_ingestion", "document_ocr"}
            ]
            if existing_active:
                raise ActiveIngestionConflictError(
                    "An active ingestion, OCR, or visual embedding job already exists for source.",
                    details={
                        "source_id": source_id,
                        "active_job_id": existing_active[0].id,
                        "job_type": existing_active[0].job_type,
                    },
                )

            peak_bytes = max(2 * 1024 * 1024, len(assets) * 16 * 1024)
            self._resource_guard.evaluate(
                estimated_peak_storage_bytes=peak_bytes,
                is_heavy=True,
                is_storage_intensive=True,
                force_refresh=True,
            )
            try:
                job = self._job_repo.create(
                    session,
                    knowledge_base_id=source.knowledge_base_id,
                    source_id=source.id,
                    job_type="visual_embedding",
                    status=JobStatus.QUEUED.value,
                    priority=max(1, min(10, priority)),
                    max_attempts=self._settings.default_max_job_attempts,
                    payload_json={
                        "source_id": source.id,
                        "content_generation": source.content_generation,
                        "visual_asset_count": len(assets),
                        "force_reindex": force_reindex,
                        "model_version": self._settings.clip_model_version,
                    },
                )
            except IntegrityError as exc:
                raise ActiveIngestionConflictError(
                    "An active visual embedding job already exists for this source.",
                    details={"source_id": source_id},
                ) from exc

        self._dispatcher.notify()
        return job

    def get_visual_index_status(self, source_id: str) -> dict[str, Any]:
        """Return visual asset counts and nexus_visual_v1 published status for a source."""
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            assets, total_assets = self._visual_repo.list_for_source(
                session,
                source_id=source_id,
                content_generation=source.content_generation,
                exclude_stale=True,
                limit=500,
            )
            refs = self._visual_repo.list_published_vector_refs_for_source(
                session, source_id=source_id
            )
            current_refs = [
                r for r in refs if r.visual_index_generation == source.content_generation
            ]
            return {
                "source_id": source.id,
                "knowledge_base_id": source.knowledge_base_id,
                "content_generation": source.content_generation,
                "collection_name": self._settings.qdrant_visual_collection_name,
                "model_version": self._settings.clip_model_version,
                "visual_asset_count": total_assets,
                "indexed_asset_count": sum(1 for a in assets if a.processing_status == "INDEXED"),
                "published_vector_count": len(current_refs),
                "all_assets_indexed": bool(total_assets > 0 and len(current_refs) == total_assets),
            }

    def reconcile_vectors(self, *, dry_run: bool | None = None) -> dict[str, Any]:
        """Run SQLite <-> Qdrant consistency check (defaults to safe non-mutating dry_run)."""
        effective_dry_run = (
            self._settings.reconciliation_default_dry_run if dry_run is None else dry_run
        )
        if not isinstance(effective_dry_run, bool):
            raise ValidationError("dry_run must be a boolean.")
        return self._reconciler.reconcile(dry_run=effective_dry_run)
