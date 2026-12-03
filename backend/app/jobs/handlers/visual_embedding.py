"""Persistent background job handler for CPU CLIP visual embedding & nexus_visual_v1 indexing."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from typing import Any

from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingGenerationError,
    EntityNotFoundError,
    SourceIntegrityError,
    ValidationError,
    VisualModelUnavailableError,
)
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import EmbeddingModelRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.ml.model_download import verify_local_visual_model
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.visual_indexing import (
    build_visual_qdrant_payload,
    deterministic_visual_point_id,
)
from backend.app.vision.clip_encoder import ClipEncoder
from backend.app.vision.image_preprocessor import ImagePreprocessor

logger = get_logger("jobs.visual_embedding")


class VisualEmbeddingJobHandler:
    """Encodes extracted VisualAsset derivatives on CPU using CLIP and indexes nexus_visual_v1."""

    job_type = "visual_embedding"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        clip_encoder: ClipEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._db = db
        self._settings = settings
        self._encoder = clip_encoder
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._model_repo = EmbeddingModelRepository()
        self._visual_repo = VisualAssetRepository()
        self._lifecycle = LifecycleService()

    def timeout_seconds(self, settings: Settings) -> int:
        return max(settings.default_job_timeout_seconds, 180)

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        asset_count = max(1, int(payload.get("visual_asset_count") or 10))
        return max(2 * 1024 * 1024, asset_count * 16 * 1024)

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        del storage_manager, resource_guard
        payload = job.payload_json or {}
        source_id = job.source_id or payload.get("source_id")
        if not source_id:
            raise ValidationError("visual_embedding job requires source_id.")
        force_reindex = bool(payload.get("force_reindex", False))

        verification = verify_local_visual_model(self._settings)
        if not verification.verified:
            raise VisualModelUnavailableError(
                f"Local CLIP visual model unavailable: {verification.reason}",
                details={"status": verification.status},
            )

        ctx.heartbeat()
        ctx.report_progress(5)

        visual_col = self._settings.qdrant_visual_collection_name
        prep_ver = self._encoder.preprocessing_version
        model_ver = self._settings.clip_model_version
        model_rev = self._settings.clip_model_revision

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            if source.status not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}:
                raise SourceIntegrityError(
                    f"Source '{source_id}' must complete ingestion before visual indexing.",
                    details={"source_status": source.status},
                )
            assets = self._visual_repo.list_eligible_for_indexing(
                session, source_id=source.id, content_generation=source.content_generation
            )
            if not assets:
                return {
                    "source_id": source.id,
                    "content_generation": source.content_generation,
                    "collection_name": visual_col,
                    "visual_vectors_indexed": 0,
                    "skipped": True,
                    "reason": "no_visual_assets_for_generation",
                }

            if not force_reindex and all(a.processing_status == "INDEXED" for a in assets):
                published_refs = self._visual_repo.list_published_vector_refs_for_source(
                    session, source_id=source.id
                )
                current_refs = [
                    r
                    for r in published_refs
                    if r.visual_index_generation == source.content_generation
                ]
                if len(current_refs) == len(assets):
                    return {
                        "source_id": source.id,
                        "content_generation": source.content_generation,
                        "collection_name": visual_col,
                        "visual_vectors_indexed": len(current_refs),
                        "skipped": True,
                        "reason": "already_indexed",
                    }

            emb_model = self._model_repo.get_or_create(
                session,
                model_name=self._settings.clip_model_name,
                repo_id=self._settings.clip_model_id,
                revision=model_rev,
                model_version=model_ver,
                modality="visual",
                dimension=self._settings.clip_embedding_dimension,
                max_sequence_length=self._settings.clip_max_sequence_length,
                pooling_mode="clip",
                normalized=True,
                weights_sha256=verification.model_weights_sha256,
                tokenizer_sha256=verification.tokenizer_sha256,
                status="AVAILABLE",
            )
            model_row_id = emb_model.id
            src_gen = source.content_generation
            kb_id = source.knowledge_base_id
            src_filename = source.original_filename
            src_ext = source.file_extension

            asset_snapshots = list(assets)
            now = datetime.now(UTC)
            for asset in asset_snapshots:
                asset.processing_status = "INDEXING"
                asset.updated_at = now

        ctx.report_progress(20)
        preprocessor = ImagePreprocessor(self._settings)
        loaded_images: list[Image.Image] = []
        valid_assets = []
        try:
            for asset in asset_snapshots:
                ctx.heartbeat()
                if not asset.derivative_storage_reference:
                    continue
                try:
                    deriv_path = preprocessor.verify_managed_derivative(
                        asset.derivative_storage_reference,
                        expected_sha256=getattr(asset, "derivative_sha256", None),
                        expected_byte_size=getattr(asset, "derivative_byte_size", None),
                    )
                except Exception as exc:
                    raise EmbeddingGenerationError(
                        f"Derived visual image failed verification for asset '{asset.id}': {exc}"
                    ) from exc
                with Image.open(deriv_path) as im:
                    loaded_images.append(im.convert("RGB"))
                valid_assets.append(asset)

            if not valid_assets:
                return {
                    "source_id": source_id,
                    "collection_name": visual_col,
                    "visual_vectors_indexed": 0,
                    "skipped": True,
                    "reason": "no_derivative_files",
                }

            vectors_np = self._encoder.encode_images(
                loaded_images,
                batch_size=self._settings.clip_batch_size,
                cancel_check=lambda: ctx.cancellation_token.is_cancelled,
            )
        except Exception:
            self._mark_assets_failed(asset_snapshots)
            raise
        finally:
            for im in loaded_images:
                with contextlib.suppress(Exception):
                    im.close()

        ctx.report_progress(65)
        ctx.heartbeat()

        qdrant_points: list[dict[str, Any]] = []
        pending_ref_specs: list[dict[str, Any]] = []
        for idx, asset in enumerate(valid_assets):
            point_id = deterministic_visual_point_id(
                model_version=model_ver,
                visual_asset_id=asset.id,
                content_generation=src_gen,
                preprocessing_version=prep_ver,
            )
            vec = vectors_np[idx].tolist()
            payload_meta = build_visual_qdrant_payload(
                asset=asset,
                source_filename=src_filename,
                file_extension=src_ext,
                visual_index_generation=src_gen,
                model_version=model_ver,
                model_revision=model_rev,
                preprocessing_version=prep_ver,
            )
            qdrant_points.append({"id": point_id, "vector": vec, "payload": payload_meta})
            pending_ref_specs.append(
                {
                    "visual_asset_id": asset.id,
                    "point_id": point_id,
                    "image_hash": asset.image_hash,
                }
            )

        upserted = self._vector_store.upsert_points(
            qdrant_points,
            batch_size=64,
            collection_name=visual_col,
        )
        ctx.report_progress(90)

        stale_old_points: list[str] = []
        with self._db.session_scope() as session:
            stale_old_points = self._visual_repo.mark_vector_refs_stale(
                session, source_id=source_id, exclude_generation=src_gen
            )
            new_point_ids = [s["point_id"] for s in pending_ref_specs]
            if new_point_ids:
                self._visual_repo.delete_vector_refs_by_point_ids(
                    session, collection_name=visual_col, point_ids=new_point_ids
                )

            now = datetime.now(UTC)
            for spec in pending_ref_specs:
                self._visual_repo.create_vector_ref(
                    session,
                    visual_asset_id=spec["visual_asset_id"],
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    embedding_model_id=model_row_id,
                    collection_name=visual_col,
                    qdrant_point_id=spec["point_id"],
                    content_generation=src_gen,
                    visual_index_generation=src_gen,
                    model_version=model_ver,
                    preprocessing_version=prep_ver,
                    dimension=self._encoder.dimension,
                    image_hash=spec["image_hash"],
                    index_status="PUBLISHED",
                    indexed_at=now,
                )
            for asset in valid_assets:
                db_asset = self._visual_repo.get_by_id(session, asset.id)
                if db_asset is not None and db_asset.processing_status != "DELETING":
                    db_asset.processing_status = "INDEXED"
                    db_asset.updated_at = now

            if stale_old_points:
                self._lifecycle.record_event(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=src_gen,
                    event_type=LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED,
                    payload={
                        "collection_name": visual_col,
                        "point_ids": stale_old_points,
                        "reason": "superseded_visual_generation",
                    },
                )

            self._lifecycle.record_event(
                session,
                source_id=source_id,
                knowledge_base_id=kb_id,
                content_generation=src_gen,
                event_type=LifecycleEventType.VISUAL_INDEX_PUBLISHED,
                payload={
                    "collection_name": visual_col,
                    "visual_assets_indexed": len(pending_ref_specs),
                    "model_version": model_ver,
                },
                status="COMPLETED",
            )

        if stale_old_points:
            with contextlib.suppress(Exception):
                self._vector_store.delete_points(stale_old_points, collection_name=visual_col)

        ctx.report_progress(100)
        return {
            "source_id": source_id,
            "content_generation": src_gen,
            "collection_name": visual_col,
            "visual_vectors_indexed": upserted,
            "model_version": model_ver,
            "preprocessing_version": prep_ver,
        }

    def _mark_assets_failed(self, assets: list[Any]) -> None:
        with contextlib.suppress(Exception), self._db.session_scope() as session:
            now = datetime.now(UTC)
            for a in assets:
                row = self._visual_repo.get_by_id(session, a.id)
                if row is not None and row.processing_status == "INDEXING":
                    row.processing_status = "FAILED"
                    row.updated_at = now
