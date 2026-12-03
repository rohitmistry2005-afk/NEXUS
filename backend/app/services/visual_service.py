"""Application service for inspecting VisualAssets and serving managed safe derivatives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EntityNotFoundError,
    ImageValidationError,
    SourceIntegrityError,
    VisualAssetNotFoundError,
)
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.vision.image_preprocessor import ImagePreprocessor


class VisualService:
    """Queries SQLite visual assets and resolves verified EXIF-stripped derivatives safely."""

    def __init__(self, *, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self._source_repo = SourceRepository()
        self._visual_repo = VisualAssetRepository()
        self._ocr_repo = OCRResultRepository()
        self._preprocessor = ImagePreprocessor(settings)

    def _serialize_asset(
        self, asset: Any, ocr_row: Any | None, occurrences: list[Any] | None = None
    ) -> dict[str, Any]:
        ocr_dict = None
        if ocr_row is not None:
            ocr_dict = {
                "id": ocr_row.id,
                "visual_asset_id": ocr_row.visual_asset_id,
                "source_id": ocr_row.source_id,
                "knowledge_base_id": ocr_row.knowledge_base_id,
                "content_unit_id": ocr_row.content_unit_id,
                "content_generation": ocr_row.content_generation,
                "page_number": ocr_row.page_number,
                "ocr_engine": ocr_row.ocr_engine,
                "ocr_version": ocr_row.ocr_version,
                "ocr_language": ocr_row.ocr_language,
                "extracted_text": ocr_row.extracted_text,
                "mean_confidence": ocr_row.mean_confidence,
                "confidence_metadata": ocr_row.confidence_metadata_json or {},
                "word_boxes": ocr_row.word_boxes_json or [],
                "processing_configuration": ocr_row.processing_configuration_json or {},
                "processing_duration_ms": ocr_row.processing_duration_ms,
                "status": ocr_row.status,
                "created_at": ocr_row.created_at,
            }
        occ_items = [
            {
                "id": o.id,
                "visual_asset_id": o.visual_asset_id,
                "page_number": o.page_number,
                "occurrence_index": o.occurrence_index,
                "bounding_box": o.bounding_box_json,
                "coordinate_space": o.coordinate_space,
                "extraction_method": o.extraction_method,
                "nearby_text": o.nearby_text,
                "created_at": o.created_at,
            }
            for o in (occurrences or [])
        ]
        return {
            "id": asset.id,
            "knowledge_base_id": asset.knowledge_base_id,
            "source_id": asset.source_id,
            "content_generation": asset.content_generation,
            "asset_type": asset.asset_type,
            "media_type": asset.media_type,
            "width": asset.width,
            "height": asset.height,
            "image_hash": asset.image_hash,
            "perceptual_hash": asset.perceptual_hash,
            "page_number": asset.page_number,
            "bounding_box": asset.bounding_box_json,
            "coordinate_space": asset.coordinate_space,
            "extraction_method": asset.extraction_method,
            "processing_status": asset.processing_status,
            "derivative_storage_reference": asset.derivative_storage_reference,
            "thumbnail_storage_reference": asset.thumbnail_storage_reference,
            "derivative_sha256": getattr(asset, "derivative_sha256", None),
            "derivative_byte_size": getattr(asset, "derivative_byte_size", None),
            "metadata": asset.metadata_json or {},
            "ocr_result": ocr_dict,
            "occurrences": occ_items,
            "created_at": asset.created_at,
        }

    def list_for_source(
        self,
        source_id: str,
        *,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            assets, total = self._visual_repo.list_for_source(
                session,
                source_id=source_id,
                content_generation=src.content_generation,
                exclude_stale=True,
                offset=offset,
                limit=limit,
            )
            items = []
            for a in assets:
                ocr_row = self._ocr_repo.get_for_visual_asset(session, visual_asset_id=a.id)
                occs = self._visual_repo.list_occurrences_for_asset(
                    session, visual_asset_id=a.id
                )
                items.append(self._serialize_asset(a, ocr_row, occs))
            return items, total

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            asset = self._visual_repo.get_by_id(session, asset_id)
            if asset is None or asset.processing_status in ("STALE", "DELETING"):
                raise VisualAssetNotFoundError(
                    f"VisualAsset '{asset_id}' not found or inactive.",
                    details={"visual_asset_id": asset_id},
                )
            ocr_row = self._ocr_repo.get_for_visual_asset(session, visual_asset_id=asset.id)
            occs = self._visual_repo.list_occurrences_for_asset(
                session, visual_asset_id=asset.id
            )
            return self._serialize_asset(asset, ocr_row, occs)

    def resolve_derivative_file(self, asset_id: str, *, thumbnail: bool = False) -> Path:
        with self._db.session_scope() as session:
            asset = self._visual_repo.get_by_id(session, asset_id)
            if asset is None or asset.processing_status in ("STALE", "DELETING"):
                raise VisualAssetNotFoundError(
                    f"VisualAsset '{asset_id}' not found or inactive.",
                    details={"visual_asset_id": asset_id},
                )
            use_thumb = bool(thumbnail and asset.thumbnail_storage_reference)
            rel = (
                asset.thumbnail_storage_reference
                if use_thumb
                else asset.derivative_storage_reference
            )
            expected_sha = (
                getattr(asset, "thumbnail_sha256", None)
                if use_thumb
                else getattr(asset, "derivative_sha256", None)
            )
            expected_size = (
                getattr(asset, "thumbnail_byte_size", None)
                if use_thumb
                else getattr(asset, "derivative_byte_size", None)
            )
        try:
            return self._preprocessor.verify_managed_derivative(
                rel,
                expected_sha256=expected_sha,
                expected_byte_size=expected_size,
            )
        except ImageValidationError as exc:
            if "missing" in exc.message.lower():
                raise VisualAssetNotFoundError(
                    f"Managed image artifact missing for visual asset '{asset_id}'.",
                    details={"visual_asset_id": asset_id},
                ) from exc
            raise SourceIntegrityError(
                f"Managed image integrity verification failed for '{asset_id}': {exc.message}",
                details={"visual_asset_id": asset_id, **exc.details},
            ) from exc
