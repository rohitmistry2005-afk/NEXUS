"""Manages visual asset lifecycle, managed storage derivatives, and deletion cleanup."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.vision.contracts import ExtractedPdfImage, VisualAssetStatus
from backend.app.vision.image_preprocessor import ImagePreprocessor

logger = get_logger("vision.asset_manager")


class VisualAssetManager:
    """Coordinates generation-aware VisualAsset records and safe disk derivative cleanup."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._prep = ImagePreprocessor(settings)
        self._visual_repo = VisualAssetRepository()
        self._ocr_repo = OCRResultRepository()

    def create_standalone_asset(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_id: str,
        content_generation: int,
        image_bytes: bytes,
        media_type: str,
        original_rel_path: str | None,
    ) -> VisualAsset:
        asset_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"nexus:visual:{source_id}:gen:{content_generation}:standalone",
            )
        )
        bundle = self._prep.create_managed_derivatives(
            source_bytes=image_bytes,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            asset_id=asset_id,
        )
        asset = self._visual_repo.create(
            session,
            id=asset_id,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            content_generation=content_generation,
            asset_type="STANDALONE_IMAGE",
            original_storage_reference=original_rel_path,
            derivative_storage_reference=bundle.derivative_rel_path,
            derivative_sha256=bundle.derivative_sha256,
            derivative_byte_size=bundle.derivative_byte_size,
            thumbnail_storage_reference=bundle.thumbnail_rel_path,
            thumbnail_sha256=bundle.thumbnail_sha256,
            thumbnail_byte_size=bundle.thumbnail_byte_size,
            image_hash=bundle.image_hash,
            perceptual_hash=bundle.perceptual_hash,
            width=bundle.width,
            height=bundle.height,
            media_type=media_type,
            page_number=None,
            bounding_box_json=None,
            coordinate_space="IMAGE_PIXELS",
            extraction_method="STANDALONE_UPLOAD",
            processing_status=VisualAssetStatus.EXTRACTED.value,
            metadata_json={
                "derivative_width": bundle.derivative_width,
                "derivative_height": bundle.derivative_height,
                "thumbnail_width": bundle.thumbnail_width,
                "thumbnail_height": bundle.thumbnail_height,
                "exif_orientation_corrected": bundle.exif_orientation_corrected,
                "occurrence_pages": [],
                "occurrence_count": 1,
            },
        )
        occ_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"nexus:visual_occ:{asset.id}:standalone:0",
            )
        )
        self._visual_repo.create_occurrence(
            session,
            id=occ_id,
            visual_asset_id=asset.id,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            content_generation=content_generation,
            page_number=None,
            occurrence_index=0,
            bounding_box_json=[0.0, 0.0, float(bundle.width), float(bundle.height)],
            coordinate_space="IMAGE_PIXELS",
            nearby_text=None,
            extraction_method="STANDALONE_UPLOAD",
        )
        return asset

    def create_pdf_visual_assets(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_id: str,
        content_generation: int,
        extracted_images: list[ExtractedPdfImage],
    ) -> list[VisualAsset]:
        created: list[VisualAsset] = []
        for idx, item in enumerate(extracted_images):
            asset_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:visual:{source_id}:gen:{content_generation}:pdf:{item.page_number}:{idx}:{item.image_hash[:12]}",
                )
            )
            bundle = self._prep.create_managed_derivatives(
                source_bytes=item.image_bytes,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                asset_id=asset_id,
            )
            occs = list(item.occurrences)
            occ_pages = sorted({o.page_number for o in occs if o.page_number is not None})
            if not occ_pages and item.page_number is not None:
                occ_pages = [item.page_number]
            asset = self._visual_repo.create(
                session,
                id=asset_id,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                content_generation=content_generation,
                asset_type=item.asset_type,
                original_storage_reference=None,
                derivative_storage_reference=bundle.derivative_rel_path,
                derivative_sha256=bundle.derivative_sha256,
                derivative_byte_size=bundle.derivative_byte_size,
                thumbnail_storage_reference=bundle.thumbnail_rel_path,
                thumbnail_sha256=bundle.thumbnail_sha256,
                thumbnail_byte_size=bundle.thumbnail_byte_size,
                render_warnings_json=list(item.warnings) if item.warnings else None,
                image_hash=bundle.image_hash,
                perceptual_hash=bundle.perceptual_hash,
                width=bundle.width,
                height=bundle.height,
                media_type=item.media_type,
                page_number=item.page_number,
                bounding_box_json=item.bounding_box_pdf,
                coordinate_space=item.coordinate_space,
                extraction_method=item.extraction_method,
                processing_status=VisualAssetStatus.EXTRACTED.value,
                metadata_json={
                    "nearby_text": item.nearby_text,
                    "derivative_width": bundle.derivative_width,
                    "derivative_height": bundle.derivative_height,
                    "thumbnail_width": bundle.thumbnail_width,
                    "thumbnail_height": bundle.thumbnail_height,
                    "occurrence_pages": occ_pages,
                    "occurrence_count": max(1, len(occs)),
                },
            )
            if occs:
                for occ in occs:
                    occ_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"nexus:visual_occ:{asset_id}:p{occ.page_number}:i{occ.occurrence_index}",
                        )
                    )
                    self._visual_repo.create_occurrence(
                        session,
                        id=occ_id,
                        visual_asset_id=asset.id,
                        knowledge_base_id=knowledge_base_id,
                        source_id=source_id,
                        content_generation=content_generation,
                        page_number=occ.page_number,
                        occurrence_index=occ.occurrence_index,
                        bounding_box_json=occ.bounding_box_pdf,
                        coordinate_space=occ.coordinate_space,
                        nearby_text=occ.nearby_text[:1024] if occ.nearby_text else None,
                        extraction_method=occ.extraction_method,
                    )
            else:
                occ_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:visual_occ:{asset_id}:p{item.page_number}:i0",
                    )
                )
                self._visual_repo.create_occurrence(
                    session,
                    id=occ_id,
                    visual_asset_id=asset.id,
                    knowledge_base_id=knowledge_base_id,
                    source_id=source_id,
                    content_generation=content_generation,
                    page_number=item.page_number,
                    occurrence_index=0,
                    bounding_box_json=item.bounding_box_pdf,
                    coordinate_space=item.coordinate_space,
                    nearby_text=item.nearby_text[:1024] if item.nearby_text else None,
                    extraction_method=item.extraction_method,
                )
            created.append(asset)
        return created

    def invalidate_previous_generation(
        self, session: Session, *, source_id: str, new_generation: int
    ) -> dict[str, Any]:
        stale_assets = self._visual_repo.mark_stale_for_source(
            session, source_id=source_id, below_generation=new_generation
        )
        stale_ocrs = self._ocr_repo.mark_stale_for_source(
            session, source_id=source_id, below_generation=new_generation
        )
        stale_points = self._visual_repo.mark_vector_refs_stale(
            session, source_id=source_id, exclude_generation=new_generation
        )
        return {
            "stale_visual_assets": stale_assets,
            "stale_ocr_results": stale_ocrs,
            "stale_visual_point_ids": stale_points,
        }

    def cleanup_source_files(self, knowledge_base_id: str, source_id: str) -> None:
        """Delete derived visual derivatives/thumbnails owned by source_id inside processed_dir."""
        import shutil

        for sub in ("derivatives", "thumbnails"):
            target = (
                self._settings.resolved_processed_dir
                / "visual"
                / sub
                / knowledge_base_id
                / source_id
            ).resolve()
            root = (self._settings.resolved_processed_dir / "visual").resolve()
            if target.is_dir() and target.is_relative_to(root):
                shutil.rmtree(target, ignore_errors=True)
