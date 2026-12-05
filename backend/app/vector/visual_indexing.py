"""Visual vector identity, payload schema, and indexing helpers for nexus_visual_v1."""

from __future__ import annotations

import uuid
from typing import Any

from backend.app.database.models.visual_asset import VisualAsset
from backend.app.vector.qdrant_store import NEXUS_VECTOR_POINT_NAMESPACE


def deterministic_visual_point_id(
    *,
    model_version: str,
    visual_asset_id: str,
    content_generation: int,
    preprocessing_version: str,
) -> str:
    """Derive deterministic UUIDv5 Qdrant point ID for idempotent visual embedding retries."""
    seed = f"visual:{model_version}:{visual_asset_id}:{content_generation}:{preprocessing_version}"
    return str(uuid.uuid5(NEXUS_VECTOR_POINT_NAMESPACE, seed))


def build_visual_qdrant_payload(
    *,
    asset: VisualAsset,
    source_filename: str,
    file_extension: str,
    visual_index_generation: int,
    model_version: str,
    model_revision: str,
    preprocessing_version: str,
) -> dict[str, Any]:
    """Build explicit metadata payload stored alongside each 512-d vector in nexus_visual_v1."""
    payload: dict[str, Any] = {
        "visual_asset_id": asset.id,
        "source_id": asset.source_id,
        "knowledge_base_id": asset.knowledge_base_id,
        "source_filename": source_filename,
        "file_type": file_extension.lower().lstrip("."),
        "asset_type": asset.asset_type,
        "media_type": asset.media_type,
        "page_number": asset.page_number,
        "content_generation": asset.content_generation,
        "visual_index_generation": visual_index_generation,
        "image_hash": asset.image_hash,
        "model_version": model_version,
        "model_revision": model_revision,
        "preprocessing_version": preprocessing_version,
    }
    if getattr(asset, "video_asset_id", None) is not None:
        payload.update(
            {
                "record_type": "video_frame",
                "modality": "video_visual",
                "video_asset_id": asset.video_asset_id,
                "video_frame_id": asset.video_frame_id,
                "video_timestamp_ms": asset.video_timestamp_ms,
            }
        )
    return payload
