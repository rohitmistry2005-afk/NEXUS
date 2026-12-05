"""Processed video frame derivatives, perceptual deduplication, & VisualAsset bridge."""

from __future__ import annotations

import hashlib
import io
import uuid

from PIL import Image

from backend.app.core.config import Settings
from backend.app.video.contracts import SampledVideoFrameDraft
from backend.app.vision.image_preprocessor import ImagePreprocessor, compute_dhash


def _hamming_hex64(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


class VideoFrameProcessor:
    """Converts sampled video frames to safe PNG derivatives & deduplicates visually static runs."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._img_prep = ImagePreprocessor(settings)
        self._unique_frames: list[SampledVideoFrameDraft] = []

    def process_frame(
        self,
        *,
        rgb_image: Image.Image,
        frame_index: int,
        timestamp_ms: int,
        duration_hint_ms: int | None,
        timing_provenance: str,
        extraction_reason: str,
        scene_score: float,
        knowledge_base_id: str,
        source_id: str,
    ) -> SampledVideoFrameDraft:
        """Deduplicate near-identical static frames in RAM, or create managed PNG derivatives."""
        if rgb_image.mode != "RGB":
            rgb_image = rgb_image.convert("RGB")
        # Strip any implicit metadata in-memory before hashing
        clean_rgb = Image.frombytes("RGB", rgb_image.size, rgb_image.tobytes())
        dhash = compute_dhash(clean_rgb)

        threshold = int(self._settings.video_duplicate_hamming_threshold)
        best_match: SampledVideoFrameDraft | None = None
        best_dist = 65
        for prev in self._unique_frames:
            dist = _hamming_hex64(dhash, prev.perceptual_hash)
            if dist <= threshold and dist < best_dist:
                best_dist = dist
                best_match = prev
                if dist == 0:
                    break

        if best_match is not None:
            # Reuse verified managed derivative on disk without writing duplicate PNGs
            return SampledVideoFrameDraft(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                duration_hint_ms=duration_hint_ms,
                timing_provenance=timing_provenance,
                extraction_reason=extraction_reason,
                scene_score=scene_score,
                width=best_match.width,
                height=best_match.height,
                image_hash=best_match.image_hash,
                perceptual_hash=dhash,
                derivative_storage_reference=best_match.derivative_storage_reference,
                derivative_sha256=best_match.derivative_sha256,
                derivative_byte_size=best_match.derivative_byte_size,
                thumbnail_storage_reference=best_match.thumbnail_storage_reference,
                thumbnail_sha256=best_match.thumbnail_sha256,
                thumbnail_byte_size=best_match.thumbnail_byte_size,
                media_type=best_match.media_type,
                is_duplicate_of_frame_index=best_match.frame_index,
                duplicate_similarity_hamming=best_dist,
                visual_asset_id=best_match.visual_asset_id,
                reused_visual_asset=True,
            )

        # Unique visual frame: persist managed EXIF-stripped <=768px PNG & <=256px thumbnail
        buf = io.BytesIO()
        clean_rgb.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        asset_id = str(uuid.uuid4())
        bundle = self._img_prep.create_managed_derivatives(
            source_bytes=png_bytes,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            asset_id=asset_id,
        )
        draft = SampledVideoFrameDraft(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            duration_hint_ms=duration_hint_ms,
            timing_provenance=timing_provenance,
            extraction_reason=extraction_reason,
            scene_score=scene_score,
            width=bundle.width,
            height=bundle.height,
            image_hash=hashlib.sha256(png_bytes).hexdigest(),
            perceptual_hash=bundle.perceptual_hash,
            derivative_storage_reference=bundle.derivative_rel_path,
            derivative_sha256=bundle.derivative_sha256,
            derivative_byte_size=bundle.derivative_byte_size,
            thumbnail_storage_reference=bundle.thumbnail_rel_path,
            thumbnail_sha256=bundle.thumbnail_sha256,
            thumbnail_byte_size=bundle.thumbnail_byte_size,
            media_type="image/png",
            visual_asset_id=asset_id,
            reused_visual_asset=False,
        )
        self._unique_frames.append(draft)
        return draft
