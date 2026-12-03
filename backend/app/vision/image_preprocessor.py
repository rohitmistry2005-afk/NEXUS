"""Safe EXIF-corrected image preprocessing, derivative/thumbnail generation, and NumPy dHash."""

from __future__ import annotations

import hashlib
import io
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.app.core.config import Settings
from backend.app.core.exceptions import GenerationCancelledError, ImageValidationError
from backend.app.vision.contracts import ProcessedImageBundle


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute lightweight 64-bit perceptual difference hash using only Pillow and NumPy."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


class ImagePreprocessor:
    """Handles safe EXIF transpose, RGB normalization, stripping, derivatives, and thumbnails."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def load_safe_rgb(
        source_bytes: bytes,
        *,
        max_pixels: int,
    ) -> tuple[Image.Image, bool, tuple[int, int]]:
        """Decode image safely, apply EXIF orientation, and convert to clean RGB without EXIF."""
        prev = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with Image.open(io.BytesIO(source_bytes)) as raw:
                exif = raw.getexif()
                had_orientation = bool(exif and exif.get(274, 1) not in (1, None))
                transposed = ImageOps.exif_transpose(raw)
                orig_size = transposed.size
                if transposed.mode in ("RGBA", "LA") or (
                    transposed.mode == "P" and "transparency" in transposed.info
                ):
                    rgba = transposed.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    rgb = bg
                else:
                    rgb = transposed.convert("RGB")
                # Detach clean pixel buffer so no EXIF/metadata survives in derived objects
                clean_rgb = Image.frombytes("RGB", rgb.size, rgb.tobytes())
                return clean_rgb, had_orientation, orig_size
        except Exception as exc:
            raise ImageValidationError(f"Failed to decode/preprocess image: {exc}") from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev

    @staticmethod
    def resize_bounded(image: Image.Image, max_side: int) -> Image.Image:
        w, h = image.size
        longest = max(w, h)
        if longest <= max_side:
            return image.copy()
        scale = max_side / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    def create_managed_derivatives(
        self,
        *,
        source_bytes: bytes,
        knowledge_base_id: str,
        source_id: str,
        asset_id: str,
        cancel_event: threading.Event | None = None,
    ) -> ProcessedImageBundle:
        """Create EXIF-stripped <=768px derivative & <=256px thumbnail inside managed storage."""
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Image preprocessing cancelled.")

        rgb_img, had_orientation, (orig_w, orig_h) = self.load_safe_rgb(
            source_bytes, max_pixels=self._settings.max_decoded_pixels
        )
        image_hash = hashlib.sha256(source_bytes).hexdigest()
        dhash = compute_dhash(rgb_img)

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Image preprocessing cancelled before derivative write.")

        deriv_img = self.resize_bounded(rgb_img, self._settings.visual_derivative_max_side)
        thumb_img = self.resize_bounded(rgb_img, self._settings.visual_thumbnail_max_side)

        deriv_rel = (
            f"processed/visual/derivatives/{knowledge_base_id}/{source_id}/{asset_id}.png"
        )
        thumb_rel = (
            f"processed/visual/thumbnails/{knowledge_base_id}/{source_id}/{asset_id}.png"
        )
        deriv_abs = (
            self._settings.resolved_processed_dir
            / "visual"
            / "derivatives"
            / knowledge_base_id
            / source_id
            / f"{asset_id}.png"
        )
        thumb_abs = (
            self._settings.resolved_processed_dir
            / "visual"
            / "thumbnails"
            / knowledge_base_id
            / source_id
            / f"{asset_id}.png"
        )
        deriv_abs.parent.mkdir(parents=True, exist_ok=True)
        thumb_abs.parent.mkdir(parents=True, exist_ok=True)

        # Save clean PNG without EXIF metadata
        deriv_img.save(deriv_abs, format="PNG", optimize=True)
        thumb_img.save(thumb_abs, format="PNG", optimize=True)

        deriv_bytes = deriv_abs.read_bytes()
        thumb_bytes = thumb_abs.read_bytes()

        return ProcessedImageBundle(
            derivative_rel_path=deriv_rel,
            thumbnail_rel_path=thumb_rel,
            image_hash=image_hash,
            perceptual_hash=dhash,
            width=orig_w,
            height=orig_h,
            derivative_width=deriv_img.size[0],
            derivative_height=deriv_img.size[1],
            thumbnail_width=thumb_img.size[0],
            thumbnail_height=thumb_img.size[1],
            exif_orientation_corrected=had_orientation,
            derivative_sha256=hashlib.sha256(deriv_bytes).hexdigest(),
            derivative_byte_size=len(deriv_bytes),
            thumbnail_sha256=hashlib.sha256(thumb_bytes).hexdigest(),
            thumbnail_byte_size=len(thumb_bytes),
        )

    def resolve_managed_artifact(self, rel_path: str) -> Path:
        """Resolve derivative/thumbnail relative storage path safely inside processed_dir."""
        prefix = "processed/"
        sub = rel_path[len(prefix) :] if rel_path.startswith(prefix) else rel_path
        root = self._settings.resolved_processed_dir.resolve()
        candidate = (root / sub).resolve()
        if not candidate.is_relative_to(root):
            raise ImageValidationError("Visual asset path escaped managed processed directory.")
        return candidate

    def verify_managed_derivative(
        self,
        rel_path: str | None,
        *,
        expected_sha256: str | None = None,
        expected_byte_size: int | None = None,
    ) -> Path:
        """Verify ownership, absence of symlinks, PNG signature, size, and SHA-256 hash."""
        from backend.app.core.security import is_symlink_or_reparse_point

        if not rel_path or not isinstance(rel_path, str):
            raise ImageValidationError("Visual asset is missing a managed derivative reference.")
        candidate = self.resolve_managed_artifact(rel_path)
        visual_root = (self._settings.resolved_processed_dir / "visual").resolve()
        if not candidate.is_relative_to(visual_root):
            raise ImageValidationError("Visual derivative path is outside managed visual root.")

        # Reject symlinks/reparse points along relative components
        cur = self._settings.resolved_processed_dir.resolve()
        for part in candidate.relative_to(cur).parts:
            cur = cur / part
            if is_symlink_or_reparse_point(cur):
                raise ImageValidationError("Managed visual derivative contains symlink/reparse.")

        if not candidate.is_file():
            raise ImageValidationError("Managed visual derivative file is missing.")
        raw = candidate.read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ImageValidationError("Managed visual derivative is not a valid PNG artifact.")
        if expected_byte_size is not None and len(raw) != int(expected_byte_size):
            raise ImageValidationError(
                "Managed visual derivative size mismatch detected.",
                details={"expected": int(expected_byte_size), "actual": len(raw)},
            )
        if expected_sha256:
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != expected_sha256:
                raise ImageValidationError(
                    "Managed visual derivative SHA-256 integrity verification failed.",
                    details={"expected": expected_sha256, "actual": actual_sha},
                )
        return candidate
