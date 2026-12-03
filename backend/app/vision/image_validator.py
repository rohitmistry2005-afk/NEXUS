"""Strict magic-byte, decompression-bomb, and pixel-limit validation for uploaded images."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.app.core.config import Settings
from backend.app.core.exceptions import ImageValidationError
from backend.app.vision.contracts import ValidatedImageInfo

SUPPORTED_IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_FORMAT_TO_MEDIA = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}


class ImageValidator:
    """Validates PNG/JPEG/WebP signatures, decoded integrity, pixel caps, and single-frame rule."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _matches_magic_bytes(head: bytes, expected_ext: str) -> bool:
        ext = expected_ext.lower()
        if ext == ".png":
            return head.startswith(b"\x89PNG\r\n\x1a\n")
        if ext in (".jpg", ".jpeg"):
            return head.startswith(b"\xff\xd8\xff")
        if ext == ".webp":
            return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"
        return False

    def validate_bytes(
        self, data: bytes, *, expected_extension: str | None = None
    ) -> ValidatedImageInfo:
        max_bytes = self._settings.max_image_upload_mb * 1024 * 1024
        if not data:
            raise ImageValidationError("Uploaded image file is empty.")
        if len(data) > max_bytes:
            raise ImageValidationError(
                f"Image exceeds max upload size ({self._settings.max_image_upload_mb} MB).",
                details={"size_bytes": len(data), "max_bytes": max_bytes},
            )
        if expected_extension and not self._matches_magic_bytes(data[:16], expected_extension):
            raise ImageValidationError(
                "Image file magic bytes do not match declared image format.",
                details={"extension": expected_extension},
            )

        max_pixels = self._settings.max_decoded_pixels
        prev_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "").upper()
                if fmt not in _FORMAT_TO_MEDIA:
                    raise ImageValidationError(
                        f"Unsupported image format '{fmt or 'UNKNOWN'}'.",
                        details={"allowed_formats": sorted(_FORMAT_TO_MEDIA.keys())},
                    )
                if expected_extension:
                    expected_media = SUPPORTED_IMAGE_EXTENSIONS.get(expected_extension.lower())
                    if expected_media and _FORMAT_TO_MEDIA[fmt] != expected_media:
                        raise ImageValidationError(
                            f"Image extension '{expected_extension}' mismatches payload '{fmt}'."
                        )

                is_animated = (
                    bool(getattr(img, "is_animated", False)) or int(getattr(img, "n_frames", 1)) > 1
                )
                if is_animated:
                    raise ImageValidationError(
                        "Animated or multi-frame image files are not supported in Phase 6.",
                        details={"frames": int(getattr(img, "n_frames", 1))},
                    )

                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError("Image has non-positive dimensions.")
                pixels = width * height
                if pixels > max_pixels:
                    raise ImageValidationError(
                        f"Image pixel count ({pixels}) exceeds maximum allowed ({max_pixels}).",
                        details={"width": width, "height": height, "max_pixels": max_pixels},
                    )

                exif = img.getexif()
                has_exif_orientation = bool(exif and exif.get(274, 1) not in (1, None))

                # Trigger full decode to detect corrupted streams or decompression bombs
                img.load()
                mode = img.mode
        except ImageValidationError:
            raise
        except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(
                f"Image validation failed: {exc}",
                details={"error_type": type(exc).__name__},
            ) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev_limit

        return ValidatedImageInfo(
            format_name=fmt,
            media_type=_FORMAT_TO_MEDIA[fmt],
            width=width,
            height=height,
            pixel_count=pixels,
            mode=mode,
            has_exif_orientation=has_exif_orientation,
            is_animated=False,
        )

    def validate_file(
        self, path: Path, *, expected_extension: str | None = None
    ) -> ValidatedImageInfo:
        if not path.is_file():
            raise ImageValidationError(f"Image file missing: {path.name}")
        size = path.stat().st_size
        max_bytes = self._settings.max_image_upload_mb * 1024 * 1024
        if size > max_bytes:
            raise ImageValidationError(
                f"Image exceeds max upload size ({self._settings.max_image_upload_mb} MB).",
                details={"size_bytes": size, "max_bytes": max_bytes},
            )
        ext = expected_extension or path.suffix.lower()
        return self.validate_bytes(path.read_bytes(), expected_extension=ext)
