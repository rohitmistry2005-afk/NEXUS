"""Bounded PyMuPDF extractor for embedded PDF images and single-page raster renders."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf
from PIL import Image

from backend.app.core.config import Settings
from backend.app.vision.contracts import (
    CoordinateSpace,
    ExtractedPdfImage,
    VisualAssetType,
)
from backend.app.vision.image_validator import ImageValidator

_EXT_TO_MEDIA = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}


class PdfVisualExtractor:
    """Extracts deduplicated embedded raster assets and bounded single-page OCR renders."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._validator = ImageValidator(settings)

    def render_page_rgb(
        self, page: pymupdf.Page, *, dpi: int | None = None
    ) -> tuple[Image.Image, tuple[float, float]]:
        """Render one PDF page into an isolated RGB Pillow Image without saving to disk."""
        target_dpi = dpi or self._settings.ocr_render_dpi
        pix = page.get_pixmap(dpi=target_dpi, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        rect = page.rect
        return img, (float(rect.width), float(rect.height))

    def extract_embedded_images(self, pdf_path: Path) -> list[ExtractedPdfImage]:
        """Extract deduplicated embedded raster images above size floor across PDF pages."""
        extracted: list[ExtractedPdfImage] = []
        seen_hashes: set[str] = set()
        min_w = self._settings.pdf_visual_min_width
        min_h = self._settings.pdf_visual_min_height
        max_assets = self._settings.pdf_max_visual_assets_per_source

        with pymupdf.open(str(pdf_path)) as doc:
            for page_idx in range(min(len(doc), self._settings.max_pdf_pages)):
                if len(extracted) >= max_assets:
                    break
                page = doc[page_idx]
                page_text = (page.get_text("text") or "").strip()[:400]
                for img_meta in page.get_images(full=True):
                    if len(extracted) >= max_assets:
                        break
                    xref = int(img_meta[0])
                    base = doc.extract_image(xref)
                    if not base or not base.get("image"):
                        continue
                    w = int(base.get("width") or 0)
                    h = int(base.get("height") or 0)
                    if w < min_w or h < min_h:
                        continue

                    raw_bytes = bytes(base["image"])
                    ext = str(base.get("ext") or "png").lower()
                    img_hash = hashlib.sha256(raw_bytes).hexdigest()
                    if img_hash in seen_hashes:
                        continue

                    # Convert uncommon PDF-native image formats (jpx/tiff) safely to PNG
                    if ext not in _EXT_TO_MEDIA:
                        try:
                            import io

                            from PIL import Image as PilImage

                            with PilImage.open(io.BytesIO(raw_bytes)) as pil_im:
                                buf = io.BytesIO()
                                pil_im.convert("RGB").save(buf, format="PNG")
                                raw_bytes = buf.getvalue()
                                ext = "png"
                                img_hash = hashlib.sha256(raw_bytes).hexdigest()
                                if img_hash in seen_hashes:
                                    continue
                        except Exception:
                            continue

                    try:
                        info = self._validator.validate_bytes(raw_bytes)
                    except Exception:
                        continue

                    rects = page.get_image_rects(xref)
                    bbox_pdf = (
                        [
                            round(rects[0].x0, 2),
                            round(rects[0].y0, 2),
                            round(rects[0].x1, 2),
                            round(rects[0].y1, 2),
                        ]
                        if rects
                        else None
                    )
                    seen_hashes.add(img_hash)
                    extracted.append(
                        ExtractedPdfImage(
                            page_number=page_idx + 1,
                            asset_type=VisualAssetType.PDF_EMBEDDED_IMAGE.value,
                            extraction_method="PYMUPDF_EMBEDDED",
                            image_bytes=raw_bytes,
                            extension=f".{ext}",
                            media_type=info.media_type,
                            width=info.width,
                            height=info.height,
                            bounding_box_pdf=bbox_pdf,
                            coordinate_space=CoordinateSpace.PDF_POINTS.value,
                            image_hash=img_hash,
                            nearby_text=page_text,
                        )
                    )
        return extracted
