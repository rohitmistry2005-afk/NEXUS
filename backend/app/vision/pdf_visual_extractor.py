"""Bounded PyMuPDF extractor for PDF page renders, embedded rasters, and vector diagrams."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import ImageValidationError
from backend.app.vision.contracts import (
    CoordinateSpace,
    ExtractedPdfImage,
    ExtractedPdfOccurrence,
    ExtractionMethod,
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
    """Extracts PDF embedded rasters, vector diagrams, & memory-guarded OCR page renders."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._validator = ImageValidator(settings)

    def render_page_rgb(
        self,
        page: pymupdf.Page,
        *,
        dpi: int | None = None,
        max_pixels: int | None = None,
        max_rgb_bytes: int | None = None,
        clip_rect: pymupdf.Rect | None = None,
        metadata_out: dict[str, Any] | None = None,
    ) -> tuple[Image.Image, tuple[float, float]]:
        """Render one PDF page or clip region after strict pre-render memory admission."""
        requested_dpi = dpi or self._settings.ocr_render_dpi
        min_dpi = min(requested_dpi, self._settings.pdf_render_min_dpi)
        cap_pixels = max_pixels or self._settings.pdf_render_max_pixels
        cap_bytes = max_rgb_bytes or self._settings.pdf_render_max_rgb_bytes

        rect = clip_rect if clip_rect is not None else page.rect
        rect_w = max(1.0, float(rect.width))
        rect_h = max(1.0, float(rect.height))

        def _estimate_at(cand_dpi: int) -> tuple[int, int, int, int]:
            px_w = max(1, int(math.ceil(rect_w * (cand_dpi / 72.0))))
            px_h = max(1, int(math.ceil(rect_h * (cand_dpi / 72.0))))
            pixels = px_w * px_h
            return px_w, px_h, pixels, pixels * 3

        est_w, est_h, est_px, est_bytes = _estimate_at(requested_dpi)
        effective_dpi = requested_dpi
        stepped_down = False
        warning: str | None = None

        if est_px > cap_pixels or est_bytes > cap_bytes:
            scale_px = math.sqrt(cap_pixels / float(est_px)) if est_px > 0 else 1.0
            scale_mem = math.sqrt(cap_bytes / float(est_bytes)) if est_bytes > 0 else 1.0
            scale = min(scale_px, scale_mem) * 0.98
            scaled_dpi = int(math.floor(requested_dpi * scale))
            effective_dpi = max(min_dpi, min(requested_dpi, scaled_dpi))
            est_w, est_h, est_px, est_bytes = _estimate_at(effective_dpi)
            if est_px > cap_pixels or est_bytes > cap_bytes:
                raise ImageValidationError(
                    "PDF page render exceeds pre-render pixel or RGB memory budget even at "
                    f"minimum {min_dpi} DPI ({est_w}x{est_h} px = {est_bytes} bytes).",
                    details={
                        "page_width_pt": round(rect_w, 2),
                        "page_height_pt": round(rect_h, 2),
                        "estimated_pixels": est_px,
                        "cap_pixels": cap_pixels,
                        "estimated_rgb_bytes": est_bytes,
                        "cap_rgb_bytes": cap_bytes,
                        "min_dpi": min_dpi,
                    },
                )
            stepped_down = effective_dpi < requested_dpi
            if stepped_down:
                warning = (
                    f"Stepped down PDF render DPI from {requested_dpi} to {effective_dpi} "
                    f"to stay within pre-render pixel/memory bounds ({est_w}x{est_h} px)."
                )

        if metadata_out is not None:
            metadata_out.update(
                {
                    "requested_dpi": requested_dpi,
                    "effective_dpi": effective_dpi,
                    "stepped_down": stepped_down,
                    "estimated_width_px": est_w,
                    "estimated_height_px": est_h,
                    "estimated_rgb_bytes": est_bytes,
                    "warning": warning,
                }
            )

        pix = page.get_pixmap(dpi=effective_dpi, alpha=False, clip=clip_rect)
        try:
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        finally:
            pix = None  # release MuPDF pixmap buffer promptly
        return img, (rect_w, rect_h)

    def extract_embedded_images(self, pdf_path: Path) -> list[ExtractedPdfImage]:
        """Extract deduplicated PDF raster images while preserving all page occurrences."""
        by_hash: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        min_w = self._settings.pdf_visual_min_width
        min_h = self._settings.pdf_visual_min_height
        max_assets = self._settings.pdf_max_visual_assets_per_source
        max_occ = self._settings.pdf_max_occurrences_per_asset

        with pymupdf.open(str(pdf_path)) as doc:
            for page_idx in range(min(len(doc), self._settings.max_pdf_pages)):
                page = doc[page_idx]
                page_no = page_idx + 1
                page_text = (page.get_text("text") or "").strip()[:400]
                for img_meta in page.get_images(full=True):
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
                    if ext not in _EXT_TO_MEDIA:
                        try:
                            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                                buf = io.BytesIO()
                                pil_im.convert("RGB").save(buf, format="PNG")
                                raw_bytes = buf.getvalue()
                                ext = "png"
                        except Exception:
                            continue

                    img_hash = hashlib.sha256(raw_bytes).hexdigest()
                    rects = page.get_image_rects(xref)
                    bbox_list: list[list[float] | None] = (
                        [
                            [
                                round(r.x0, 2),
                                round(r.y0, 2),
                                round(r.x1, 2),
                                round(r.y1, 2),
                            ]
                            for r in rects
                        ]
                        if rects
                        else [None]
                    )

                    if img_hash in by_hash:
                        entry = by_hash[img_hash]
                        occ_list: list[ExtractedPdfOccurrence] = entry["occurrences"]
                        seen_slots: set[tuple[int, tuple[float, ...] | None]] = entry[
                            "seen_occ_slots"
                        ]
                        for bbox_pdf in bbox_list:
                            if len(occ_list) >= max_occ:
                                break
                            slot = (page_no, tuple(bbox_pdf) if bbox_pdf else None)
                            if slot in seen_slots:
                                continue
                            seen_slots.add(slot)
                            occ_list.append(
                                ExtractedPdfOccurrence(
                                    page_number=page_no,
                                    occurrence_index=len(occ_list),
                                    bounding_box_pdf=bbox_pdf,
                                    coordinate_space=CoordinateSpace.PDF_POINTS.value,
                                    extraction_method=ExtractionMethod.PYMUPDF_EMBEDDED.value,
                                    nearby_text=page_text,
                                )
                            )
                        continue

                    if len(order) >= max_assets:
                        continue

                    try:
                        info = self._validator.validate_bytes(raw_bytes)
                    except Exception:
                        continue

                    seen_slots_init: set[tuple[int, tuple[float, ...] | None]] = set()
                    init_occ: list[ExtractedPdfOccurrence] = []
                    for bbox_pdf in bbox_list:
                        if len(init_occ) >= max_occ:
                            break
                        slot = (page_no, tuple(bbox_pdf) if bbox_pdf else None)
                        if slot in seen_slots_init:
                            continue
                        seen_slots_init.add(slot)
                        init_occ.append(
                            ExtractedPdfOccurrence(
                                page_number=page_no,
                                occurrence_index=len(init_occ),
                                bounding_box_pdf=bbox_pdf,
                                coordinate_space=CoordinateSpace.PDF_POINTS.value,
                                extraction_method=ExtractionMethod.PYMUPDF_EMBEDDED.value,
                                nearby_text=page_text,
                            )
                        )
                    by_hash[img_hash] = {
                        "page_number": page_no,
                        "asset_type": VisualAssetType.PDF_EMBEDDED_IMAGE.value,
                        "extraction_method": ExtractionMethod.PYMUPDF_EMBEDDED.value,
                        "image_bytes": raw_bytes,
                        "extension": f".{ext}",
                        "media_type": info.media_type,
                        "width": info.width,
                        "height": info.height,
                        "bounding_box_pdf": bbox_list[0],
                        "coordinate_space": CoordinateSpace.PDF_POINTS.value,
                        "image_hash": img_hash,
                        "nearby_text": page_text,
                        "occurrences": init_occ,
                        "seen_occ_slots": seen_slots_init,
                    }
                    order.append(img_hash)

        return [
            ExtractedPdfImage(
                page_number=by_hash[h]["page_number"],
                asset_type=by_hash[h]["asset_type"],
                extraction_method=by_hash[h]["extraction_method"],
                image_bytes=by_hash[h]["image_bytes"],
                extension=by_hash[h]["extension"],
                media_type=by_hash[h]["media_type"],
                width=by_hash[h]["width"],
                height=by_hash[h]["height"],
                bounding_box_pdf=by_hash[h]["bounding_box_pdf"],
                coordinate_space=by_hash[h]["coordinate_space"],
                image_hash=by_hash[h]["image_hash"],
                nearby_text=by_hash[h]["nearby_text"],
                occurrences=tuple(by_hash[h]["occurrences"]),
            )
            for h in order
        ]

    def extract_vector_diagram_regions(
        self,
        pdf_path: Path,
        *,
        existing_raster_boxes_by_page: dict[int, list[list[float]]] | None = None,
        max_per_page: int | None = None,
        max_per_source: int | None = None,
    ) -> list[ExtractedPdfImage]:
        """Bounded extraction of clustered PDF vector chart/diagram regions rendered to PNG."""
        if not self._settings.pdf_vector_diagram_extraction_enabled:
            return []
        per_page_cap = (
            max_per_page
            if max_per_page is not None
            else self._settings.pdf_vector_diagram_max_per_page
        )
        per_source_cap = (
            max_per_source
            if max_per_source is not None
            else self._settings.pdf_vector_diagram_max_per_source
        )
        if per_page_cap <= 0 or per_source_cap <= 0:
            return []

        min_w = self._settings.pdf_vector_diagram_min_width_pt
        min_h = self._settings.pdf_vector_diagram_min_height_pt
        seen_hashes: set[str] = set()
        results: list[ExtractedPdfImage] = []
        existing_map = existing_raster_boxes_by_page or {}

        with pymupdf.open(str(pdf_path)) as doc:
            for page_idx in range(min(len(doc), self._settings.max_pdf_pages)):
                if len(results) >= per_source_cap:
                    break
                page = doc[page_idx]
                page_no = page_idx + 1
                page_rect = page.rect
                page_area = max(1.0, float(page_rect.width * page_rect.height))

                drawings = page.get_drawings() or []
                cand_rects: list[pymupdf.Rect] = []
                for dr in drawings:
                    r = dr.get("rect")
                    if r is None:
                        continue
                    rect = pymupdf.Rect(r)
                    rw, rh = float(rect.width), float(rect.height)
                    if rw < 6.0 and rh < 6.0:
                        continue
                    if (rw * rh) >= 0.88 * page_area:
                        # Ignore full-page background frames
                        continue
                    # Inflate hairline axis/connector segments so PyMuPDF intersects() never treats
                    # zero-height horizontal or zero-width vertical lines as empty rectangles.
                    if rw < 1.0 or rh < 1.0:
                        rect = pymupdf.Rect(
                            rect.x0 - (0.5 if rw < 1.0 else 0.0),
                            rect.y0 - (0.5 if rh < 1.0 else 0.0),
                            rect.x1 + (0.5 if rw < 1.0 else 0.0),
                            rect.y1 + (0.5 if rh < 1.0 else 0.0),
                        )
                    cand_rects.append(rect)

                if len(cand_rects) < 4:
                    continue

                # Merge nearby vector primitives within 22 pt proximity (order-independent union)
                clusters: list[dict[str, Any]] = [
                    {
                        "rect": pymupdf.Rect(r),
                        "expanded": pymupdf.Rect(
                            r.x0 - 22.0, r.y0 - 22.0, r.x1 + 22.0, r.y1 + 22.0
                        ),
                        "count": 1,
                    }
                    for r in cand_rects
                ]
                merged_any = True
                while merged_any:
                    merged_any = False
                    i = 0
                    while i < len(clusters):
                        j = i + 1
                        while j < len(clusters):
                            if clusters[i]["expanded"].intersects(clusters[j]["rect"]):
                                u_rect = clusters[i]["rect"] | clusters[j]["rect"]
                                clusters[i] = {
                                    "rect": u_rect,
                                    "expanded": pymupdf.Rect(
                                        u_rect.x0 - 22.0,
                                        u_rect.y0 - 22.0,
                                        u_rect.x1 + 22.0,
                                        u_rect.y1 + 22.0,
                                    ),
                                    "count": clusters[i]["count"] + clusters[j]["count"],
                                }
                                clusters.pop(j)
                                merged_any = True
                            else:
                                j += 1
                        i += 1

                # Filter meaningful chart/diagram clusters
                qualified: list[tuple[float, pymupdf.Rect]] = []
                raster_boxes = existing_map.get(page_no, [])
                for cl in clusters:
                    cr: pymupdf.Rect = cl["rect"] & page_rect
                    cw, ch = float(cr.width), float(cr.height)
                    if cl["count"] < 4 or cw < min_w or ch < min_h:
                        continue
                    aspect = max(cw / max(ch, 1.0), ch / max(cw, 1.0))
                    if aspect > 8.0:
                        continue
                    area = max(1.0, cw * ch)
                    # Skip if heavily covered by an already-extracted raster image
                    covered = False
                    for rb in raster_boxes:
                        inter = cr & pymupdf.Rect(rb[0], rb[1], rb[2], rb[3])
                        if not inter.is_empty and (inter.width * inter.height) >= 0.7 * area:
                            covered = True
                            break
                    if covered:
                        continue
                    qualified.append((area, cr))

                qualified.sort(key=lambda item: item[0], reverse=True)
                page_text = (page.get_text("text") or "").strip()[:400]

                for _area, clip_r in qualified[:per_page_cap]:
                    if len(results) >= per_source_cap:
                        break
                    margin_r = pymupdf.Rect(
                        max(page_rect.x0, clip_r.x0 - 6.0),
                        max(page_rect.y0, clip_r.y0 - 6.0),
                        min(page_rect.x1, clip_r.x1 + 6.0),
                        min(page_rect.y1, clip_r.y1 + 6.0),
                    )
                    render_meta: dict[str, Any] = {}
                    try:
                        img, _sz = self.render_page_rgb(
                            page,
                            dpi=150,
                            clip_rect=margin_r,
                            metadata_out=render_meta,
                        )
                    except ImageValidationError:
                        continue
                    try:
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        png_bytes = buf.getvalue()
                        w_px, h_px = img.size
                    finally:
                        img.close()

                    img_hash = hashlib.sha256(png_bytes).hexdigest()
                    if img_hash in seen_hashes:
                        continue
                    try:
                        self._validator.validate_bytes(png_bytes, expected_extension=".png")
                    except Exception:
                        continue
                    seen_hashes.add(img_hash)
                    bbox_pdf = [
                        round(float(margin_r.x0), 2),
                        round(float(margin_r.y0), 2),
                        round(float(margin_r.x1), 2),
                        round(float(margin_r.y1), 2),
                    ]
                    occ = ExtractedPdfOccurrence(
                        page_number=page_no,
                        occurrence_index=0,
                        bounding_box_pdf=bbox_pdf,
                        coordinate_space=CoordinateSpace.PDF_POINTS.value,
                        extraction_method=ExtractionMethod.PYMUPDF_VECTOR_REGION.value,
                        nearby_text=page_text,
                    )
                    warn_tuple = (
                        (str(render_meta["warning"]),)
                        if render_meta.get("warning")
                        else ()
                    )
                    results.append(
                        ExtractedPdfImage(
                            page_number=page_no,
                            asset_type=VisualAssetType.PDF_VECTOR_DIAGRAM.value,
                            extraction_method=ExtractionMethod.PYMUPDF_VECTOR_REGION.value,
                            image_bytes=png_bytes,
                            extension=".png",
                            media_type="image/png",
                            width=w_px,
                            height=h_px,
                            bounding_box_pdf=bbox_pdf,
                            coordinate_space=CoordinateSpace.PDF_POINTS.value,
                            image_hash=img_hash,
                            nearby_text=page_text,
                            occurrences=(occ,),
                            warnings=warn_tuple,
                        )
                    )

        return results
