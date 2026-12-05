"""Typed contracts and enums for Phase 6 visual assets, OCR results, and CLIP encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class VisualAssetType(StrEnum):
    STANDALONE_IMAGE = "STANDALONE_IMAGE"
    PDF_EMBEDDED_IMAGE = "PDF_EMBEDDED_IMAGE"
    PDF_VECTOR_DIAGRAM = "PDF_VECTOR_DIAGRAM"
    PDF_PAGE_RENDER = "PDF_PAGE_RENDER"
    VIDEO_KEYFRAME = "VIDEO_KEYFRAME"


class VisualAssetStatus(StrEnum):
    DISCOVERED = "DISCOVERED"
    EXTRACTED = "EXTRACTED"
    OCR_PENDING = "OCR_PENDING"
    OCR_COMPLETED = "OCR_COMPLETED"
    EMBEDDING_PENDING = "EMBEDDING_PENDING"
    INDEXED = "INDEXED"
    PARTIALLY_PROCESSED = "PARTIALLY_PROCESSED"
    FAILED = "FAILED"
    STALE = "STALE"
    DELETING = "DELETING"


class CoordinateSpace(StrEnum):
    IMAGE_PIXELS = "IMAGE_PIXELS"
    PDF_POINTS = "PDF_POINTS"


class ExtractionMethod(StrEnum):
    STANDALONE_UPLOAD = "STANDALONE_UPLOAD"
    PYMUPDF_EMBEDDED = "PYMUPDF_EMBEDDED"
    PYMUPDF_VECTOR_REGION = "PYMUPDF_VECTOR_REGION"
    PYMUPDF_PAGE_RENDER = "PYMUPDF_PAGE_RENDER"
    PYAV_VIDEO_FRAME = "PYAV_VIDEO_FRAME"


@dataclass(frozen=True)
class ValidatedImageInfo:
    """Verified image header and decoded metadata without EXIF leakage."""

    format_name: str
    media_type: str
    width: int
    height: int
    pixel_count: int
    mode: str
    has_exif_orientation: bool
    is_animated: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProcessedImageBundle:
    """Managed derivative + thumbnail paths, hashes, byte sizes, and safe dimensions."""

    derivative_rel_path: str
    thumbnail_rel_path: str
    image_hash: str
    perceptual_hash: str
    width: int
    height: int
    derivative_width: int
    derivative_height: int
    thumbnail_width: int
    thumbnail_height: int
    exif_orientation_corrected: bool
    derivative_sha256: str = ""
    derivative_byte_size: int = 0
    thumbnail_sha256: str = ""
    thumbnail_byte_size: int = 0


@dataclass(frozen=True)
class OcrWordBox:
    """Word-level OCR detection with bounding box in the target coordinate space."""

    text: str
    confidence: float
    bbox: list[float]  # [x0, y0, x1, y1]
    line_num: int
    block_num: int


@dataclass(frozen=True)
class OcrOutput:
    """Normalized OCR extraction outcome with coordinate and confidence provenance."""

    extracted_text: str
    mean_confidence: float | None
    low_confidence_warning: bool
    confidence_metadata: dict[str, Any]
    word_boxes: list[dict[str, Any]]
    processing_configuration: dict[str, Any]
    ocr_engine: str
    ocr_version: str
    ocr_language: str
    processing_duration_ms: float
    status: str  # COMPLETED | EMPTY | FAILED
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractedPdfOccurrence:
    """Page/location occurrence of a deduplicated visual asset inside a PDF."""

    page_number: int
    occurrence_index: int
    bounding_box_pdf: list[float] | None
    coordinate_space: str
    extraction_method: str
    nearby_text: str = ""


@dataclass(frozen=True)
class ExtractedPdfImage:
    """In-memory verified raster image or page region extracted from a PDF page."""

    page_number: int
    asset_type: str
    extraction_method: str
    image_bytes: bytes
    extension: str
    media_type: str
    width: int
    height: int
    bounding_box_pdf: list[float] | None
    coordinate_space: str
    image_hash: str
    nearby_text: str = ""
    occurrences: tuple[ExtractedPdfOccurrence, ...] = ()
    warnings: tuple[str, ...] = ()
