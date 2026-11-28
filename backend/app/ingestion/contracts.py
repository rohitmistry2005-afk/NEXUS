"""Document ingestion pipeline contracts, source state machine, and data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from backend.app.core.exceptions import ServiceConflictError


class SourceStatus(StrEnum):
    METADATA_ONLY = "METADATA_ONLY"
    UPLOADED = "UPLOADED"
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    PARTIALLY_READY = "PARTIALLY_READY"
    OCR_REQUIRED = "OCR_REQUIRED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    DELETING = "DELETING"


ALLOWED_SOURCE_TRANSITIONS: dict[SourceStatus, set[SourceStatus]] = {
    SourceStatus.METADATA_ONLY: {SourceStatus.UPLOADED, SourceStatus.DELETING},
    SourceStatus.UPLOADED: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.QUEUED: {
        SourceStatus.PROCESSING,
        SourceStatus.CANCELLED,
        SourceStatus.FAILED,
        SourceStatus.DELETING,
    },
    SourceStatus.PROCESSING: {
        SourceStatus.READY,
        SourceStatus.PARTIALLY_READY,
        SourceStatus.OCR_REQUIRED,
        SourceStatus.FAILED,
        SourceStatus.CANCELLED,
    },
    SourceStatus.READY: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.PARTIALLY_READY: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.OCR_REQUIRED: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.FAILED: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.CANCELLED: {SourceStatus.QUEUED, SourceStatus.DELETING},
    SourceStatus.DELETING: {SourceStatus.DELETING, SourceStatus.FAILED},
}


def validate_source_transition(current: SourceStatus, target: SourceStatus) -> None:
    if target not in ALLOWED_SOURCE_TRANSITIONS[current]:
        raise ServiceConflictError(
            f"Invalid source lifecycle transition from {current.value} to {target.value}.",
            details={"current_status": current.value, "target_status": target.value},
        )


@dataclass
class ExtractedContentUnit:
    unit_type: str
    sequence_index: int
    raw_text: str
    normalized_text: str = ""
    page_number: int | None = None
    paragraph_index: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    heading_path: list[str] = field(default_factory=list)
    bounding_box: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    extraction_status: str = "COMPLETE"
    processor_version: str = "1.0"


@dataclass
class ExtractionResult:
    source_id: str
    document_type: str
    document_metadata: dict[str, Any]
    units: list[ExtractedContentUnit]
    page_count: int | None = None
    ocr_required: bool = False
    ocr_pages: list[int] = field(default_factory=list)
    extraction_completeness: str = "COMPLETE"
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    sequence_index: int
    text: str
    token_count: int
    tokenizer_identifier: str
    tokenizer_version: str
    chunking_strategy: str
    chunking_version: str
    normalized_start_offset: int
    normalized_end_offset: int
    content_hash: str
    page_number: int | None
    heading_path: list[str]
    primary_unit_sequence: int | None
    contributing_unit_sequences: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)
