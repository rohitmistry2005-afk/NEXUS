"""Typed contracts and enums for Phase 7 structured table parsing, schema inference, & profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class StructuredType(StrEnum):
    INTEGER = "integer"
    FLOAT = "float"
    DECIMAL_CURRENCY = "decimal_currency"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    CATEGORICAL = "categorical"
    TEXT = "text"
    NULL = "null"


NUMERIC_STRUCTURED_TYPES = frozenset(
    {
        StructuredType.INTEGER.value,
        StructuredType.FLOAT.value,
        StructuredType.DECIMAL_CURRENCY.value,
    }
)


class QualitySeverity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"


@dataclass(frozen=True)
class RawExtractedTable:
    """Raw cell grid extracted from CSV/TSV, XLSX, PDF, or DOCX before schema normalization."""

    table_name: str
    sheet_name: str | None
    table_index: int
    source_page_number: int | None
    extraction_method: str
    headers: list[str]
    rows: list[list[str | None]]
    header_confidence: float = 1.0
    title_caption: str | None = None
    bounding_box_pdf: list[float] | None = None
    quality_warnings: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferredColumnSpec:
    """Column-level inferred schema, distribution statistics, and quality notes."""

    column_index: int
    raw_header: str
    canonical_name: str
    inferred_type: str
    nullable: bool
    distinct_count: int
    null_count: int
    min_value: str | None
    max_value: str | None
    mean_value: float | None
    sum_value: str | None
    sample_values: list[Any]
    type_confidence: float
    quality_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NormalizedTableBundle:
    """Normalized typed + raw table rows, column specs, quality diagnostics, & profile."""

    raw_table: RawExtractedTable
    canonical_name: str
    columns: list[InferredColumnSpec]
    normalized_rows: list[dict[str, Any]]  # {row_index, raw_cells, typed_cells, row_hash}
    quality_warnings: list[dict[str, Any]]
    profile_summary: dict[str, Any]
