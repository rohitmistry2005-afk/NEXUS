"""Safe bounded CSV & TSV table extraction with delimiter, encoding, & ragged-row handling."""

from __future__ import annotations

import codecs
import csv
import io
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmptyDocumentError,
    InvalidDocumentFormatError,
    StructuredDataError,
    UnsupportedEncodingError,
)
from backend.app.structured.contracts import QualitySeverity, RawExtractedTable

_FORMULA_PREFIXES = ("=", "+", "-", "@")


def decode_delimited_bytes(raw: bytes) -> tuple[str, str]:
    """Decode CSV/TSV bytes cleanly supporting UTF-8-BOM, UTF-8, UTF-16 BOM, and CP1252/Latin-1."""
    if not raw:
        raise EmptyDocumentError("Delimited file is empty.")
    if raw.startswith(codecs.BOM_UTF8):
        text = raw.decode("utf-8-sig")
        if "\x00" in text:
            raise InvalidDocumentFormatError("Null bytes detected in UTF-8 delimited file.")
        return text, "utf-8-sig"
    if raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        text = raw.decode("utf-16")
        if "\x00" in text:
            raise InvalidDocumentFormatError("Null bytes detected in UTF-16 delimited file.")
        return text, "utf-16"
    if b"\x00" in raw:
        raise InvalidDocumentFormatError("Binary null bytes detected in delimited file.")
    for enc in ("utf-8", "cp1252"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise UnsupportedEncodingError("Could not decode CSV/TSV bytes using UTF-8, UTF-16, or CP1252.")


def _detect_delimiter(sample_text: str, ext: str) -> str:
    if ext.lower() == ".tsv":
        return "\t"
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:15]
    snippet = "\n".join(lines)
    if not snippet:
        return ","
    try:
        dialect = csv.Sniffer().sniff(snippet, delimiters=",\t;|")
        return str(dialect.delimiter)
    except csv.Error:
        # Score common delimiters cleanly
        counts = {d: sum(ln.count(d) for ln in lines[:5]) for d in (",", "\t", ";", "|")}
        best = max(counts.items(), key=lambda item: item[1])
        return best[0] if best[1] > 0 else ","


class CsvTableExtractor:
    """Extracts a RawExtractedTable from CSV or TSV files within strict row/column caps."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def extract(self, file_path: Path, *, source_name: str | None = None) -> RawExtractedTable:
        raw = file_path.read_bytes()
        text, encoding = decode_delimited_bytes(raw)
        ext = file_path.suffix.lower()
        delimiter = _detect_delimiter(text[:16384], ext)

        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        all_rows = [row for row in reader if any(cell.strip() for cell in row)]
        if not all_rows:
            raise EmptyDocumentError("CSV/TSV file contains no non-empty rows.")

        # Header detection: if row 0 is narrower than median data width, treat as caption preamble
        title_caption: str | None = None
        header_idx = 0
        if len(all_rows) >= 3:
            w0 = len([c for c in all_rows[0] if c.strip()])
            w1 = len([c for c in all_rows[1] if c.strip()])
            if w0 == 1 and w1 >= 2:
                title_caption = all_rows[0][0].strip()[:500]
                header_idx = 1

        headers = [c.strip() for c in all_rows[header_idx]]
        data_rows = all_rows[header_idx + 1 :]
        if not headers or len(headers) < 1:
            raise EmptyDocumentError("CSV/TSV file contains no valid header row.")
        if len(headers) > self._settings.structured_max_columns_per_table:
            raise StructuredDataError(
                f"CSV/TSV column count ({len(headers)}) exceeds limit "
                f"({self._settings.structured_max_columns_per_table})."
            )

        warnings: list[dict[str, Any]] = []
        max_rows = self._settings.structured_max_rows_per_table
        if len(data_rows) > max_rows:
            warnings.append(
                {
                    "code": "ROW_LIMIT_TRUNCATED",
                    "severity": QualitySeverity.WARNING.value,
                    "message": (
                        f"Table truncated from {len(data_rows)} to configured maximum "
                        f"{max_rows} rows."
                    ),
                }
            )
            data_rows = data_rows[:max_rows]

        ragged_rows = 0
        formula_prefixed_cells = 0
        max_cell = self._settings.structured_max_cell_chars
        normalized_grid: list[list[str | None]] = []

        for row in data_rows:
            if len(row) != len(headers):
                ragged_rows += 1
            padded = list(row[: len(headers)]) + [""] * max(0, len(headers) - len(row))
            cleaned_row: list[str | None] = []
            for cell in padded:
                val = cell.strip()
                if not val:
                    cleaned_row.append(None)
                    continue
                if len(val) > max_cell:
                    val = val[:max_cell]
                # Preserve formula-prefixed text strictly as literal data (never executed)
                if val.startswith(_FORMULA_PREFIXES) and not _looks_like_signed_number(val):
                    formula_prefixed_cells += 1
                cleaned_row.append(val)
            normalized_grid.append(cleaned_row)

        if ragged_rows > 0:
            warnings.append(
                {
                    "code": "RAGGED_ROWS_NORMALIZED",
                    "severity": QualitySeverity.WARNING.value,
                    "message": f"{ragged_rows} ragged row(s) normalized to header width.",
                }
            )
        if formula_prefixed_cells > 0:
            warnings.append(
                {
                    "code": "LITERAL_FORMULA_PREFIX_DETECTED",
                    "severity": QualitySeverity.INFO.value,
                    "message": (
                        f"{formula_prefixed_cells} cell(s) starting with formula symbols "
                        "preserved strictly as literal text (never evaluated)."
                    ),
                }
            )

        tbl_name = (source_name or file_path.stem).rsplit(".", 1)[0] or "table_1"
        return RawExtractedTable(
            table_name=tbl_name,
            sheet_name=None,
            table_index=0,
            source_page_number=None,
            extraction_method="TSV_PARSER" if delimiter == "\t" else "CSV_PARSER",
            headers=headers,
            rows=normalized_grid,
            header_confidence=0.95 if not title_caption else 0.9,
            title_caption=title_caption,
            quality_warnings=warnings,
            metadata={"encoding": encoding, "delimiter": repr(delimiter)},
        )


def _looks_like_signed_number(val: str) -> bool:
    if not val or val[0] not in ("+", "-"):
        return False
    rest = val[1:].replace(",", "").strip()
    try:
        float(rest)
        return True
    except ValueError:
        return False
