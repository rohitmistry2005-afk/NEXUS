"""Safe Excel (.xlsx) workbook validator and multi-sheet table extractor."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as SafeET
from openpyxl import load_workbook

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmptyDocumentError,
    InvalidDocumentFormatError,
    StructuredDataError,
    UnsafeDocumentArchiveError,
)
from backend.app.structured.contracts import QualitySeverity, RawExtractedTable


def validate_xlsx_archive(file_path: Path, settings: Settings) -> list[str]:
    """Validate .xlsx ZIP container against bombs, macros, external links, & XML DTD/XXE."""
    warnings: list[str] = []
    max_entries = settings.structured_xlsx_max_entries
    max_uncompressed = settings.structured_xlsx_max_uncompressed_bytes
    max_ratio = settings.structured_xlsx_max_compression_ratio

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise EmptyDocumentError("Excel workbook archive is empty.")
            if len(infos) > max_entries:
                raise UnsafeDocumentArchiveError(
                    f"XLSX archive entry count ({len(infos)}) exceeds limit ({max_entries})."
                )

            total_observed = 0
            has_workbook_xml = False
            for info in infos:
                name = info.filename
                lower_name = name.lower()
                if ".." in Path(name).parts or name.startswith(("/", "\\")):
                    raise UnsafeDocumentArchiveError("XLSX contains path traversal archive entry.")
                if (info.external_attr >> 16) & 0o120000 == 0o120000:
                    raise UnsafeDocumentArchiveError("XLSX contains unsafe symlink archive entry.")
                if "vbaproject.bin" in lower_name or lower_name.endswith(".xlsm"):
                    raise UnsafeDocumentArchiveError(
                        "Macro-enabled spreadsheets (vbaProject.bin) are strictly rejected."
                    )
                if "externallinks/" in lower_name:
                    raise UnsafeDocumentArchiveError(
                        "Spreadsheets with external workbook links are rejected for security."
                    )
                if lower_name == "xl/workbook.xml":
                    has_workbook_xml = True

                if info.compress_size > 0:
                    ratio = info.file_size / float(info.compress_size)
                    if ratio > max_ratio:
                        raise UnsafeDocumentArchiveError(
                            "XLSX archive compression ratio exceeds safe threshold."
                        )

                entry_bytes = 0
                raw_chunks = bytearray()
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(65536)
                        if not chunk:
                            break
                        entry_bytes += len(chunk)
                        total_observed += len(chunk)
                        if total_observed > max_uncompressed:
                            raise UnsafeDocumentArchiveError(
                                "XLSX cumulative uncompressed size exceeds configured limit."
                            )
                        if len(raw_chunks) < 2_000_000:
                            raw_chunks.extend(chunk)

                if (
                    lower_name.endswith(".xml") or lower_name.endswith(".rels")
                ) and entry_bytes > 0:
                    prefix = bytes(raw_chunks[:2048]).upper()
                    if b"<!ENTITY" in prefix or b"<!DOCTYPE" in prefix:
                        raise UnsafeDocumentArchiveError(
                            f"Prohibited XML DOCTYPE/ENTITY declaration in '{name}'."
                        )
                    if len(raw_chunks) == entry_bytes:
                        try:
                            SafeET.fromstring(bytes(raw_chunks))
                        except Exception as exc:
                            raise InvalidDocumentFormatError(
                                f"Malformed XML inside XLSX entry '{name}': {exc}"
                            ) from exc

            if not has_workbook_xml:
                raise InvalidDocumentFormatError(
                    "Missing required xl/workbook.xml in XLSX archive."
                )
    except (UnsafeDocumentArchiveError, InvalidDocumentFormatError, EmptyDocumentError):
        raise
    except zipfile.BadZipFile as exc:
        raise InvalidDocumentFormatError("Corrupted XLSX ZIP archive.") from exc
    except Exception as exc:
        raise InvalidDocumentFormatError(
            f"Malformed XLSX workbook: {exc.__class__.__name__}"
        ) from exc

    return warnings


class ExcelTableExtractor:
    """Safely extracts tables from .xlsx sheets using cached values & formula diagnostics."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def extract(
        self, file_path: Path, *, source_name: str | None = None
    ) -> list[RawExtractedTable]:
        archive_warnings = validate_xlsx_archive(file_path, self._settings)
        wb_values = None
        wb_formulas = None
        tables: list[RawExtractedTable] = []

        try:
            wb_values = load_workbook(filename=str(file_path), data_only=True, read_only=False)
            wb_formulas = load_workbook(filename=str(file_path), data_only=False, read_only=True)

            sheet_names = list(wb_values.sheetnames)
            max_sheets = self._settings.structured_max_sheets_per_workbook
            if len(sheet_names) > max_sheets:
                sheet_names = sheet_names[:max_sheets]
                archive_warnings.append(
                    f"Workbook exceeded {max_sheets} sheets; extra sheets skipped cleanly."
                )

            max_rows = self._settings.structured_max_rows_per_table
            max_cols = self._settings.structured_max_columns_per_table
            max_cell = self._settings.structured_max_cell_chars
            total_rows_acc = 0

            for tbl_idx, sname in enumerate(sheet_names):
                if len(tables) >= self._settings.structured_max_tables_per_source:
                    break
                ws_val = wb_values[sname]
                ws_form = wb_formulas[sname] if sname in wb_formulas.sheetnames else None

                # Build top-left lookup for merged cell header/label propagation without duplication
                merged_top_vals: dict[tuple[int, int], Any] = {}
                for m_range in ws_val.merged_cells.ranges:
                    top_val = ws_val.cell(m_range.min_row, m_range.min_col).value
                    for rr in range(m_range.min_row, min(m_range.max_row + 1, m_range.min_row + 3)):
                        for cc in range(m_range.min_col, m_range.max_col + 1):
                            merged_top_vals[(rr, cc)] = top_val

                raw_matrix: list[list[Any]] = []
                for r_idx in range(1, min(ws_val.max_row + 1, max_rows + 5)):
                    row_vals: list[Any] = []
                    has_any = False
                    for c_idx in range(1, min(ws_val.max_column + 1, max_cols + 1)):
                        v = ws_val.cell(r_idx, c_idx).value
                        if v is None and (r_idx, c_idx) in merged_top_vals and r_idx <= 3:
                            v = merged_top_vals[(r_idx, c_idx)]
                        if v is not None and str(v).strip() != "":
                            has_any = True
                        row_vals.append(v)
                    if has_any:
                        raw_matrix.append((r_idx, row_vals))  # type: ignore[arg-type]

                if len(raw_matrix) < 2:
                    continue

                # Trim entirely blank trailing columns
                max_used_col = 0
                for _r_num, rvals in raw_matrix:
                    for ci, v in enumerate(rvals):
                        if v is not None and str(v).strip() != "":
                            max_used_col = max(max_used_col, ci + 1)
                if max_used_col < 1:
                    continue
                if max_used_col > max_cols:
                    raise StructuredDataError(
                        f"Sheet '{sname}' column count ({max_used_col}) exceeds {max_cols}."
                    )

                # Detect optional 1-cell sheet title preamble above real multi-column header
                title_caption: str | None = None
                hdr_pos = 0
                first_row_nonempty = sum(
                    1 for v in raw_matrix[0][1][:max_used_col] if v is not None
                )
                if len(raw_matrix) >= 3 and first_row_nonempty == 1:
                    second_nonempty = sum(
                        1 for v in raw_matrix[1][1][:max_used_col] if v is not None
                    )
                    if second_nonempty >= 2:
                        title_caption = str(
                            next(v for v in raw_matrix[0][1][:max_used_col] if v is not None)
                        ).strip()[:500]
                        hdr_pos = 1

                hdr_row_num, hdr_vals = raw_matrix[hdr_pos]
                headers = [
                    str(v).strip()[:250] if v is not None and str(v).strip() else f"col_{i + 1}"
                    for i, v in enumerate(hdr_vals[:max_used_col])
                ]

                # Check cached formula integrity safely via companion read-only formula workbook
                uncached_formula_cells = 0
                formula_cells = 0
                formula_check_rows: dict[int, list[Any]] = {}
                if ws_form is not None:
                    for f_r_idx, f_row in enumerate(
                        ws_form.iter_rows(
                            min_row=1,
                            max_row=min(ws_val.max_row, max_rows + 5),
                            max_col=max_used_col,
                            values_only=True,
                        ),
                        start=1,
                    ):
                        formula_check_rows[f_r_idx] = list(f_row)

                data_entries = raw_matrix[hdr_pos + 1 :]
                sheet_warnings: list[dict[str, Any]] = [
                    {
                        "code": "ARCHIVE_WARNING",
                        "severity": QualitySeverity.WARNING.value,
                        "message": w,
                    }
                    for w in archive_warnings
                ]
                if len(data_entries) > max_rows:
                    data_entries = data_entries[:max_rows]
                    sheet_warnings.append(
                        {
                            "code": "ROW_LIMIT_TRUNCATED",
                            "severity": QualitySeverity.WARNING.value,
                            "message": f"Sheet '{sname}' truncated at {max_rows} rows.",
                        }
                    )

                rows_out: list[list[str | None]] = []
                for orig_r_idx, rvals in data_entries:
                    if total_rows_acc >= self._settings.structured_max_total_rows_per_source:
                        sheet_warnings.append(
                            {
                                "code": "SOURCE_TOTAL_ROW_CAP",
                                "severity": QualitySeverity.WARNING.value,
                                "message": "Cumulative workbook row budget reached cleanly.",
                            }
                        )
                        break
                    total_rows_acc += 1
                    fvals = formula_check_rows.get(orig_r_idx, [])
                    cleaned_cells: list[str | None] = []
                    for ci in range(max_used_col):
                        v = rvals[ci] if ci < len(rvals) else None
                        raw_f = fvals[ci] if ci < len(fvals) else None
                        is_formula = isinstance(raw_f, str) and raw_f.startswith("=")
                        if is_formula:
                            formula_cells += 1
                            if v is None:
                                uncached_formula_cells += 1
                        if v is None:
                            cleaned_cells.append(None)
                        else:
                            sval = str(v).strip()
                            cleaned_cells.append(sval[:max_cell] if sval else None)
                    rows_out.append(cleaned_cells)

                if uncached_formula_cells > 0:
                    sheet_warnings.append(
                        {
                            "code": "UNCACHED_FORMULA_CELLS",
                            "severity": QualitySeverity.WARNING.value,
                            "message": (
                                f"{uncached_formula_cells} Excel formula cell(s) have no cached "
                                "evaluated value; stored cleanly as NULL (formulas never executed)."
                            ),
                        }
                    )
                elif formula_cells > 0:
                    sheet_warnings.append(
                        {
                            "code": "CACHED_FORMULA_VALUES_USED",
                            "severity": QualitySeverity.INFO.value,
                            "message": (
                                f"{formula_cells} formula cell(s) imported safely using cached "
                                "workbook values."
                            ),
                        }
                    )

                base_name = (source_name or file_path.stem).rsplit(".", 1)[0]
                tables.append(
                    RawExtractedTable(
                        table_name=f"{base_name}:{sname}",
                        sheet_name=sname,
                        table_index=len(tables),
                        source_page_number=None,
                        extraction_method="OPENPYXL_XLSX_SAFE",
                        headers=headers,
                        rows=rows_out,
                        header_confidence=0.95 if not title_caption else 0.9,
                        title_caption=title_caption,
                        quality_warnings=sheet_warnings,
                        metadata={
                            "sheet_index": tbl_idx,
                            "header_row_1based": hdr_row_num,
                            "formula_cells": formula_cells,
                            "uncached_formula_cells": uncached_formula_cells,
                        },
                    )
                )
        finally:
            if wb_values is not None:
                wb_values.close()
            if wb_formulas is not None:
                wb_formulas.close()

        if not tables:
            raise EmptyDocumentError("Excel workbook contains no sheets with tabular data.")
        return tables
