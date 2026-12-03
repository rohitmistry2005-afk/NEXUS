"""Native table extractors for PDF (PyMuPDF find_tables) and DOCX (merge-safe python-docx)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
from docx import Document

from backend.app.core.config import Settings
from backend.app.structured.contracts import QualitySeverity, RawExtractedTable


class DocumentTableExtractor:
    """Extracts structured tables from native PDF and DOCX documents without double counting."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def extract_pdf_tables(
        self, file_path: Path, *, source_name: str | None = None
    ) -> list[RawExtractedTable]:
        tables: list[RawExtractedTable] = []
        max_tables = self._settings.structured_max_tables_per_source
        max_cols = self._settings.structured_max_columns_per_table
        max_rows = self._settings.structured_max_rows_per_table
        max_cell = self._settings.structured_max_cell_chars
        base = (source_name or file_path.stem).rsplit(".", 1)[0]

        with pymupdf.open(str(file_path)) as doc:
            for page_idx in range(min(len(doc), self._settings.max_pdf_pages)):
                if len(tables) >= max_tables:
                    break
                page = doc[page_idx]
                page_no = page_idx + 1
                try:
                    finder = page.find_tables()
                    found = list(getattr(finder, "tables", []) or [])
                except Exception:
                    continue

                for local_idx, tbl in enumerate(found):
                    if len(tables) >= max_tables:
                        break
                    grid = tbl.extract() or []
                    clean_grid = [
                        [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]
                        for row in grid
                        if any(c is not None and str(c).strip() for c in row)
                    ]
                    if len(clean_grid) < 2 or len(clean_grid[0]) < 2:
                        continue
                    col_cnt = min(len(clean_grid[0]), max_cols)
                    headers = [
                        (clean_grid[0][ci] or f"col_{ci + 1}")[:250] for ci in range(col_cnt)
                    ]
                    data_rows = []
                    for row in clean_grid[1 : max_rows + 1]:
                        padded = [
                            (row[ci][:max_cell] if ci < len(row) and row[ci] else None)
                            for ci in range(col_cnt)
                        ]
                        data_rows.append(padded)

                    bbox = (
                        [round(float(x), 2) for x in tbl.bbox]
                        if getattr(tbl, "bbox", None)
                        else None
                    )
                    tables.append(
                        RawExtractedTable(
                            table_name=f"{base}:p{page_no}_t{local_idx + 1}",
                            sheet_name=None,
                            table_index=len(tables),
                            source_page_number=page_no,
                            extraction_method="PYMUPDF_FIND_TABLES",
                            headers=headers,
                            rows=data_rows,
                            header_confidence=0.85,
                            bounding_box_pdf=bbox,
                            quality_warnings=[],
                            metadata={"page_number": page_no, "local_table_index": local_idx},
                        )
                    )
        return tables

    def extract_docx_tables(
        self, file_path: Path, *, source_name: str | None = None
    ) -> list[RawExtractedTable]:
        tables: list[RawExtractedTable] = []
        max_tables = self._settings.structured_max_tables_per_source
        max_cols = self._settings.structured_max_columns_per_table
        max_rows = self._settings.structured_max_rows_per_table
        max_cell = self._settings.structured_max_cell_chars
        base = (source_name or file_path.stem).rsplit(".", 1)[0]

        doc = Document(str(file_path))
        for local_idx, tbl in enumerate(doc.tables):
            if len(tables) >= max_tables:
                break
            raw_grid: list[list[str | None]] = []
            merged_warnings: list[dict[str, Any]] = []
            had_merged = False

            for row in tbl.rows[: max_rows + 1]:
                row_vals: list[str | None] = []
                prev_tc = None
                for cell in row.cells[:max_cols]:
                    tc = cell._tc
                    if tc is prev_tc:
                        # Horizontal span continuation -> preserve column slot cleanly as None
                        had_merged = True
                        row_vals.append(None)
                        continue
                    prev_tc = tc
                    # Check vertical merge continuation
                    v_merge = tc.xpath("./w:tcPr/w:vMerge")
                    is_v_cont = bool(
                        v_merge
                        and v_merge[0].get(
                            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
                        )
                        != "restart"
                    )
                    if is_v_cont:
                        had_merged = True
                        row_vals.append(None)
                    else:
                        txt = " ".join((cell.text or "").split()).strip()
                        row_vals.append(txt[:max_cell] if txt else None)
                if any(v is not None for v in row_vals):
                    raw_grid.append(row_vals)

            if len(raw_grid) < 2 or len(raw_grid[0]) < 2:
                continue

            col_cnt = len(raw_grid[0])
            headers = [(raw_grid[0][ci] or f"col_{ci + 1}")[:250] for ci in range(col_cnt)]
            data_rows: list[list[str | None]] = []
            for row in raw_grid[1:]:
                padded = list(row[:col_cnt]) + [None] * max(0, col_cnt - len(row))
                data_rows.append(padded)

            if had_merged:
                merged_warnings.append(
                    {
                        "code": "DOCX_MERGED_CELLS_DEDUPED",
                        "severity": QualitySeverity.INFO.value,
                        "message": "Merged table cells deduplicated to avoid double counting.",
                    }
                )

            tables.append(
                RawExtractedTable(
                    table_name=f"{base}:docx_t{local_idx + 1}",
                    sheet_name=None,
                    table_index=len(tables),
                    source_page_number=None,
                    extraction_method="PYTHON_DOCX_TABLES",
                    headers=headers,
                    rows=data_rows,
                    header_confidence=0.9,
                    quality_warnings=merged_warnings,
                    metadata={"docx_table_index": local_idx, "had_merged_cells": had_merged},
                )
            )
        return tables
