"""Normalizes raw extracted cell grids into typed/raw SQLite-ready NormalizedTableBundles."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend.app.structured.contracts import (
    InferredColumnSpec,
    NormalizedTableBundle,
    RawExtractedTable,
)
from backend.app.structured.data_profiler import DataProfiler
from backend.app.structured.schema_inference import (
    canonicalize_headers,
    parse_typed_cell,
    slugify_identifier,
    summarize_column_spec,
)


class TableNormalizer:
    """Produces non-destructive raw + typed row bundles with exact cell precision."""

    @staticmethod
    def normalize(raw_table: RawExtractedTable) -> NormalizedTableBundle:
        header_pairs = canonicalize_headers(raw_table.headers)
        col_cnt = len(header_pairs)

        col_values: list[list[str | None]] = [[] for _ in range(col_cnt)]
        for row in raw_table.rows:
            for ci in range(col_cnt):
                val = row[ci] if ci < len(row) else None
                col_values[ci].append(val)

        columns: list[InferredColumnSpec] = []
        for ci, (raw_h, canon_h) in enumerate(header_pairs):
            columns.append(
                summarize_column_spec(
                    col_idx=ci,
                    raw_header=raw_h,
                    canonical_name=canon_h,
                    raw_values=col_values[ci],
                )
            )

        normalized_rows: list[dict[str, Any]] = []
        typed_only: list[dict[str, Any]] = []
        row_hashes: list[str] = []

        for r_idx, row in enumerate(raw_table.rows):
            raw_cells: dict[str, str | None] = {}
            typed_cells: dict[str, Any] = {}
            for ci, col in enumerate(columns):
                raw_v = row[ci] if ci < len(row) else None
                raw_cells[col.canonical_name] = raw_v
                typed_cells[col.canonical_name] = parse_typed_cell(raw_v, col.inferred_type)

            row_payload = json.dumps(raw_cells, sort_keys=True, ensure_ascii=False)
            row_hash = hashlib.sha256(row_payload.encode("utf-8")).hexdigest()
            row_hashes.append(row_hash)
            typed_only.append(typed_cells)
            normalized_rows.append(
                {
                    "row_index": r_idx,
                    "raw_cells": raw_cells,
                    "typed_cells": typed_cells,
                    "row_hash": row_hash,
                }
            )

        profile_summary, quality_warnings = DataProfiler.build_profile(
            columns=columns,
            typed_rows=typed_only,
            row_hashes=row_hashes,
            extraction_warnings=raw_table.quality_warnings,
        )

        return NormalizedTableBundle(
            raw_table=raw_table,
            canonical_name=slugify_identifier(raw_table.table_name, "table"),
            columns=columns,
            normalized_rows=normalized_rows,
            quality_warnings=quality_warnings,
            profile_summary=profile_summary,
        )
