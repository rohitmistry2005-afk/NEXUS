"""Generates compact semantic summaries & row-group representations for MiniLM indexing."""

from __future__ import annotations

from typing import Any

from backend.app.structured.contracts import InferredColumnSpec, NormalizedTableBundle


def build_table_semantic_summary(
    *,
    table_name: str,
    source_filename: str,
    sheet_name: str | None,
    page_number: int | None,
    row_count: int,
    columns: list[InferredColumnSpec] | list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    title_caption: str | None = None,
) -> str:
    """Create bounded semantic overview of schema, entities, ranges, & sample rows for MiniLM."""
    loc_parts = [f"source={source_filename}"]
    if sheet_name:
        loc_parts.append(f"sheet={sheet_name}")
    if page_number is not None:
        loc_parts.append(f"page={page_number}")
    if title_caption:
        loc_parts.append(f"caption={title_caption}")

    lines = [
        f"Structured Table '{table_name}' ({', '.join(loc_parts)}, "
        f"rows={row_count}, cols={len(columns)})."
    ]
    col_descs: list[str] = []
    for c in columns:
        if isinstance(c, dict):
            cname = c.get("raw_header") or c.get("canonical_name")
            ctype = c.get("inferred_type")
            samples = c.get("sample_values") or []
            smin, smax = c.get("min_value"), c.get("max_value")
        else:
            cname = c.raw_header
            ctype = c.inferred_type
            samples = c.sample_values
            smin, smax = c.min_value, c.max_value
        rng = f" range=[{smin}..{smax}]" if smin is not None and smax is not None else ""
        samp = f" examples={','.join(str(s) for s in samples[:3])}" if samples else ""
        col_descs.append(f"{cname} ({ctype}{rng}{samp})")
    lines.append("Columns: " + "; ".join(col_descs) + ".")

    if sample_rows:
        lines.append("Sample rows:")
        for r in sample_rows[:5]:
            raw = r.get("raw_cells") or r
            kv = ", ".join(f"{k}={v}" for k, v in list(raw.items())[:12] if v is not None)
            if kv:
                lines.append(f"- {kv}")
    return "\n".join(lines)[:4000]


def build_table_text_units_for_bundle(
    *,
    bundle: NormalizedTableBundle,
    source_filename: str,
    group_size: int = 20,
    max_groups: int = 8,
) -> list[dict[str, Any]]:
    """Build compact text units representing a table overview + bounded row windows for chunking."""
    overview = build_table_semantic_summary(
        table_name=bundle.raw_table.table_name,
        source_filename=source_filename,
        sheet_name=bundle.raw_table.sheet_name,
        page_number=bundle.raw_table.source_page_number,
        row_count=len(bundle.normalized_rows),
        columns=bundle.columns,
        sample_rows=bundle.normalized_rows[:5],
        title_caption=bundle.raw_table.title_caption,
    )
    units: list[dict[str, Any]] = [
        {
            "unit_type": "table_schema_summary",
            "text": overview,
            "page_number": bundle.raw_table.source_page_number,
            "metadata": {
                "table_name": bundle.raw_table.table_name,
                "sheet_name": bundle.raw_table.sheet_name,
                "extraction_method": bundle.raw_table.extraction_method,
            },
        }
    ]

    total_rows = len(bundle.normalized_rows)
    if total_rows > 0:
        for grp_idx, start in enumerate(range(0, total_rows, max(1, group_size))):
            if grp_idx >= max_groups:
                break
            chunk_rows = bundle.normalized_rows[start : start + group_size]
            row_lines = [
                f"Table '{bundle.raw_table.table_name}' rows {start + 1}-{start + len(chunk_rows)}:"
            ]
            for r in chunk_rows:
                raw = r["raw_cells"]
                kv = ", ".join(f"{k}: {v}" for k, v in list(raw.items())[:12] if v is not None)
                if kv:
                    row_lines.append(f"row[{r['row_index']}] {kv}")
            units.append(
                {
                    "unit_type": "table_row_group",
                    "text": "\n".join(row_lines)[:4000],
                    "page_number": bundle.raw_table.source_page_number,
                    "metadata": {
                        "table_name": bundle.raw_table.table_name,
                        "row_start": start,
                        "row_end": start + len(chunk_rows) - 1,
                    },
                }
            )
    return units
