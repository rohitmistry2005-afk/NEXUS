"""Non-destructive data profiling and data quality diagnostics for normalized tables."""

from __future__ import annotations

import statistics
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any

from backend.app.structured.contracts import (
    NUMERIC_STRUCTURED_TYPES,
    InferredColumnSpec,
    QualitySeverity,
    StructuredType,
)


class DataProfiler:
    """Computes column/table statistical profiles and non-destructive quality warnings."""

    @staticmethod
    def build_profile(
        *,
        columns: list[InferredColumnSpec],
        typed_rows: list[dict[str, Any]],
        row_hashes: list[str],
        extraction_warnings: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        row_count = len(typed_rows)
        col_count = len(columns)
        total_cells = max(1, row_count * max(1, col_count))
        total_nulls = sum(c.null_count for c in columns)
        completeness = round(max(0.0, 1.0 - (total_nulls / float(total_cells))), 4)

        seen_hashes: set[str] = set()
        dup_rows = 0
        for rh in row_hashes:
            if rh in seen_hashes:
                dup_rows += 1
            else:
                seen_hashes.add(rh)

        warnings: list[dict[str, Any]] = list(extraction_warnings)
        if dup_rows > 0:
            warnings.append(
                {
                    "code": "DUPLICATE_ROWS_DETECTED",
                    "severity": QualitySeverity.INFO.value,
                    "message": f"{dup_rows} duplicate row(s) detected in table.",
                }
            )

        col_profiles: list[dict[str, Any]] = []
        for col in columns:
            if row_count > 0 and (col.null_count / float(row_count)) >= 0.4:
                warnings.append(
                    {
                        "code": "HIGH_NULL_RATE",
                        "severity": QualitySeverity.WARNING.value,
                        "column": col.canonical_name,
                        "message": (
                            f"Column '{col.raw_header}' has {col.null_count}/{row_count} "
                            "null/missing values."
                        ),
                    }
                )
            for note in col.quality_notes:
                if "mixed non-numeric" in note.lower() or "leading zeros" in note.lower():
                    warnings.append(
                        {
                            "code": "COLUMN_QUALITY_NOTE",
                            "severity": QualitySeverity.INFO.value,
                            "column": col.canonical_name,
                            "message": f"{col.raw_header}: {note}",
                        }
                    )

            vals = [
                r.get(col.canonical_name)
                for r in typed_rows
                if r.get(col.canonical_name) is not None
            ]
            entry: dict[str, Any] = {
                "column_index": col.column_index,
                "raw_header": col.raw_header,
                "canonical_name": col.canonical_name,
                "inferred_type": col.inferred_type,
                "distinct_count": col.distinct_count,
                "null_count": col.null_count,
                "min_value": col.min_value,
                "max_value": col.max_value,
                "mean_value": col.mean_value,
                "sum_value": col.sum_value,
                "sample_values": col.sample_values[:5],
            }

            if col.inferred_type in NUMERIC_STRUCTURED_TYPES and vals:
                decs: list[Decimal] = []
                non_finite_count = 0
                for v in vals:
                    try:
                        d = Decimal(str(v))
                        if d.is_finite():
                            decs.append(d)
                        else:
                            non_finite_count += 1
                    except (InvalidOperation, ValueError):
                        non_finite_count += 1
                if non_finite_count > 0:
                    warnings.append(
                        {
                            "code": "NON_FINITE_OR_INVALID_NUMERIC_VALUES",
                            "severity": QualitySeverity.WARNING.value,
                            "column": col.canonical_name,
                            "message": (
                                f"Column '{col.raw_header}' contains {non_finite_count} "
                                "non-finite or non-numeric value(s) excluded from statistics."
                            ),
                        }
                    )
                if decs:
                    med = statistics.median(decs)
                    med_dec = Decimal(str(med))
                    entry["median_value_exact"] = str(med_dec)
                    entry["median_value"] = (
                        float(round(med_dec, 6))
                        if abs(med_dec) <= Decimal(9007199254740991)
                        else None
                    )
            elif (
                col.inferred_type
                in (
                    StructuredType.CATEGORICAL.value,
                    StructuredType.BOOLEAN.value,
                )
                and vals
            ):
                top_counts = Counter(str(v) for v in vals).most_common(5)
                entry["top_values"] = [{"value": k, "count": cnt} for k, cnt in top_counts]

            col_profiles.append(entry)

        summary = {
            "row_count": row_count,
            "column_count": col_count,
            "total_null_cells": total_nulls,
            "completeness_ratio": completeness,
            "duplicate_row_count": dup_rows,
            "numeric_columns": [
                c.canonical_name for c in columns if c.inferred_type in NUMERIC_STRUCTURED_TYPES
            ],
            "categorical_columns": [
                c.canonical_name
                for c in columns
                if c.inferred_type == StructuredType.CATEGORICAL.value
            ],
            "identifier_columns": [
                c.canonical_name
                for c in columns
                if c.inferred_type == StructuredType.IDENTIFIER.value
            ],
            "columns": col_profiles,
        }
        return summary, warnings
