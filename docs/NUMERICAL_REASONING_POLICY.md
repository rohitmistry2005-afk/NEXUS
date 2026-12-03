# NEXUS Numerical Reasoning & Analytical Safety Policy (Phase 7)

## 1. Core Security & Accuracy Mandate

Language models must **never** perform unverified mental arithmetic over tabular rows, write raw SQL against application databases, or generate executable Python (`eval`, `exec`, `pandas` codegen) in NEXUS. All filtering, grouping, sorting, extrema, and aggregations are computed deterministically over typed structured rows and verified post-generation.

## 2. Typed Analytical Query Plan (`StructuredQueryPlan`)

Every analytical query compiles into and executes via a strict Pydantic v2 AST (`backend/app/structured/query_contracts.py`):

- **Allowed `operation` values**: `select`, `filter`, `aggregate`, `group_aggregate`, `top_n`, `compare_groups`, `profile_summary`.
- **Allowed `FilterOp` values**: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`.
- **Allowed `AggFunc` values**: `count`, `sum`, `avg`, `min`, `max`.
- **Structural Bounds**:
  - `select_columns <= 32`
  - `filters <= 10`
  - `group_by <= 4`
  - `aggregations <= 6`
  - `sort_by <= 3`
  - `1 <= limit <= 100`
  - `compare_values <= 2`
  - Row scan ceiling: `NEXUS_STRUCTURED_MAX_SCAN_ROWS=5000` (configurable up to `50,000`).

## 3. Validation, Execution & Persistence

1. **`QueryValidator` (`backend/app/structured/query_validator.py`)**:
   - Resolves `raw_header` and `canonical_name` references strictly against the target table's persisted `StructuredColumn` schema; rejects unknown columns with `422` (`AnalyticalQueryValidationError`).
   - Enforces type compatibility: rejects numeric aggregations (`sum`, `avg`) on non-numeric columns (such as `identifier`, `categorical`, `text`, `boolean`).
   - Validates operator shapes (`in` requires a list/tuple/set) and aggregation sort aliases.
2. **`QueryPlanner`**:
   - Translates natural-language analytical questions deterministically into validated `StructuredQueryPlan` objects (filtering, grouping, top-N, comparison, extrema, totals/averages).
3. **`AnalyticsEngine`**:
   - Executes validated plans in-memory over bounded table rows using Python `Decimal` precision for sums/averages/comparisons and emits `result_rows`, `result_summary`, `row_count_scanned`, `execution_ms`, and `C#` cell/row provenance references.
4. **Audit Persistence (`AnalyticalQueryRun`)**:
   - Every query run (via `POST /api/v1/tables/{table_id}/query` or structured RAG) is persisted to `analytical_query_runs` and inspectable at `GET /api/v1/analytics/runs/{run_id}`.

## 4. Numerical Grounding & Citation Provenance

- **`[T#]` Citations**: Table evidence referenced in chat answers carries structured citation provenance linking to `table_id`, `source_id`, `analytical_query_run_id`, and `C#` cell/row coordinates.
- **`NumericalValidator` (`backend/app/structured/numerical_validator.py`)**:
  - Parses numeric figures from generated answers (excluding `[E#]`, `[V#]`, `[T#]`, `[C#]` citation tags and small structural integers `< 10`), and verifies each figure against computed `AnalyticsEngine` metrics within `Decimal("0.05")` tolerance. Any discrepancy emits explicit grounding warnings.

## 5. Local Execution & Dual-Opt-In External Structured Privacy

- **Local Default (`structured_analysis`)**: Natural-language table questions run 100% locally via `QueryPlanner` -> `QueryValidator` -> `AnalyticsEngine` -> `LocalExtractiveProvider`, returning exact computed answers with zero external transmission.
- **External Generation Opt-In (`PrivacyGate.evaluate_external_structured_request`)**:
  - Controlled independently by `NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION=false` (server default) **plus** per-request `allow_external_generation=true` and `allow_external_structured_generation=true`, bounded by `NEXUS_STRUCTURED_EXTERNAL_MAX_PAYLOAD_BYTES=65536`.
  - When external structured transmission is requested while disabled, `PrivacyGate` raises HTTP `403` (`ExternalStructuredNotAuthorizedError`).
  - `GenerationRun` audits `external_structured_authorized` and `external_structured_payload_bytes` alongside `external_visual_authorized` and `external_image_payload_bytes`.
