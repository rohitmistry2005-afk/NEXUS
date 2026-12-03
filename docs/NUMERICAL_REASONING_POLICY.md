# NEXUS Numerical Reasoning & Analytical Safety Policy (Phase 7)

## 1. Core Security & Accuracy Mandate

Language models must **never** perform unverified mental arithmetic over tabular rows, write raw SQL against application databases, or generate executable Python (`eval`, `exec`, `pandas` codegen) in NEXUS. All filtering, grouping, sorting, extrema, and aggregations are computed deterministically over typed structured rows and verified post-generation.

## 2. Typed Analytical Query Plan (`StructuredQueryPlan`)

Every analytical query compiles into and executes via a strict Pydantic v2 AST (`backend/app/structured/query_contracts.py`):

- **Allowed `operation` values**: `select`, `filter`, `aggregate`, `group_aggregate`, `top_n`, `compare_groups`, `profile_summary`.
- **Allowed `FilterOp` values**: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`, `is_null`, `is_not_null`.
- **Allowed `AggFunc` values**: `count`, `count_non_null`, `count_distinct`, `sum`, `avg`, `mean`, `min`, `max`, `median`, `stddev`.
- **Null & Rounding Fields**: `null_ordering` (`nulls_last` / `nulls_first`), optional `rounding_decimals`, `plan_version`.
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
2. **`AnalyticsEngine` & Schema Semantics**:
   - Preserves exact Python `Decimal` arithmetic (`ROUND_HALF_UP`) with lossless canonical strings in `exact_metrics`, `exact_groups`, and `exact_absolute_difference` alongside backwards-compatible JSON slots.
   - Enforces schema-aware comparisons (`identifier` `"001" != "01" != "1"`, chronological `date`/`datetime`, finite `Decimal` numeric ordering `2 < 10 < 100`), explicit null rules, batch-level deadlines (`structured_query_timeout_seconds=10.0`) + cancellation (`cancel_event`), `ResourceGuard` admission, and reproducible SHA-256 `plan_hash` / `result_hash` lineage.
3. **Explicit Null & Invalid Semantics (`NULL_SEMANTICS_POLICY`)**:
   - `count` counts all matched rows; `count_non_null` excludes `NULL`; `count_distinct` respects column type; `sum`/`avg`/`min`/`max`/`median`/`stddev` return `None` (`UNAVAILABLE`) when zero valid finite values exist and report `PARTIAL_INVALID` when `NaN`/`Infinity`/invalid tokens are excluded.
4. **Audit Persistence (`AnalyticalQueryRun`)**:
   - Every query run persists full lineage, diagnostics, and hashes (`0010_structured_reliability_hardening`), inspectable at `GET /api/v1/analytics/runs/{run_id}` and marked `INTERRUPTED` on startup if incomplete.

## 4. Numerical Grounding & Citation Provenance

- **`[T#]` & Sample `C#` Provenance**: Table evidence links to `table_id`, `source_id`, `analytical_query_run_id`, full `lineage_json`, and sample cell references explicitly labeled `"evidence_role": "sample_supporting_cell"`.
- **`NumericalValidator` (`backend/app/structured/numerical_validator.py`)**:
  - Parses signed numbers (`-?[0-9]...`), dates, and citations; enforces exact matching (or explicit 2-decimal quantization) for counts, sums, extrema, and comparisons, and bounded relative tolerance (`<= 1e-4`) strictly for division metrics (`avg`/`mean`/`stddev`). External LLM outputs failing numerical grounding automatically fall back to the authoritative `AnalyticsEngine` answer.

## 5. Local Execution & Dual-Opt-In External Structured Privacy

- **Local Default (`structured_analysis`)**: Natural-language table questions run 100% locally via `QueryPlanner` -> `QueryValidator` -> `AnalyticsEngine` -> `LocalExtractiveProvider`, returning exact computed answers with zero external transmission.
- **External Generation Opt-In (`PrivacyGate.evaluate_external_structured_request`)**:
  - Controlled independently by `NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION=false` (server default) **plus** per-request `allow_external_generation=true` and `allow_external_structured_generation=true`, bounded by `NEXUS_STRUCTURED_EXTERNAL_MAX_PAYLOAD_BYTES=65536`.
  - When external structured transmission is requested while disabled, `PrivacyGate` raises HTTP `403` (`ExternalStructuredNotAuthorizedError`).
  - `GenerationRun` audits `external_structured_authorized` and `external_structured_payload_bytes` alongside `external_visual_authorized` and `external_image_payload_bytes`.
