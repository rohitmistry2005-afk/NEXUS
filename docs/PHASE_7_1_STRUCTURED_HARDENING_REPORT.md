# NEXUS Phase 7.1 Implementation Report — Structured Intelligence Reliability Hardening

## 1. Confirmed Defects Resolved

1. **End-to-End Decimal Loss in Aggregations & Comparisons (`analytics_engine.py`, `schema_inference.py`, `data_profiler.py`)**:
   - *Prior Defect*: `_compute_agg()` rounded sums/averages via `round(float(...), 6)` and converted `min`/`max` to binary floats; `compare_groups` rounded differences via `float(...)`.
   - *Fix*: Preserved exact `Decimal` arithmetic (`ROUND_HALF_UP` policy, `structured_decimal_precision_digits=12`), lossless canonical string representation in `exact_metrics`, `exact_groups`, `exact_absolute_difference`, and exact `int`/`Decimal` strings when exceeding safe IEEE-754 integer precision (`2^53`), while keeping backwards-compatible JSON numeric fields where lossless.
2. **Schema-Unaware Identifier Filtering (`analytics_engine.py`)**:
   - *Prior Defect*: `_matches_filter()` parsed cell strings with `_to_decimal` unconditionally, equating `"001"`, `"01"`, and `"1"`.
   - *Fix*: Filter comparisons, grouping, distinct counting, and sorting now inspect `column.inferred_type`: `identifier` strictly uses string semantics; numeric types use finite `Decimal` semantics; `date`/`datetime` use chronological parsing; `boolean` uses boolean tokens.
3. **Silent Zero Fabrication & `NaN`/`Infinity` Handling (`schema_inference.py`, `analytics_engine.py`)**:
   - *Prior Defect*: `_compute_agg()` returned `0` when zero valid numeric values existed for `sum`, treated `"nan"` as null, and omitted invalid/missing diagnostics.
   - *Fix*: Separated `missing_count` (NULL/empty) from `invalid_count` (`NaN`, `Infinity`, `-Infinity`, unparseable strings). When `valid_count == 0`, aggregates return `None` with `completeness_status="UNAVAILABLE"`; partial invalid data sets `completeness_status="PARTIAL_INVALID"` and emits explicit warnings.
4. **Type-Aware Sorting & Null Placement Bug (`analytics_engine.py`)**:
   - *Prior Defect*: Sorting with `reverse=True` inverted `(r.get(col) is None, ...)` and placed NULLs first on descending queries.
   - *Fix*: Separates NULL rows from typed non-NULL rows before directional sorting, placing NULLs deterministically (`nulls_last` or `nulls_first`) and sorting numeric values numerically (`2 < 10 < 100`).
5. **Streaming Batches, Resource Admission, Deadlines, Cancellation & Startup Recovery**:
   - Added `StructuredRepository.iter_row_batches()`, `ResourceGuard.inference_admission()` in `AnalyticsEngine`, monotonic query deadlines (`structured_query_timeout_seconds=10.0`), `cancel_event` checkpoints (`AnalyticalQueryCancelledError` `409` / `AnalyticalQueryTimeoutError` `504`), pre/post source generation revalidation in `StructuredService`, and `mark_query_runs_interrupted()` in `recovery.py`.
6. **Reproducible Aggregate Lineage & Hardened `NumericalValidator`**:
   - Added `0010_structured_reliability_hardening` columns on `analytical_query_runs` (`dataset_id`, `source_id`, `content_generation`, `plan_version`, `plan_hash`, `result_hash`, `precision_policy`, `completeness_status`, `lineage_json`, `updated_at`).
   - Labeled attached cell references explicitly as `"evidence_role": "sample_supporting_cell"`.
   - Fixed `_NUMBER_RE` sign extraction bug (`-1500.5` previously parsed as `1500.5`), enforced exact matching for integer/sum operations and operation-scoped tolerances for division metrics (`avg`/`mean`/`stddev`), and added automatic local fallback in `RAGEngine` when external responses fail numerical grounding.

## 2. Verified Phase 7.1 Evaluations & Benchmarks

### A. Expanded Numerical Evaluation (`scripts/evaluate_numerical_reasoning.py`)
- **Historical Phase 7 Baseline**: `16/16` (`accuracy = 1.0`, `mean_execution_ms = 0.318 ms`).
- **Expanded Phase 7.1 Corpus** (`12` datasets, `50` queries incl. held-out & rejections):
  - Overall passed: **`50/50`** (`1.0`), `mean_execution_ms = 0.255 ms`
  - Exact-match subset: **`46/46`** (`1.0`)
  - Tolerance-based (`avg`/`median`/`stddev`) subset: **`4/4`** (`1.0`)
  - Held-out subset: **`15/15`** (`1.0`)
  - Unsupported queries rejected (`422`): **`4/4`**

### B. Workload Scaling Benchmark (`scripts/benchmark_structured.py`)
- `100` rows: `filter = 1.69 ms`, `exact_agg = 1.46 ms`, `group_agg = 2.03 ms`, `sort_topn = 1.47 ms`, `cancel = 0.125 ms`
- `1,000` rows: `filter = 4.76 ms`, `exact_agg = 4.98 ms`, `group_agg = 7.39 ms`, `sort_topn = 5.68 ms`, `cancel = 0.069 ms`
- `2,500` rows: `filter = 13.74 ms`, `exact_agg = 16.84 ms`, `group_agg = 24.73 ms`, `sort_topn = 13.03 ms`, `cancel = 0.070 ms`
- `10,000` rows: `filter = 46.06 ms`, `exact_agg = 50.23 ms`, `group_agg = 75.96 ms`, `sort_topn = 52.15 ms`, `cancel = 0.075 ms` (`199,084.2 rows/s`)
- Full 2,500-row API flow: `ingest = 5026.25 ms`, `profile = 99.01 ms`, `index = 27157.79 ms`, `analytics_group_query = 509.78 ms`, `local_rag = 604.58 ms`, `rss_start_mb = 133.21 MB` -> `rss_after_bench_mb = 511.48 MB`.

## 3. Remaining Limitations

- Statistical operations requiring full value sorting/variance (`median`, `stddev`, flat `top_n` sorts) remain materialized within `structured_max_materialized_rows` (`10,000` rows).
- Cross-table joins remain intentionally out of scope.
- `NumericalValidator` checks numeric value alignment against deterministic computations; full NLI semantic verification remains deferred to Phase 13.
