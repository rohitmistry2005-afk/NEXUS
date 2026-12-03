# NEXUS Structured Data & Table Intelligence Architecture (Phase 7)

## 1. Purpose & Design Principles

Phase 7 extends NEXUS beyond unstructured text and visual evidence to ingest, validate, normalize, profile, semantically index, and deterministically analyze structured datasets and embedded document tables while preserving strict local-first privacy, CPU-only execution, and `< 3.0 GB` footprint limits.

Core guarantees:
- **Zero Arbitrary Code / Zero Raw SQL**: Structured datasets are normalized into typed SQLite tables (`structured_datasets`, `structured_tables`, `structured_columns`, `structured_rows`) and queried exclusively through Pydantic-validated `StructuredQueryPlan` ASTs.
- **Verbatim Value & Precision Fidelity**: Leading-zero identifiers (e.g., `"00421"`, SKUs, ZIP codes) remain `identifier` strings rather than integers; monetary strings use exact `Decimal` arithmetic (`decimal_currency`) rather than binary floating point.
- **Defense-in-Depth File Validation**: `.xlsm`, `.xlsb`, macro binaries (`vbaProject.bin`), external workbook links (`externalLinks/`), zip-bomb compression ratios, XML DTD/XXE declarations (`defusedxml`), path traversal entries, and symlink entries are strictly rejected before workbook loading.
- **Separate Analytical Evidence Tier**: Tabular semantic discovery reuses the existing local MiniLM (`nexus_text_v1`, `384-d`) vector store with `record_type="structured_table"`, hydrated directly from SQLite and strictly scoped by `knowledge_base_id`.

## 2. Supported Formats & Extraction Pipeline

```mermaid
flowchart LR
    Upload["Source Upload (CSV, TSV, XLSX, PDF, DOCX)"] --> Validator["UploadValidator + Format Guards"]
    Validator --> Extract["Extractors: CsvProcessor / ExcelProcessor / DocumentTableExtractor"]
    Extract --> Norm["TableNormalizer + SchemaInference (10 StructuredTypes)"]
    Norm --> Profile["DataProfiler (Summary, Bounds, Quality Warnings)"]
    Profile --> DB[("SQLite: structured_datasets, structured_tables, structured_columns, structured_rows")]
    Profile --> Repr["TableRepresentation (Compact Text Summary -> TokenAwareChunker)"]
    Repr --> TextIdx["nexus_text_v1 (MiniLM 384-d, record_type=structured_table)"]
```

1. **CSV / TSV (`CsvStructuredProcessor`)**:
   - Bounded dialect/delimiter detection, UTF-8 / UTF-8-SIG / CP1252 / Latin-1 decoding fallback, blank-row filtering, jagged-row warning emission, and `raw_cells_json` + `typed_cells_json` preservation.
2. **Excel Workbooks (`ExcelStructuredProcessor`, `openpyxl==3.1.5` + `defusedxml==0.7.1`)**:
   - Pre-load `validate_xlsx_archive()` checks ZIP entry count (`<= 2000`), uncompressed size (`<= 100 MiB`), compression ratio (`<= 100.0x`), traversal/symlinks, `vbaProject.bin`, `externalLinks/`, and `defusedxml` DTD checks.
   - Multi-sheet extraction up to `structured_max_sheets_per_workbook=15`, handling merged-cell value propagation, hidden sheet warnings, header row inference, and empty/formula-only cell diagnostics.
3. **Document-Embedded Tables (`DocumentTableExtractor`)**:
   - **PDF**: Native PyMuPDF (`page.find_tables()`) bounding-box table extraction capturing `source_page_number` and `extraction_method`.
   - **DOCX**: `python-docx` `<w:tbl>` extraction deduplicating consecutive horizontally/vertically merged `<w:tc>` spans so totals and metrics are never double-counted.

## 3. Schema Inference & Data Profiling

Each column is inferred into one of `StructuredType`:
- `integer`, `float`, `decimal_currency` (`NUMERIC_STRUCTURED_TYPES`), `boolean`, `date`, `datetime`, `identifier`, `categorical`, `text`, `null`.

Each `StructuredColumn` persists:
- `raw_header`, `canonical_name`, `inferred_type`, `nullable`, `distinct_count`, `null_count`, `min_value`, `max_value`, `mean_value`, `sum_value` (exact `Decimal` string where applicable), `sample_values_json`, `type_confidence`, and `quality_notes_json`.

- Each `StructuredTable` persists `profile_summary_json` and `quality_warnings_json` (e.g., sparse columns, jagged CSV rows, non-finite `NaN`/`Infinity` tokens, mixed numeric/string formatting, duplicate rows/headers).

## 4. Analytical Streaming, Provenance & Hardening (Phase 7.1)

- `StructuredRepository.iter_row_batches()` yields bounded row batches (`structured_query_batch_size=500`) to avoid heap spikes across multi-thousand-row tables.
- Schema inference separates missing (`None`/empty) from non-finite (`NaN`/`Infinity`/`-Infinity`) tokens so invalid inputs are excluded and flagged (`PARTIAL_INVALID` / `UNAVAILABLE`) rather than becoming `0`.
- `AnalyticalQueryRun` persists `source_id`, `dataset_id`, `content_generation`, `plan_version`, `plan_hash`, `result_hash`, `precision_policy`, `completeness_status`, and `lineage_json` (`0010_structured_reliability_hardening`), recovered to `INTERRUPTED` on startup crash.

## 4. Semantic Table Indexing & Vector Lifecycle

- `TableRepresentation` builds compact, bounded textual table descriptors (table name, sheet/page, column names & types, profile highlights, sample rows) without exploding vector chunk counts on 2,500+ row tables.
- `TableSearchService` encodes table summaries with CPU MiniLM (`all-MiniLM-L6-v2`) into `nexus_text_v1` with payload `record_type="structured_table"`, `knowledge_base_id`, `source_id`, `table_id`, and `content_generation`.
- Source deletion and vector reconciliation clean up both `structured_table` Qdrant points and SQLite structured records; citations linked to deleted sources transition cleanly to `SOURCE_DELETED`.

## 5. Structured Ingestion & Inspection Endpoints

- `GET /api/v1/sources/{source_id}/tables`: Paginated tables extracted from a source (across CSV, TSV, XLSX, PDF, DOCX).
- `POST /api/v1/sources/{source_id}/structured-index`: Explicit index/reindex of extracted tables into `nexus_text_v1`.
- `GET /api/v1/tables/{table_id}`: Table metadata, schema, and profile summary.
- `GET /api/v1/tables/{table_id}/rows`: Paginated `raw_cells_json` + `typed_cells_json` inspection (`limit <= 500`).
- `GET /api/v1/tables/{table_id}/profile`: Full column-level distributions and quality diagnostics.
- `POST /api/v1/search/tables`: Semantic table discovery scoped strictly to `knowledge_base_id`.
- `GET /api/v1/system/structured`: Structured engine readiness, limits, and index statistics.
