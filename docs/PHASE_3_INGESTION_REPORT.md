# NEXUS Phase 3 — Document Ingestion & Processing Report

## Architecture Implemented

- **Streaming Multipart Upload (`backend/app/ingestion/upload_manager.py`, `BoundedUploadMiddleware`)**: Enforces request limits at ASGI level, streams in `256 KiB` blocks, computes SHA-256 & byte size server-side, reserves peak storage via `ResourceGuard`/`StorageManager`, validates files, deduplicates per KB, and atomically places originals under `storage/uploads/<kb_id>/<source_id>/original.<ext>`.
- **Layered Security Validation (`backend/app/ingestion/validator.py`)**: Verifies PDF signatures, encryption, and page limits (`PyMuPDF`); inspects DOCX ZIP containers in-memory for path traversal, macros/executables, ZIP-bomb ratios/sizes, and XML `DOCTYPE`/`ENTITY` (XXE); validates UTF-8/UTF-8-BOM/UTF-16 text and rejects binary payloads.
- **Processors (`backend/app/ingestion/processors/`)**: `PdfDocumentProcessor` (1-based pages, bounding boxes, scanned/OCR-required detection), `DocxDocumentProcessor` (true body order across paragraphs/tables, heading paths, no fabricated pages), `TextDocumentProcessor` (line ranges), and `MarkdownDocumentProcessor` (headings, code blocks, lists, tables, links without remote fetching).
- **Normalization & Token-Aware Chunking (`text_normalizer.py`, `tokenizer_manager.py`, `chunking.py`)**: Conservative Unicode NFC normalization + deterministic `200`-token / `30`-overlap chunking using `tokenizers==0.23.3` and pinned `sentence-transformers/all-MiniLM-L6-v2` `tokenizer.json` (`466,247` bytes, commit `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, zero model weights).
- **Database & API (`0002_document_ingestion_schema`, `document_ingestion.py`, `sources.py`, `content.py`, `chunks.py`)**: Persists `ContentUnit`, `Chunk`, `ChunkContentUnit`, and `Source` processing telemetry; supports stage-aware progress, cooperative cancellation, staged reprocessing, and safe file+DB deletion.

## Licensing Note (PyMuPDF)

`PyMuPDF==1.28.2` is dual-licensed (AGPLv3 open-source / commercial Artifex license). For local development and internal research use this imposes no runtime issue; any future public distribution or proprietary SaaS packaging of NEXUS would require either AGPLv3 compliance or obtaining a commercial PyMuPDF license (or swapping `PdfDocumentProcessor` behind `BaseDocumentProcessor`).
