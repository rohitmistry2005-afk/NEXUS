# NEXUS OCR Architecture (Phase 6)

## Overview

NEXUS integrates local **Tesseract OCR** (`tesseract v5.4.0.20240606`, `eng`) as a bounded, privacy-preserving optical character recognition pipeline for standalone images (`.png`, `.jpg`, `.jpeg`, `.webp`) and scanned/mixed PDF pages without transmitting raw files externally.

```mermaid
flowchart TD
    Upload["Source Upload (Image or PDF)"] --> Validate["ImageValidator / DocumentValidator (Magic Bytes, Pixel Cap <= 20M, Single Frame)"]
    Validate -- "Image" --> Preprocess["ImagePreprocessor (EXIF Transpose + Strip, <=768px Derivative, <=256px Thumbnail)"]
    Validate -- "PDF" --> PdfExt["PdfDocumentProcessor (Native Text) + PdfVisualExtractor (Embedded Images & Single-Page Render @ 175 DPI)"]
    Preprocess --> OcrEngine["TesseractOcrEngine (Bounded Single-Item, Explicit EXE Path, eng)"]
    PdfExt -- "ocr_pages (<=20/job)" --> OcrEngine
    OcrEngine --> MapCoords["Coordinate Transform (IMAGE_PIXELS or PDF_POINTS) & Word Boxes (<=400)"]
    MapCoords --> Units["ContentUnit (unit_type=ocr_text / ocr_page) + TokenAwareChunker -> nexus_text_v1"]
    OcrEngine --> OcrTable[("SQLite ocr_results")]
```

## Key Safeguards & Design Guarantees

1. **External Read-Only Executable**: Uses `C:\Program Files\Tesseract-OCR\tesseract.exe` configured cleanly via `NEXUS_TESSERACT_EXECUTABLE_PATH` without modifying Windows system `PATH`, moving binaries, or downloading executables into the repository.
2. **Bounded Resource & Page Policy**:
   - Single-page PDF rasterization (`175` DPI default) keeps only one page bitmap in memory at a time.
   - Bounded `ocr_max_pages_per_job = 20` per job; exceeding this preserves progress and transitions the source cleanly to `PARTIALLY_READY` (`ocr_required=true`, remaining `ocr_pages` tracked).
   - Native PDF text on mixed pages is preserved untouched alongside OCR units, sorted cleanly by reading order (`page_number`, `sequence_index`) prior to chunking.
3. **Graceful Degradation & Confidence Transparency**:
   - Missing executable fails health/OCR diagnostics (`GET /api/v1/system/ocr`) and explicit OCR jobs (`POST /api/v1/sources/{id}/ocr`, HTTP `503 OCR_UNAVAILABLE`) cleanly without fabricating text.
   - Blank images or pure photographs without readable text store zero empty chunks and transition cleanly to `READY` (`VisualAsset` preserved for visual search).
   - Tesseract engine confidence (`0–100`) is persisted as an explicit engine heuristic (`mean_confidence`) with warnings when `< 65.0`.

## Measured Evaluation (`scripts/evaluate_ocr.py`, `scripts/verify_ocr.py`)

- **Tesseract Version**: `tesseract v5.4.0.20240606` (`eng` + `osd`)
- **`evaluate_ocr.py` (6/6 exact match across `clean_doc`, `clean_num`, `low_contrast`, `mild_noise`, `slight_tilt`, `scanned_pdf_page`)**:
  - `mean_cer`: `0.0` (`max_cer`: `0.0`)
  - `mean_wer`: `0.0` (`max_wer`: `0.0`)
  - `mean_latency_ms`: `629.98 ms`
- **`verify_ocr.py`**: Standalone PNG + scanned PDF OCR verified (`PDF_POINTS` word boxes, `mean_confidence=62.67` on small test banner PNG, exact PDF match `"NEXUS OCR VERIFICATION 2026"`).
