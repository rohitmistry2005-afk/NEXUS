"""PDF document processor built on PyMuPDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from backend.app.core.exceptions import (
    DocumentPageLimitExceededError,
    EmptyDocumentError,
    EncryptedDocumentError,
    ExtractionLimitExceededError,
    InvalidDocumentFormatError,
)
from backend.app.ingestion.contracts import ExtractedContentUnit, ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.ingestion.text_normalizer import normalize_text

MIN_NATIVE_TEXT_CHARS_PER_PAGE = 20


class PdfDocumentProcessor(BaseDocumentProcessor):
    """Extracts page-indexed text blocks and detects scanned/OCR-required PDF pages."""

    document_type = "pdf"
    supported_extensions = (".pdf",)
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        doc = None
        units: list[ExtractedContentUnit] = []
        ocr_pages: list[int] = []
        warnings: list[str] = []
        total_extracted_bytes = 0
        seq = 0

        try:
            doc = pymupdf.open(str(file_path))
            if doc.is_encrypted or doc.needs_pass:
                raise EncryptedDocumentError("Encrypted PDF documents are not supported.")

            page_count = int(doc.page_count)
            if page_count <= 0:
                raise EmptyDocumentError("PDF contains zero pages.")
            if page_count > ctx.settings.max_pdf_pages:
                raise DocumentPageLimitExceededError(
                    f"PDF page count ({page_count}) exceeds limit ({ctx.settings.max_pdf_pages}).",
                    details={"page_count": page_count, "max_pages": ctx.settings.max_pdf_pages},
                )

            raw_meta = doc.metadata or {}
            doc_metadata: dict[str, Any] = {
                k: v for k, v in raw_meta.items() if isinstance(v, str) and v.strip()
            }

            for zero_idx in range(page_count):
                ctx.check_cancelled()
                page_num = zero_idx + 1
                page = doc.load_page(zero_idx)
                blocks = page.get_text("blocks") or []

                # Filter text blocks (type 0) and sort in reading order (y0, x0)
                text_blocks = [
                    b for b in blocks if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip()
                ]
                text_blocks.sort(key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)))

                page_text_chars = 0
                for b in text_blocks:
                    ctx.check_cancelled()
                    raw_text = str(b[4]).strip()
                    norm_text = normalize_text(raw_text, preserve_formatting=False)
                    if not norm_text:
                        continue

                    encoded_len = len(norm_text.encode("utf-8"))
                    total_extracted_bytes += encoded_len
                    if total_extracted_bytes > ctx.settings.max_extracted_text_bytes:
                        raise ExtractionLimitExceededError(
                            "Extracted text exceeds configured per-document byte limit.",
                            details={"max_bytes": ctx.settings.max_extracted_text_bytes},
                        )

                    if seq >= ctx.settings.max_content_units_per_source:
                        raise ExtractionLimitExceededError(
                            "Extracted content unit count exceeds per-source limit.",
                            details={"max_units": ctx.settings.max_content_units_per_source},
                        )

                    bbox = [
                        round(float(b[0]), 2),
                        round(float(b[1]), 2),
                        round(float(b[2]), 2),
                        round(float(b[3]), 2),
                    ]
                    units.append(
                        ExtractedContentUnit(
                            unit_type="paragraph",
                            sequence_index=seq,
                            raw_text=raw_text,
                            normalized_text=norm_text,
                            page_number=page_num,
                            heading_path=[],
                            bounding_box=bbox,
                            metadata={
                                "processor": "pdf",
                                "processor_version": self.processor_version,
                                "requires_ocr": False,
                            },
                            extraction_status="COMPLETE",
                            processor_version=self.processor_version,
                        )
                    )
                    seq += 1
                    page_text_chars += len(norm_text)

                if page_text_chars < MIN_NATIVE_TEXT_CHARS_PER_PAGE:
                    ocr_pages.append(page_num)

                ctx.report_work(page_num, page_count)

        except (
            EncryptedDocumentError,
            EmptyDocumentError,
            DocumentPageLimitExceededError,
            ExtractionLimitExceededError,
        ):
            raise
        except Exception as exc:
            # Propagate cancellation errors unaltered
            if exc.__class__.__name__ == "JobCancellationError":
                raise
            raise InvalidDocumentFormatError(
                "Failed to parse PDF document.",
                details={"reason": exc.__class__.__name__},
            ) from exc
        finally:
            if doc is not None:
                doc.close()

        ocr_required = len(ocr_pages) > 0
        if len(ocr_pages) == page_count or len(units) == 0:
            completeness = "OCR_REQUIRED"
            warnings.append(
                f"PDF appears scanned or contains insufficient native text across {len(ocr_pages)} "
                "page(s); OCR (Phase 6) is required for full text indexing."
            )
        elif ocr_pages:
            completeness = "PARTIAL"
            warnings.append(
                f"Mixed PDF: {len(ocr_pages)} page(s) require OCR ({ocr_pages[:10]})."
            )
        else:
            completeness = "COMPLETE"

        return ExtractionResult(
            source_id=source_id,
            document_type="pdf",
            document_metadata=doc_metadata,
            units=units,
            page_count=page_count,
            ocr_required=ocr_required,
            ocr_pages=ocr_pages,
            extraction_completeness=completeness,
            warnings=warnings,
            stats={
                "page_count": page_count,
                "unit_count": len(units),
                "ocr_page_count": len(ocr_pages),
                "extracted_text_bytes": total_extracted_bytes,
            },
        )
