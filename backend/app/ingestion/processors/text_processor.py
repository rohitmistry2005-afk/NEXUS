"""Plain text (.txt) document processor."""

from __future__ import annotations

from pathlib import Path

from backend.app.core.exceptions import EmptyDocumentError, ExtractionLimitExceededError
from backend.app.ingestion.contracts import ExtractedContentUnit, ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.ingestion.validator import decode_text_bytes


class TextDocumentProcessor(BaseDocumentProcessor):
    """Extracts paragraph-segmented plain text preserving line numbers and symbols."""

    document_type = "txt"
    supported_extensions = (".txt",)
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        raw_bytes = file_path.read_bytes()
        decoded, encoding = decode_text_bytes(raw_bytes)
        normalized_lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        total_lines = len(normalized_lines)

        units: list[ExtractedContentUnit] = []
        seq = 0
        paragraph_idx = 0
        total_extracted_bytes = 0

        buf: list[str] = []
        start_line = 1

        def _flush_buffer(end_line: int) -> None:
            nonlocal seq, paragraph_idx, total_extracted_bytes
            if not buf:
                return
            raw_text = "\n".join(buf)
            norm_text = normalize_text(raw_text, preserve_formatting=False)
            if norm_text:
                total_extracted_bytes += len(norm_text.encode("utf-8"))
                if total_extracted_bytes > ctx.settings.max_extracted_text_bytes:
                    raise ExtractionLimitExceededError(
                        "Extracted text exceeds per-document byte limit."
                    )
                if seq >= ctx.settings.max_content_units_per_source:
                    raise ExtractionLimitExceededError(
                        "Extracted content unit count exceeds per-source limit."
                    )
                units.append(
                    ExtractedContentUnit(
                        unit_type="paragraph",
                        sequence_index=seq,
                        raw_text=raw_text,
                        normalized_text=norm_text,
                        line_start=start_line,
                        line_end=end_line,
                        paragraph_index=paragraph_idx,
                        metadata={
                            "processor": "txt",
                            "processor_version": self.processor_version,
                            "encoding": encoding,
                        },
                        extraction_status="COMPLETE",
                        processor_version=self.processor_version,
                    )
                )
                seq += 1
                paragraph_idx += 1
            buf.clear()

        for idx, line in enumerate(normalized_lines, start=1):
            if idx % 200 == 0:
                ctx.check_cancelled()
                ctx.report_work(idx, total_lines)

            if not line.strip():
                _flush_buffer(idx - 1)
                start_line = idx + 1
            else:
                if not buf:
                    start_line = idx
                buf.append(line)

        _flush_buffer(total_lines)
        ctx.report_work(total_lines, total_lines)

        if not units:
            raise EmptyDocumentError("Text document contains no non-whitespace content.")

        return ExtractionResult(
            source_id=source_id,
            document_type="txt",
            document_metadata={"encoding": encoding, "line_count": total_lines},
            units=units,
            page_count=None,
            ocr_required=False,
            ocr_pages=[],
            extraction_completeness="COMPLETE",
            warnings=[],
            stats={
                "line_count": total_lines,
                "unit_count": len(units),
                "extracted_text_bytes": total_extracted_bytes,
            },
        )
