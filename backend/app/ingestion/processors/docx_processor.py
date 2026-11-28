"""DOCX document processor built on python-docx."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.app.core.exceptions import (
    EmptyDocumentError,
    ExtractionLimitExceededError,
    InvalidDocumentFormatError,
)
from backend.app.ingestion.contracts import ExtractedContentUnit, ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.ingestion.text_normalizer import normalize_text


def _heading_level(style_name: str) -> int | None:
    lower = style_name.strip().lower()
    if lower == "title":
        return 1
    if lower.startswith("heading"):
        suffix = lower.replace("heading", "", 1).strip()
        if suffix.isdigit():
            lvl = int(suffix)
            if 1 <= lvl <= 6:
                return lvl
    return None


class DocxDocumentProcessor(BaseDocumentProcessor):
    """Extracts paragraphs, heading hierarchies, lists, and table text in document order."""

    document_type = "docx"
    supported_extensions = (".docx",)
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        try:
            doc = Document(str(file_path))
        except Exception as exc:
            raise InvalidDocumentFormatError(
                "Failed to open DOCX document.",
                details={"reason": exc.__class__.__name__},
            ) from exc

        props = doc.core_properties
        doc_metadata: dict[str, Any] = {}
        for attr in ("title", "author", "subject", "category"):
            val = getattr(props, attr, None)
            if isinstance(val, str) and val.strip():
                doc_metadata[attr] = val.strip()

        body = doc.element.body
        body_children = list(body)
        total_items = max(1, len(body_children))

        heading_stack: list[tuple[int, str]] = []
        units: list[ExtractedContentUnit] = []
        seq = 0
        paragraph_idx = 0
        table_idx = 0
        total_extracted_bytes = 0

        for idx, child in enumerate(body_children, start=1):
            ctx.check_cancelled()

            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                raw_text = para.text
                norm_text = normalize_text(raw_text, preserve_formatting=False)
                style_name = para.style.name if para.style and para.style.name else "Normal"

                if norm_text:
                    lvl = _heading_level(style_name)
                    if lvl is not None:
                        heading_stack = [h for h in heading_stack if h[0] < lvl]
                        heading_stack.append((lvl, norm_text))
                        unit_type = "heading"
                    elif "list" in style_name.lower():
                        unit_type = "list_item"
                    else:
                        unit_type = "paragraph"

                    total_extracted_bytes = self._check_limits(
                        seq=seq,
                        total_bytes=total_extracted_bytes + len(norm_text.encode("utf-8")),
                        ctx=ctx,
                    )
                    units.append(
                        ExtractedContentUnit(
                            unit_type=unit_type,
                            sequence_index=seq,
                            raw_text=raw_text,
                            normalized_text=norm_text,
                            page_number=None,
                            paragraph_index=paragraph_idx,
                            heading_path=[h[1] for h in heading_stack],
                            metadata={
                                "processor": "docx",
                                "processor_version": self.processor_version,
                                "style": style_name,
                            },
                            extraction_status="COMPLETE",
                            processor_version=self.processor_version,
                        )
                    )
                    seq += 1
                paragraph_idx += 1

            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows_text: list[str] = []
                for row in table.rows:
                    cells = [normalize_text(cell.text) for cell in row.cells]
                    if any(cells):
                        rows_text.append(" | ".join(cells))
                raw_table = "\n".join(rows_text)
                norm_table = normalize_text(raw_table, preserve_formatting=True)
                if norm_table:
                    total_extracted_bytes = self._check_limits(
                        seq=seq,
                        total_bytes=total_extracted_bytes + len(norm_table.encode("utf-8")),
                        ctx=ctx,
                    )
                    units.append(
                        ExtractedContentUnit(
                            unit_type="table",
                            sequence_index=seq,
                            raw_text=raw_table,
                            normalized_text=norm_table,
                            page_number=None,
                            paragraph_index=None,
                            heading_path=[h[1] for h in heading_stack],
                            metadata={
                                "processor": "docx",
                                "processor_version": self.processor_version,
                                "table_index": table_idx,
                                "row_count": len(table.rows),
                                "col_count": len(table.columns),
                            },
                            extraction_status="COMPLETE",
                            processor_version=self.processor_version,
                        )
                    )
                    seq += 1
                table_idx += 1

            ctx.report_work(idx, total_items)

        if not units:
            raise EmptyDocumentError("DOCX document contains no extractable text content.")

        return ExtractionResult(
            source_id=source_id,
            document_type="docx",
            document_metadata=doc_metadata,
            units=units,
            page_count=None,
            ocr_required=False,
            ocr_pages=[],
            extraction_completeness="COMPLETE",
            warnings=[],
            stats={
                "paragraph_count": paragraph_idx,
                "table_count": table_idx,
                "unit_count": len(units),
                "extracted_text_bytes": total_extracted_bytes,
            },
        )

    def _check_limits(self, *, seq: int, total_bytes: int, ctx: ProcessorContext) -> int:
        if total_bytes > ctx.settings.max_extracted_text_bytes:
            raise ExtractionLimitExceededError(
                "Extracted DOCX text exceeds per-document byte limit.",
                details={"max_bytes": ctx.settings.max_extracted_text_bytes},
            )
        if seq >= ctx.settings.max_content_units_per_source:
            raise ExtractionLimitExceededError(
                "Extracted DOCX unit count exceeds per-source limit.",
                details={"max_units": ctx.settings.max_content_units_per_source},
            )
        return total_bytes
