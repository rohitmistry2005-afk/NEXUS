"""Document processors for CSV, TSV, and Excel (.xlsx) sources feeding ContentUnits/Chunks."""

from __future__ import annotations

from pathlib import Path

from backend.app.ingestion.contracts import ExtractedContentUnit, ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.structured.csv_processor import CsvTableExtractor
from backend.app.structured.excel_processor import ExcelTableExtractor
from backend.app.structured.table_normalizer import TableNormalizer
from backend.app.structured.table_representation import build_table_text_units_for_bundle


class CsvDocumentProcessor(BaseDocumentProcessor):
    """Extracts schema summaries and bounded row-group units from CSV/TSV files."""

    document_type = "csv"
    supported_extensions = (".csv", ".tsv")
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        del source_id
        ctx.check_cancelled()
        raw_table = CsvTableExtractor(ctx.settings).extract(file_path, source_name=file_path.name)
        bundle = TableNormalizer.normalize(raw_table)
        rep_units = build_table_text_units_for_bundle(bundle=bundle, source_filename=file_path.name)
        units: list[ExtractedContentUnit] = []
        for idx, item in enumerate(rep_units):
            norm = normalize_text(item["text"], preserve_formatting=True)
            if not norm:
                continue
            units.append(
                ExtractedContentUnit(
                    unit_type=item["unit_type"],
                    sequence_index=idx,
                    raw_text=item["text"],
                    normalized_text=norm,
                    page_number=None,
                    metadata=item["metadata"],
                    extraction_status="COMPLETE",
                    processor_version=self.processor_version,
                )
            )
        return ExtractionResult(
            source_id="",
            document_type="tsv" if file_path.suffix.lower() == ".tsv" else "csv",
            document_metadata={"media_type": "text/csv", "table_count": 1},
            units=units,
            page_count=1,
            extraction_completeness="COMPLETE",
            warnings=[w["message"] for w in bundle.quality_warnings],
        )


class XlsxDocumentProcessor(BaseDocumentProcessor):
    """Extracts schema summaries and row-group units from safe multi-sheet Excel workbooks."""

    document_type = "xlsx"
    supported_extensions = (".xlsx",)
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        del source_id
        ctx.check_cancelled()
        raw_tables = ExcelTableExtractor(ctx.settings).extract(
            file_path, source_name=file_path.name
        )
        units: list[ExtractedContentUnit] = []
        warnings: list[str] = []
        seq = 0
        for raw_tbl in raw_tables:
            ctx.check_cancelled()
            bundle = TableNormalizer.normalize(raw_tbl)
            warnings.extend(w["message"] for w in bundle.quality_warnings)
            for item in build_table_text_units_for_bundle(
                bundle=bundle, source_filename=file_path.name
            ):
                norm = normalize_text(item["text"], preserve_formatting=True)
                if not norm:
                    continue
                units.append(
                    ExtractedContentUnit(
                        unit_type=item["unit_type"],
                        sequence_index=seq,
                        raw_text=item["text"],
                        normalized_text=norm,
                        page_number=None,
                        metadata=item["metadata"],
                        extraction_status="COMPLETE",
                        processor_version=self.processor_version,
                    )
                )
                seq += 1

        return ExtractionResult(
            source_id="",
            document_type="xlsx",
            document_metadata={
                "media_type": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                "table_count": len(raw_tables),
            },
            units=units,
            page_count=len(raw_tables),
            extraction_completeness="COMPLETE",
            warnings=list(dict.fromkeys(warnings)),
        )
