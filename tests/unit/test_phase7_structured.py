"""Unit tests for Phase 7 CSV/TSV/XLSX/PDF/DOCX tables, schema inference, analytics & privacy."""

from __future__ import annotations

import zipfile
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AnalyticalQueryValidationError,
    ExternalStructuredNotAuthorizedError,
    UnsafeDocumentArchiveError,
    UnsupportedDocumentTypeError,
)
from backend.app.core.privacy import PrivacyGate
from backend.app.ingestion.validator import DocumentValidator
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.contracts import StructuredType
from backend.app.structured.csv_processor import CsvTableExtractor
from backend.app.structured.document_table_extractor import DocumentTableExtractor
from backend.app.structured.excel_processor import ExcelTableExtractor
from backend.app.structured.numerical_validator import NumericalValidator
from backend.app.structured.query_contracts import QueryAggregation, StructuredQueryPlan
from backend.app.structured.query_planner import QueryPlanner
from backend.app.structured.query_validator import QueryValidator
from backend.app.structured.table_normalizer import TableNormalizer
from docx import Document
from openpyxl import Workbook


def test_csv_tsv_parsing_leading_zeros_currency_and_formula_safety(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    csv_path = tmp_path / "sales_bom.csv"
    csv_content = (
        "\ufeffQ3 Regional Ledger\n"
        "account_id,region,revenue,revenue,note\n"
        '00412,North,"$1,250.50","$1,250.50",=CMD|calc\n'
        '00899,South,"($200.25)","($200.25)",ok\n'
        '00900,North,"$300.00","$300.00",\n'
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    raw_tbl = CsvTableExtractor(isolated_settings).extract(csv_path)
    assert raw_tbl.title_caption == "Q3 Regional Ledger"
    assert any(w["code"] == "LITERAL_FORMULA_PREFIX_DETECTED" for w in raw_tbl.quality_warnings)

    bundle = TableNormalizer.normalize(raw_tbl)
    col_map = {c.canonical_name: c for c in bundle.columns}
    # Duplicate "revenue" headers disambiguated cleanly
    assert "revenue" in col_map and "revenue_2" in col_map
    # Leading-zero IDs preserved strictly as string identifiers
    assert col_map["account_id"].inferred_type == StructuredType.IDENTIFIER.value
    assert bundle.normalized_rows[0]["typed_cells"]["account_id"] == "00412"
    # Currency preserved with exact Decimal precision
    assert col_map["revenue"].inferred_type == StructuredType.DECIMAL_CURRENCY.value
    assert Decimal(col_map["revenue"].sum_value or "0") == Decimal("1350.25")


def test_xlsx_multisheet_cached_formulas_and_security_rejections(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Revenue"
    ws1.append(["region", "q1", "q2", "uncached_total"])
    ws1.append(["North", 100, 150, "=B2+C2"])
    ws1.append(["South", 200, 250, "=B3+C3"])
    ws2 = wb.create_sheet("Headcount")
    ws2.append(["dept", "staff"])
    ws2.append(["Eng", 12])
    xlsx_path = tmp_path / "report.xlsx"
    wb.save(xlsx_path)

    raw_tables = ExcelTableExtractor(isolated_settings).extract(xlsx_path)
    assert len(raw_tables) == 2
    assert raw_tables[0].sheet_name == "Revenue"
    assert any(w["code"] == "UNCACHED_FORMULA_CELLS" for w in raw_tables[0].quality_warnings)

    # Reject macro-enabled xlsm extension & vbaProject.bin archives
    xlsm_path = tmp_path / "bad.xlsm"
    xlsm_path.write_bytes(xlsx_path.read_bytes())
    with pytest.raises(UnsupportedDocumentTypeError):
        DocumentValidator(isolated_settings).check_extension("bad.xlsm")

    vba_zip = tmp_path / "macro_disguised.xlsx"
    with zipfile.ZipFile(xlsx_path, "r") as zin, zipfile.ZipFile(vba_zip, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("xl/vbaProject.bin", b"FAKE_VBA_MACRO")
    with pytest.raises(UnsafeDocumentArchiveError, match="Macro-enabled"):
        DocumentValidator(isolated_settings).validate_file(
            vba_zip, original_filename="macro_disguised.xlsx"
        )

    # Reject external links
    ext_zip = tmp_path / "ext_links.xlsx"
    with zipfile.ZipFile(xlsx_path, "r") as zin, zipfile.ZipFile(ext_zip, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("xl/externalLinks/externalLink1.xml", b"<externalLink/>")
    with pytest.raises(UnsafeDocumentArchiveError, match="external workbook links"):
        ExcelTableExtractor(isolated_settings).extract(ext_zip)


def test_docx_merged_cell_dedup_and_pdf_native_table_extraction(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    doc = Document()
    tbl = doc.add_table(rows=3, cols=3)
    tbl.cell(0, 0).text = "Dept"
    tbl.cell(0, 1).text = "Q1"
    tbl.cell(0, 2).text = "Q2"
    tbl.cell(1, 0).text = "Core"
    tbl.cell(1, 1).text = "100"
    tbl.cell(1, 2).text = "200"
    # Horizontally merge columns 1 & 2 on row 2
    tbl.cell(2, 0).text = "Ops"
    merged = tbl.cell(2, 1).merge(tbl.cell(2, 2))
    merged.text = "50"
    docx_path = tmp_path / "merged.docx"
    doc.save(docx_path)

    docx_tbls = DocumentTableExtractor(isolated_settings).extract_docx_tables(docx_path)
    assert len(docx_tbls) == 1
    assert any(w["code"] == "DOCX_MERGED_CELLS_DEDUPED" for w in docx_tbls[0].quality_warnings)
    # Column 2 of row 2 must NOT duplicate "50" into two columns!
    assert docx_tbls[0].rows[1] == ["Ops", "50", None]

    # Native PDF table drawn with grid lines for PyMuPDF find_tables()
    pdoc = pymupdf.open()
    page = pdoc.new_page()
    shape = page.new_shape()
    xs = [60, 180, 300]
    ys = [80, 110, 140, 170]
    for y in ys:
        shape.draw_line(pymupdf.Point(xs[0], y), pymupdf.Point(xs[-1], y))
    for x in xs:
        shape.draw_line(pymupdf.Point(x, ys[0]), pymupdf.Point(x, ys[-1]))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    page.insert_text((70, 100), "Product")
    page.insert_text((190, 100), "Units")
    page.insert_text((70, 130), "Alpha")
    page.insert_text((190, 130), "42")
    page.insert_text((70, 160), "Beta")
    page.insert_text((190, 160), "58")
    pdf_path = tmp_path / "native_table.pdf"
    pdf_path.write_bytes(pdoc.tobytes())

    pdf_tbls = DocumentTableExtractor(isolated_settings).extract_pdf_tables(pdf_path)
    assert len(pdf_tbls) == 1
    assert pdf_tbls[0].source_page_number == 1
    assert len(pdf_tbls[0].rows) == 2


def test_query_validator_planner_analytics_decimal_and_numerical_validator(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text(
        "order_id,region,amount,units\n"
        "ORD-1,North,$100.25,2\n"
        "ORD-2,South,$250.75,5\n"
        "ORD-3,North,$50.00,1\n"
        "ORD-4,South,$150.00,3\n",
        encoding="utf-8",
    )
    bundle = TableNormalizer.normalize(CsvTableExtractor(isolated_settings).extract(csv_path))
    schema_dicts = [
        {
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
            "sample_values": c.sample_values,
        }
        for c in bundle.columns
    ]

    # Reject unknown column & rejecting sum on categorical/identifier column
    with pytest.raises(AnalyticalQueryValidationError):
        QueryValidator.validate(
            StructuredQueryPlan(
                table_id="t1",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="nonexistent")],
            ),
            schema_columns=schema_dicts,
        )
    with pytest.raises(AnalyticalQueryValidationError):
        QueryValidator.validate(
            StructuredQueryPlan(
                table_id="t1",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="region")],
            ),
            schema_columns=schema_dicts,
        )

    planner = QueryPlanner()
    engine = AnalyticsEngine(isolated_settings)

    # 1. Total amount per region
    plan_grp = planner.plan_deterministic(
        question="What is the total amount by region?",
        table_id="t1",
        schema_columns=schema_dicts,
        sample_rows=bundle.normalized_rows,
    )
    res_grp = engine.execute(
        plan=plan_grp,
        table_meta={"table_name": "orders"},
        schema_columns=schema_dicts,
        rows=bundle.normalized_rows,
    )
    totals = {r["region"]: r["sum_amount"] for r in res_grp.result_rows}
    assert totals["South"] == pytest.approx(400.75)
    assert totals["North"] == pytest.approx(150.25)
    assert res_grp.cell_citations

    # 2. Compare North vs South
    plan_cmp = planner.plan_deterministic(
        question="Compare amount between North and South by region",
        table_id="t1",
        schema_columns=schema_dicts,
        sample_rows=bundle.normalized_rows,
    )
    res_cmp = engine.execute(
        plan=plan_cmp,
        table_meta={"table_name": "orders"},
        schema_columns=schema_dicts,
        rows=bundle.normalized_rows,
    )
    assert res_cmp.result_summary["comparison"]["absolute_difference"] == pytest.approx(250.5)

    # 3. NumericalValidator verifies exact metrics and catches fabricated figures
    ok_check = NumericalValidator.verify_answer_numbers(
        answer="Total South amount is 400.75 and North is 150.25 [T1].",
        result_summary=res_grp.result_summary,
        result_rows=res_grp.result_rows,
    )
    assert ok_check.valid is True
    bad_check = NumericalValidator.verify_answer_numbers(
        answer="Total South amount is 999.99 [T1].",
        result_summary=res_grp.result_summary,
        result_rows=res_grp.result_rows,
    )
    assert bad_check.valid is False
    assert "999.99" in bad_check.ungrounded_numbers


def test_structured_privacy_gate_separate_opt_in_and_cap(isolated_settings: Settings) -> None:
    gate = PrivacyGate(isolated_settings)
    with pytest.raises(ExternalStructuredNotAuthorizedError):
        gate.evaluate_external_structured_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_structured=True,
            structured_payload_bytes=512,
        )
    ok_cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "allow_external_structured_generation": True,
            "structured_external_max_payload_bytes": 2048,
        }
    )
    assert (
        PrivacyGate(ok_cfg).evaluate_external_structured_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_structured=True,
            structured_payload_bytes=1024,
        )
        is True
    )
    with pytest.raises(ExternalStructuredNotAuthorizedError):
        PrivacyGate(ok_cfg).evaluate_external_structured_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_structured=True,
            structured_payload_bytes=4096,
        )
