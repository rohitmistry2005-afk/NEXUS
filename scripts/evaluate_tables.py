"""Evaluate Phase 7 schema inference, header detection, ID/Decimal fidelity, & doc tables."""

from __future__ import annotations

import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import Workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.structured.contracts import StructuredType  # noqa: E402
from backend.app.structured.csv_processor import CsvTableExtractor  # noqa: E402
from backend.app.structured.document_table_extractor import DocumentTableExtractor  # noqa: E402
from backend.app.structured.excel_processor import ExcelTableExtractor  # noqa: E402
from backend.app.structured.table_normalizer import TableNormalizer  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_eval_tables_") as tmp:
        root = Path(tmp)
        cfg = Settings(_env_file=None, project_root=root, storage_dir=root / "storage")

        # 1. Complex CSV with preamble, BOM, leading-zero zip/account, currency, dates, booleans
        c1 = root / "complex.csv"
        c1.write_text(
            "\ufeffTelemetry Export\n"
            "acct_code,region,active,event_date,units,spend_usd\n"
            '00451,EMEA,true,2026-01-15,12,"$1,450.25"\n'
            '00892,APAC,false,2026-02-20,8,"$320.75"\n'
            '00901,EMEA,true,2026-03-05,5,"($100.00)"\n',
            encoding="utf-8",
        )
        b1 = TableNormalizer.normalize(CsvTableExtractor(cfg).extract(c1))
        expected_types = {
            "acct_code": StructuredType.IDENTIFIER.value,
            "region": StructuredType.CATEGORICAL.value,
            "active": StructuredType.BOOLEAN.value,
            "event_date": StructuredType.DATE.value,
            "units": StructuredType.INTEGER.value,
            "spend_usd": StructuredType.DECIMAL_CURRENCY.value,
        }
        col_correct = sum(
            1 for c in b1.columns if expected_types.get(c.canonical_name) == c.inferred_type
        )
        id_preserved = b1.normalized_rows[0]["typed_cells"]["acct_code"] == "00451"
        spend_col = next(c for c in b1.columns if c.canonical_name == "spend_usd")
        decimal_exact = Decimal(spend_col.sum_value or "0") == Decimal("1671.00")

        # 2. Multi-sheet XLSX
        wb = Workbook()
        s1 = wb.active
        s1.title = "Capex"
        s1.append(["asset_tag", "cost"])
        s1.append(["SRV-01", 4200.5])
        s2 = wb.create_sheet("Opex")
        s2.append(["vendor", "monthly"])
        s2.append(["CloudA", 950.0])
        x1 = root / "multi.xlsx"
        wb.save(x1)
        xlsx_tbls = [TableNormalizer.normalize(t) for t in ExcelTableExtractor(cfg).extract(x1)]

        # 3. DOCX merged cell table (no double counting)
        doc = Document()
        dt = doc.add_table(rows=2, cols=3)
        dt.cell(0, 0).text = "Team"
        dt.cell(0, 1).text = "Lead"
        dt.cell(0, 2).text = "Backup"
        dt.cell(1, 0).text = "Infra"
        dt.cell(1, 1).merge(dt.cell(1, 2)).text = "SharedPool"
        dx1 = root / "merged.docx"
        doc.save(dx1)
        dx_tbls = DocumentTableExtractor(cfg).extract_docx_tables(dx1)
        no_double_count = dx_tbls[0].rows[0][2] is None

        # 4. Native PDF table
        pdoc = pymupdf.open()
        p = pdoc.new_page()
        sh = p.new_shape()
        for y in (80, 110, 140):
            sh.draw_line(pymupdf.Point(50, y), pymupdf.Point(250, y))
        for x in (50, 150, 250):
            sh.draw_line(pymupdf.Point(x, 80), pymupdf.Point(x, 140))
        sh.finish(color=(0, 0, 0), width=1)
        sh.commit()
        p.insert_text((60, 100), "Node")
        p.insert_text((160, 100), "Latency")
        p.insert_text((60, 130), "EdgeA")
        p.insert_text((160, 130), "12.5")
        pf1 = root / "tbl.pdf"
        pf1.write_bytes(pdoc.tobytes())
        pdf_tbls = DocumentTableExtractor(cfg).extract_pdf_tables(pf1)

        out = {
            "status": "EVALUATED",
            "schema_type_accuracy": round(col_correct / float(len(expected_types)), 4),
            "columns_matched": f"{col_correct}/{len(expected_types)}",
            "leading_zero_id_preserved": id_preserved,
            "decimal_currency_exact_sum": decimal_exact,
            "xlsx_sheets_extracted": len(xlsx_tbls),
            "docx_merged_no_double_count": no_double_count,
            "pdf_native_tables_extracted": len(pdf_tbls),
        }
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
