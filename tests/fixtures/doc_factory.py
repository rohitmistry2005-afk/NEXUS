"""Deterministic small local document fixture generators for Phase 3 tests."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pymupdf
from docx import Document


def create_text_pdf(
    path: Path,
    pages: list[str],
    *,
    title: str = "NEXUS Test PDF",
    author: str = "NEXUS QA",
) -> Path:
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": author})
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def create_encrypted_pdf(path: Path, text: str = "Secret content") -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    return path


def create_valid_docx(
    path: Path,
    *,
    title: str = "NEXUS Architecture Spec",
    author: str = "NEXUS QA",
) -> Path:
    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = author

    doc.add_heading("System Overview", level=1)
    doc.add_paragraph(
        "NEXUS is a local-first multimodal RAG knowledge intelligence engine designed for "
        "resource-constrained hardware."
    )
    doc.add_heading("Ingestion Pipeline", level=2)
    doc.add_paragraph("First bullet item", style="List Bullet")
    doc.add_paragraph("Second bullet item", style="List Bullet")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Format"
    table.cell(0, 1).text = "Limit"
    table.cell(1, 0).text = "PDF"
    table.cell(1, 1).text = "50 MB"

    doc.add_paragraph("Closing paragraph after table.")
    doc.save(str(path))
    return path


def create_custom_zip_docx(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return path
