"""Phase 3 unit tests: processors, validator, normalizer, tokenizer, and chunking."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    DocumentPageLimitExceededError,
    EmptyDocumentError,
    EncryptedDocumentError,
    ExtractionLimitExceededError,
    InvalidDocumentFormatError,
    JobCancellationError,
    TokenizerUnavailableError,
    UnsafeDocumentArchiveError,
    UnsupportedEncodingError,
)
from backend.app.ingestion.chunking import TokenAwareChunker
from backend.app.ingestion.contracts import ExtractedContentUnit
from backend.app.ingestion.processors.base import ProcessorContext
from backend.app.ingestion.processors.docx_processor import DocxDocumentProcessor
from backend.app.ingestion.processors.markdown_processor import MarkdownDocumentProcessor
from backend.app.ingestion.processors.pdf_processor import PdfDocumentProcessor
from backend.app.ingestion.processors.text_processor import TextDocumentProcessor
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.ingestion.validator import DocumentValidator
from tests.fixtures.doc_factory import (
    create_custom_zip_docx,
    create_encrypted_pdf,
    create_text_pdf,
    create_valid_docx,
)

REAL_TOKENIZER_DIR = Path(__file__).resolve().parents[2] / "storage" / "tokenizers"


def _copy_real_tokenizer(settings: Settings) -> None:
    src = REAL_TOKENIZER_DIR / "all-MiniLM-L6-v2"
    dst = settings.resolved_tokenizer_dir / "all-MiniLM-L6-v2"
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _ctx(settings: Settings, cancel_flag: list[bool] | None = None) -> ProcessorContext:
    def _check() -> None:
        if cancel_flag and cancel_flag[0]:
            raise JobCancellationError("Cancelled in test")

    return ProcessorContext(settings=settings, cancellation_check=_check)


def test_pdf_processor_native_scanned_mixed_limits_and_security(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    validator = DocumentValidator(isolated_settings)
    proc = PdfDocumentProcessor()

    # 1. Valid multipage native PDF
    pdf_path = create_text_pdf(
        tmp_path / "multi.pdf",
        [
            "Page one contains native extractable text for NEXUS verification.",
            "Page two contains additional structured documentation content.",
        ],
    )
    rep = validator.validate_file(pdf_path, original_filename="multi.pdf")
    assert rep.page_count == 2
    res = proc.extract(source_id="src-1", file_path=pdf_path, ctx=_ctx(isolated_settings))
    assert res.extraction_completeness == "COMPLETE"
    assert res.ocr_required is False
    assert res.page_count == 2
    assert [u.page_number for u in res.units] == [1, 2]
    assert res.document_metadata["title"] == "NEXUS Test PDF"
    assert res.units[0].bounding_box is not None

    # 2. Fully scanned / blank-text PDF -> OCR_REQUIRED, 0 fake units
    scanned_path = create_text_pdf(tmp_path / "scanned.pdf", ["", ""])
    res_scanned = proc.extract(
        source_id="src-scan", file_path=scanned_path, ctx=_ctx(isolated_settings)
    )
    assert res_scanned.extraction_completeness == "OCR_REQUIRED"
    assert res_scanned.ocr_required is True
    assert res_scanned.ocr_pages == [1, 2]
    assert res_scanned.units == []

    # 3. Mixed native + scanned PDF -> PARTIAL
    mixed_path = create_text_pdf(
        tmp_path / "mixed.pdf",
        ["Extractable page one content with sufficient length.", ""],
    )
    res_mixed = proc.extract(
        source_id="src-mix", file_path=mixed_path, ctx=_ctx(isolated_settings)
    )
    assert res_mixed.extraction_completeness == "PARTIAL"
    assert res_mixed.ocr_required is True
    assert res_mixed.ocr_pages == [2]
    assert len(res_mixed.units) == 1

    # 4. Encrypted PDF rejected
    enc_path = create_encrypted_pdf(tmp_path / "enc.pdf")
    with pytest.raises(EncryptedDocumentError):
        validator.validate_file(enc_path, original_filename="enc.pdf")

    # 5. Malformed PDF rejected
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\ncorrupted-binary-payload")
    with pytest.raises(InvalidDocumentFormatError):
        validator.validate_file(bad_pdf, original_filename="bad.pdf")

    # 6. Page limit enforced
    isolated_settings.max_pdf_pages = 1
    with pytest.raises(DocumentPageLimitExceededError):
        validator.validate_file(pdf_path, original_filename="multi.pdf")
    isolated_settings.max_pdf_pages = 200

    # 7. Cancellation during extraction
    with pytest.raises(JobCancellationError):
        proc.extract(
            source_id="src-cancel",
            file_path=pdf_path,
            ctx=_ctx(isolated_settings, cancel_flag=[True]),
        )


def test_docx_processor_and_archive_security(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    validator = DocumentValidator(isolated_settings)
    proc = DocxDocumentProcessor()

    docx_path = create_valid_docx(tmp_path / "spec.docx")
    validator.validate_file(docx_path, original_filename="spec.docx")
    res = proc.extract(source_id="src-docx", file_path=docx_path, ctx=_ctx(isolated_settings))

    assert res.extraction_completeness == "COMPLETE"
    assert res.page_count is None  # Never fabricate page numbers for DOCX
    unit_types = [u.unit_type for u in res.units]
    assert "heading" in unit_types
    assert "table" in unit_types
    assert "list_item" in unit_types
    assert res.units[1].heading_path == ["System Overview"]
    # Table preserved in true order before closing paragraph
    table_idx = unit_types.index("table")
    assert "PDF | 50 MB" in res.units[table_idx].normalized_text
    assert res.units[-1].normalized_text == "Closing paragraph after table."

    # Unsafe archive traversal
    trav_docx = create_custom_zip_docx(
        tmp_path / "traversal.docx",
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            "../escape.txt": b"evil",
        },
    )
    with pytest.raises(UnsafeDocumentArchiveError):
        validator.validate_file(trav_docx, original_filename="traversal.docx")

    # Unsafe macro / executable entry
    macro_docx = create_custom_zip_docx(
        tmp_path / "macro.docx",
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            "word/vbaProject.bin": b"macro-bytes",
        },
    )
    with pytest.raises(UnsafeDocumentArchiveError):
        validator.validate_file(macro_docx, original_filename="macro.docx")

    # XXE DOCTYPE/ENTITY rejection
    xxe_docx = create_custom_zip_docx(
        tmp_path / "xxe.docx",
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><w:document/>',
        },
    )
    with pytest.raises(UnsafeDocumentArchiveError):
        validator.validate_file(xxe_docx, original_filename="xxe.docx")

    # Compression ratio & entry count limits
    isolated_settings.docx_max_entries = 2
    too_many = create_custom_zip_docx(
        tmp_path / "many.docx",
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            "word/styles.xml": b"<w:styles/>",
        },
    )
    with pytest.raises(UnsafeDocumentArchiveError):
        validator.validate_file(too_many, original_filename="many.docx")
    isolated_settings.docx_max_entries = 2000

    # High compression ratio fixture (small repeated payload)
    isolated_settings.docx_max_compression_ratio = 5.0
    compressible = create_custom_zip_docx(
        tmp_path / "ratio.docx",
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"A" * 50000,
        },
    )
    with pytest.raises(UnsafeDocumentArchiveError):
        validator.validate_file(compressible, original_filename="ratio.docx")


def test_txt_markdown_and_conservative_normalization(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    validator = DocumentValidator(isolated_settings)
    txt_proc = TextDocumentProcessor()
    md_proc = MarkdownDocumentProcessor()

    # UTF-8 BOM + UTF-16 TXT
    bom_txt = tmp_path / "bom.txt"
    bom_txt.write_bytes(
        b"\xef\xbb\xbfFirst paragraph with URL https://example.com.\n\nSecond line."
    )
    rep_bom = validator.validate_file(bom_txt, original_filename="bom.txt")
    assert rep_bom.detected_encoding == "utf-8-sig"
    txt_res = txt_proc.extract(source_id="t1", file_path=bom_txt, ctx=_ctx(isolated_settings))
    assert len(txt_res.units) == 2
    assert txt_res.units[0].line_start == 1
    assert "https://example.com" in txt_res.units[0].normalized_text

    utf16_txt = tmp_path / "u16.txt"
    utf16_txt.write_text("Unicode α + β = γ", encoding="utf-16")
    rep_u16 = validator.validate_file(utf16_txt, original_filename="u16.txt")
    assert rep_u16.detected_encoding == "utf-16"

    # Invalid encoding & binary disguised as text
    bad_enc = tmp_path / "latin.txt"
    bad_enc.write_bytes(b"\xff\xfe\x00\xd8")
    with pytest.raises((UnsupportedEncodingError, InvalidDocumentFormatError)):
        validator.validate_file(bad_enc, original_filename="latin.txt")

    bin_txt = tmp_path / "bin.txt"
    bin_txt.write_bytes(b"ELF\x00\x01\x02\x03binary")
    with pytest.raises(InvalidDocumentFormatError):
        validator.validate_file(bin_txt, original_filename="bin.txt")

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\t ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        validator.validate_file(empty_txt, original_filename="empty.txt")

    # Markdown headings, lists, code block, table, links
    md_path = tmp_path / "guide.md"
    md_path.write_text(
        "# Title\n\n"
        "See [NEXUS Docs](https://example.org/docs) for `v1.0`.\n\n"
        "## Code\n\n"
        "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n\n"
        "- item one\n- item two\n\n"
        "| ColA | ColB |\n| --- | --- |\n| 1 | 2 |\n",
        encoding="utf-8",
    )
    md_res = md_proc.extract(source_id="m1", file_path=md_path, ctx=_ctx(isolated_settings))
    md_types = [u.unit_type for u in md_res.units]
    assert md_types == ["heading", "paragraph", "heading", "code_block", "list_item", "table"]
    assert md_res.units[3].metadata["language"] == "python"
    assert "    return a + b" in md_res.units[3].normalized_text
    assert md_res.units[1].metadata["links"][0]["url"] == "https://example.org/docs"

    # Normalization preserves case, code, numbers, symbols, repairs clear PDF hyphenation
    normed = normalize_text("Inter-\nnational API v2.1: x + y = 42 at https://nexus.local")
    assert normed == "International API v2.1: x + y = 42 at https://nexus.local"


def test_token_aware_chunking_provenance_limits_and_tokenizer_errors(
    isolated_settings: Settings,
) -> None:
    # Missing tokenizer raises TokenizerUnavailableError in strict mode
    strict_tm = TokenizerManager(isolated_settings, allow_fallback=False)
    with pytest.raises(TokenizerUnavailableError):
        strict_tm.count_tokens("hello world")

    # Explicit fallback discloses non-model compatibility
    fb_tm = TokenizerManager(isolated_settings, allow_fallback=True)
    assert fb_tm.is_model_compatible is False
    assert fb_tm.identifier == "whitespace_approx_fallback"

    # Real all-MiniLM-L6-v2 tokenizer
    _copy_real_tokenizer(isolated_settings)
    real_tm = TokenizerManager(isolated_settings, allow_fallback=False)
    assert real_tm.is_model_compatible is True
    assert real_tm.identifier == "sentence-transformers/all-MiniLM-L6-v2"

    isolated_settings.chunk_target_tokens = 40
    isolated_settings.chunk_overlap_tokens = 8
    chunker = TokenAwareChunker(isolated_settings, real_tm)

    units = [
        ExtractedContentUnit(
            unit_type="paragraph",
            sequence_index=0,
            raw_text="Sentence one introduces NEXUS architecture.",
            normalized_text="Sentence one introduces NEXUS architecture.",
            page_number=1,
            heading_path=["Intro"],
        ),
        ExtractedContentUnit(
            unit_type="paragraph",
            sequence_index=1,
            raw_text="Sentence two describes resource safety.",
            normalized_text="Sentence two describes resource safety.",
            page_number=1,
            heading_path=["Intro"],
        ),
        ExtractedContentUnit(
            unit_type="paragraph",
            sequence_index=2,
            raw_text=" ".join(f"tokenword{i}" for i in range(60)),
            normalized_text=" ".join(f"tokenword{i}" for i in range(60)),
            page_number=2,
            heading_path=["Details"],
        ),
    ]

    chunks_a = chunker.chunk_units(units)
    chunks_b = chunker.chunk_units(units)
    assert len(chunks_a) >= 2
    # Deterministic output
    assert [c.content_hash for c in chunks_a] == [c.content_hash for c in chunks_b]
    # Every chunk strictly respects max token target
    for ch in chunks_a:
        assert 1 <= ch.token_count <= 40
        assert ch.tokenizer_identifier == "sentence-transformers/all-MiniLM-L6-v2"
        assert ch.normalized_end_offset > ch.normalized_start_offset
    # First chunk spans both unit 0 and unit 1
    assert chunks_a[0].contributing_unit_sequences == [0, 1]

    # Chunk count limit enforced without silent truncation
    isolated_settings.max_chunks_per_source = 1
    with pytest.raises(ExtractionLimitExceededError):
        chunker.chunk_units(units)
