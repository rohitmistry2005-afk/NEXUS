"""Unit tests for Phase 6.1 visual reliability, memory caps, vector diagrams, & integrity."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import ImageValidationError
from backend.app.reasoning.context_builder import ContextBuilder
from backend.app.vision.contracts import VisualAssetType
from backend.app.vision.image_preprocessor import ImagePreprocessor
from backend.app.vision.pdf_visual_extractor import PdfVisualExtractor
from PIL import Image, ImageDraw


def _make_png(
    color: tuple[int, int, int] = (20, 90, 200),
    size: tuple[int, int] = (140, 140),
) -> bytes:
    im = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, size[0] - 20, size[1] - 20], fill=(240, 200, 40))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_prerender_memory_guard_stepdown_and_rejection(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    # 1. Very large PDF canvas: default requested 175 DPI exceeds small pixel cap -> steps down
    doc = pymupdf.open()
    page = doc.new_page(width=1200, height=1200)
    page.insert_text((80, 120), "LARGE DIAGRAM", fontsize=24)
    pdf_path = tmp_path / "large.pdf"
    pdf_path.write_bytes(doc.tobytes())

    step_cfg = isolated_settings.model_copy(
        update={
            "ocr_render_dpi": 175,
            "pdf_render_min_dpi": 72,
            "pdf_render_max_pixels": 2_500_000,
            "pdf_render_max_rgb_bytes": 10_000_000,
        }
    )
    meta: dict[str, object] = {}
    with pymupdf.open(str(pdf_path)) as opened:
        img, sz = PdfVisualExtractor(step_cfg).render_page_rgb(opened[0], metadata_out=meta)
        try:
            assert sz == (1200.0, 1200.0)
            assert meta["stepped_down"] is True
            assert int(meta["effective_dpi"]) < 175
            assert (img.size[0] * img.size[1]) <= 2_500_000
        finally:
            img.close()

    # 2. Extremely tiny pixel ceiling: even min_dpi exceeds cap -> rejected BEFORE get_pixmap
    reject_cfg = isolated_settings.model_copy(
        update={
            "ocr_render_dpi": 175,
            "pdf_render_min_dpi": 96,
            "pdf_render_max_pixels": 250_000,
            "pdf_render_max_rgb_bytes": 1_000_000,
        }
    )
    with pymupdf.open(str(pdf_path)) as opened, pytest.raises(ImageValidationError):
        PdfVisualExtractor(reject_cfg).render_page_rgb(opened[0])


def test_pdf_embedded_image_dedup_keeps_all_page_occurrences(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    png_bytes = _make_png()
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_image(pymupdf.Rect(50, 60, 190, 200), stream=png_bytes)
    p1.insert_image(pymupdf.Rect(240, 60, 380, 200), stream=png_bytes)
    p2 = doc.new_page()
    p2.insert_text((60, 60), "Blank filler page without raster.")
    p3 = doc.new_page()
    p3.insert_image(pymupdf.Rect(70, 90, 210, 230), stream=png_bytes)

    pdf_path = tmp_path / "repeated.pdf"
    pdf_path.write_bytes(doc.tobytes())

    extracted = PdfVisualExtractor(isolated_settings).extract_embedded_images(pdf_path)
    assert len(extracted) == 1
    item = extracted[0]
    assert len(item.occurrences) == 3
    pages = sorted({occ.page_number for occ in item.occurrences})
    assert pages == [1, 3]


def test_pdf_vector_diagram_region_extraction_bounded(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    shape = page.new_shape()
    # Full-page background border frame (must be ignored by >= 88% area filter)
    shape.draw_rect(pymupdf.Rect(10, 10, 585, 832))
    shape.finish(color=(0.8, 0.8, 0.8), width=1)
    # Clustered vector bar chart (>=4 vector primitives inside 220x180 pt box)
    for idx, top in enumerate((260, 220, 180, 240)):
        x0 = 90 + idx * 45
        shape.draw_rect(pymupdf.Rect(x0, top, x0 + 30, 350))
        shape.finish(fill=(0.2, 0.4 + idx * 0.1, 0.8), color=(0, 0, 0), width=1.2)
    shape.draw_line(pymupdf.Point(80, 352), pymupdf.Point(280, 352))
    shape.finish(color=(0, 0, 0), width=2)
    shape.commit()

    pdf_path = tmp_path / "vector_chart.pdf"
    pdf_path.write_bytes(doc.tobytes())

    extractor = PdfVisualExtractor(isolated_settings)
    assert extractor.extract_embedded_images(pdf_path) == []
    diagrams = extractor.extract_vector_diagram_regions(pdf_path)
    assert len(diagrams) == 1
    assert diagrams[0].asset_type == VisualAssetType.PDF_VECTOR_DIAGRAM.value
    assert diagrams[0].bounding_box_pdf is not None
    assert diagrams[0].width > 100 and diagrams[0].height > 100


def test_derivative_integrity_hash_size_and_path_guards(
    isolated_settings: Settings,
) -> None:
    prep = ImagePreprocessor(isolated_settings)
    bundle = prep.create_managed_derivatives(
        source_bytes=_make_png((50, 120, 210), size=(200, 160)),
        knowledge_base_id="kb1",
        source_id="src1",
        asset_id="asset1",
    )
    verified = prep.verify_managed_derivative(
        bundle.derivative_rel_path,
        expected_sha256=bundle.derivative_sha256,
        expected_byte_size=bundle.derivative_byte_size,
    )
    assert verified.is_file()

    # Path traversal outside processed root blocked
    with pytest.raises(ImageValidationError):
        prep.verify_managed_derivative("../../outside.png")

    # Byte length tampering caught
    original_bytes = verified.read_bytes()
    verified.write_bytes(original_bytes + b"\x00")
    with pytest.raises(ImageValidationError, match="size mismatch"):
        prep.verify_managed_derivative(
            bundle.derivative_rel_path,
            expected_sha256=bundle.derivative_sha256,
            expected_byte_size=bundle.derivative_byte_size,
        )

    # Same-size corruption caught by SHA-256
    tail = b"\x01" if original_bytes[-1:] != b"\x01" else b"\x02"
    corrupted_same_len = original_bytes[:-1] + tail
    verified.write_bytes(corrupted_same_len)
    with pytest.raises(ImageValidationError, match="SHA-256"):
        prep.verify_managed_derivative(
            bundle.derivative_rel_path,
            expected_sha256=bundle.derivative_sha256,
            expected_byte_size=bundle.derivative_byte_size,
        )


def test_multimodal_context_budget_tile_tokens_and_cumulative_cap(
    isolated_settings: Settings,
) -> None:
    prep = ImagePreprocessor(isolated_settings)
    b1 = prep.create_managed_derivatives(
        source_bytes=_make_png((210, 40, 40), size=(640, 640)),
        knowledge_base_id="kb1",
        source_id="src1",
        asset_id="a1",
    )
    b2 = prep.create_managed_derivatives(
        source_bytes=_make_png((40, 40, 210), size=(640, 640)),
        knowledge_base_id="kb1",
        source_id="src2",
        asset_id="a2",
    )
    cfg = isolated_settings.model_copy(
        update={
            "multimodal_external_max_payload_bytes": b1.derivative_byte_size + 10,
            "generation_max_input_tokens": 4000,
        }
    )
    builder = ContextBuilder(cfg)
    built = builder.build(
        question="Compare V1 and V2.",
        selected_candidates=[],
        recent_messages=[],
        system_instructions="Use citations.",
        selected_visual_candidates=[
            {
                "visual_asset_id": "a1",
                "source_id": "src1",
                "source_filename": "img1.png",
                "asset_type": "STANDALONE_IMAGE",
                "width": 640,
                "height": 640,
                "content_generation": 1,
                "visual_index_generation": 1,
                "image_hash": b1.image_hash,
                "score": 0.9,
                "derivative_storage_reference": b1.derivative_rel_path,
                "derivative_sha256": b1.derivative_sha256,
                "derivative_byte_size": b1.derivative_byte_size,
            },
            {
                "visual_asset_id": "a2",
                "source_id": "src2",
                "source_filename": "img2.png",
                "asset_type": "STANDALONE_IMAGE",
                "width": 640,
                "height": 640,
                "content_generation": 1,
                "visual_index_generation": 1,
                "image_hash": b2.image_hash,
                "score": 0.85,
                "derivative_storage_reference": b2.derivative_rel_path,
                "derivative_sha256": b2.derivative_sha256,
                "derivative_byte_size": b2.derivative_byte_size,
            },
        ],
    )
    # Only V1 fits cumulative payload cap
    assert [v.evidence_id for v in built.visual_evidences] == ["V1"]
    assert built.token_estimation_method == "char_div_4_plus_visual_tiles"
    assert built.estimated_input_tokens >= 900
    assert any("payload ceiling" in w for w in built.warnings)
