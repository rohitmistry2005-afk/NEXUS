"""Offline reproducible OCR evaluation across clean, rotated, noisy, low-contrast, & scanned PDF."""

from __future__ import annotations

import io
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.evaluation import compute_cer, compute_wer, summarize_ocr_evaluation  # noqa: E402
from backend.app.vision.image_preprocessor import ImagePreprocessor  # noqa: E402
from backend.app.vision.ocr_engine import TesseractOcrEngine  # noqa: E402
from backend.app.vision.pdf_visual_extractor import PdfVisualExtractor  # noqa: E402


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _render_card(
    text: str,
    *,
    width: int = 960,
    height: int = 240,
    font_size: int = 34,
    bg: tuple[int, int, int] = (255, 255, 255),
    fg: tuple[int, int, int] = (0, 0, 0),
    rotate: int = 0,
    noise: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    draw.multiline_text((40, 55), text, fill=fg, font=_load_font(font_size), spacing=12)
    if noise:
        rng = random.Random(42)
        arr = np.asarray(im, dtype=np.int16)
        for _ in range(2200):
            x = rng.randint(0, width - 1)
            y = rng.randint(0, height - 1)
            arr[y, x] = np.clip(arr[y, x] - 75, 0, 255)
        im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if rotate:
        im = im.rotate(rotate, expand=True, fillcolor=bg)
    return im


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_eval_ocr_") as tmp:
        root = Path(tmp)
        cfg = Settings(_env_file=None, project_root=root, storage_dir=root / "storage")
        cfg.ensure_storage_directories()
        engine = TesseractOcrEngine(cfg)
        avail = engine.get_availability()
        if not avail.get("available"):
            print(json.dumps({"status": "UNAVAILABLE", "reason": avail.get("reason")}, indent=2))
            return 1

        # EXIF orientation=6 fixture decoded through safe EXIF transpose pipeline
        exif_src = _render_card("EXIF ORIENTATION GUARD 2026")
        exif_rot = exif_src.rotate(90, expand=True)
        exif_meta = exif_rot.getexif()
        exif_meta[274] = 6
        exif_buf = io.BytesIO()
        exif_rot.save(exif_buf, format="JPEG", quality=95, exif=exif_meta.tobytes())
        exif_clean, _, _ = ImagePreprocessor.load_safe_rgb(
            exif_buf.getvalue(), max_pixels=cfg.max_decoded_pixels
        )

        cases = [
            (
                "clean_doc",
                "NEXUS SQLITE METADATA STORE",
                _render_card("NEXUS SQLITE METADATA STORE"),
                "document_scan",
            ),
            (
                "clean_num",
                "LATENCY P95 UNDER 450 MS",
                _render_card("LATENCY P95 UNDER 450 MS"),
                "document_scan",
            ),
            (
                "low_contrast",
                "CPU ONLY EMBEDDING ENGINE",
                _render_card("CPU ONLY EMBEDDING ENGINE", bg=(235, 235, 235), fg=(120, 120, 120)),
                "scene_text",
            ),
            (
                "mild_noise",
                "VISUAL CITATION PROVENANCE",
                _render_card("VISUAL CITATION PROVENANCE", noise=True),
                "document_scan",
            ),
            (
                "slight_tilt",
                "HYBRID MULTIMODAL RETRIEVAL",
                _render_card("HYBRID MULTIMODAL RETRIEVAL", rotate=3),
                "document_scan",
            ),
            (
                "multiline_block",
                "BATCH INGESTION PIPELINE LOCAL QDRANT VECTOR STORE",
                _render_card(
                    "BATCH INGESTION PIPELINE\nLOCAL QDRANT VECTOR STORE",
                    height=260,
                    font_size=32,
                ),
                "document_scan",
            ),
            (
                "small_table_font",
                "QUARTER REVENUE 14250 USD",
                _render_card("QUARTER REVENUE 14250 USD", font_size=22),
                "document_scan",
            ),
            (
                "exif_rotated_scan",
                "EXIF ORIENTATION GUARD 2026",
                exif_clean,
                "document_scan",
            ),
            (
                "dark_banner_scene",
                "SYSTEM TELEMETRY NODE",
                _render_card(
                    "SYSTEM TELEMETRY NODE",
                    bg=(25, 32, 48),
                    fg=(245, 248, 255),
                ),
                "scene_text",
            ),
        ]

        # Scanned PDF fixture
        scan_img = _render_card("SCANNED PDF APPENDIX SECTION")
        buf = io.BytesIO()
        scan_img.save(buf, format="PNG")
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_image(pymupdf.Rect(36, 72, 540, 240), stream=buf.getvalue())
        pdf_path = root / "scanned_eval.pdf"
        pdf_path.write_bytes(doc.tobytes())
        with pymupdf.open(str(pdf_path)) as opened:
            rendered, pt_size = PdfVisualExtractor(cfg).render_page_rgb(opened[0])
        cases.append(
            ("scanned_pdf_page", "SCANNED PDF APPENDIX SECTION", rendered, "document_scan")
        )

        results = []
        for label, ref, img, strat in cases:
            out = engine.extract(img, strategy=strat)
            cer = compute_cer(ref, out.extracted_text)
            wer = compute_wer(ref, out.extracted_text)
            results.append(
                {
                    "case": label,
                    "reference": ref,
                    "hypothesis": out.extracted_text.replace("\n", " "),
                    "cer": cer,
                    "wer": wer,
                    "mean_confidence": out.mean_confidence,
                    "latency_ms": out.processing_duration_ms,
                }
            )
            img.close()

        summary = summarize_ocr_evaluation(results)
        print(
            json.dumps(
                {
                    "status": "EVALUATED",
                    "tesseract_version": avail.get("version"),
                    "summary": summary,
                    "cases": results,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
