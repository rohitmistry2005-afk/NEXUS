"""CPU, memory, latency, model-switching, and storage benchmark for Phase 6 vision modules."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pymupdf
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.ml.text_encoder import TextEncoder  # noqa: E402
from backend.app.vision.clip_encoder import ClipEncoder  # noqa: E402
from backend.app.vision.ocr_engine import TesseractOcrEngine  # noqa: E402
from backend.app.vision.pdf_visual_extractor import PdfVisualExtractor  # noqa: E402


class _BenchProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def main() -> int:
    proc = psutil.Process()
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory(prefix="nexus_bench_vis_") as tmp:
        root = Path(tmp)
        cfg = Settings(
            _env_file=None,
            project_root=root,
            allow_external_storage_roots=True,
            storage_dir=root / "storage",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
            max_active_models=1,
        )
        cfg.ensure_storage_directories()

        # 1. PDF single-page rasterization + OCR latency
        im_txt = Image.new("RGB", (800, 220), (255, 255, 255))
        ImageDraw.Draw(im_txt).text((30, 80), "BENCHMARK OCR PIPELINE 2026", fill=(0, 0, 0))
        buf = io.BytesIO()
        im_txt.save(buf, format="PNG")
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_image(pymupdf.Rect(36, 72, 540, 240), stream=buf.getvalue())
        t0 = time.perf_counter()
        rendered_im, _ = PdfVisualExtractor(cfg).render_page_rgb(doc[0])
        pdf_render_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ocr_engine = TesseractOcrEngine(cfg)
        t0 = time.perf_counter()
        ocr_out = ocr_engine.extract(rendered_im, strategy="document_scan")
        ocr_page_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rendered_im.close()
        doc.close()

        # 2. MiniLM <-> CLIP switching & cold vs warm CLIP encoding latency
        sm = StorageManager(cfg)
        rg = ResourceGuard(cfg, sm, probe=_BenchProbe())
        mm = ModelManager(cfg, rg, sm)
        register_default_models(mm, cfg)
        text_enc = TextEncoder(cfg, mm)
        clip_enc = ClipEncoder(cfg, mm)

        t0 = time.perf_counter()
        text_enc.encode_query("warmup minilm text query")
        minilm_cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after_minilm_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        sample1 = Image.new("RGB", (512, 512), (200, 40, 40))
        sample2 = Image.new("RGB", (512, 512), (40, 40, 200))

        t0 = time.perf_counter()
        clip_enc.encode_images([sample1], batch_size=1)
        clip_switch_and_cold_bs1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after_clip_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        t0 = time.perf_counter()
        clip_enc.encode_images([sample1], batch_size=1)
        clip_warm_bs1_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        clip_enc.encode_images([sample1, sample2], batch_size=2)
        clip_warm_bs2_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        clip_enc.encode_text_query("a red square diagram")
        clip_text_query_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        text_enc.encode_query("switch back to minilm text encoder")
        clip_to_minilm_switch_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    proj_bytes = (
        _dir_size(REPO_ROOT / "storage")
        + _dir_size(REPO_ROOT / "backend")
        + _dir_size(REPO_ROOT / ".venv")
    )
    clip_dir_bytes = _dir_size(
        REPO_ROOT / "storage" / "models" / "vision" / "clip-vit-base-patch32"
    )

    print(
        json.dumps(
            {
                "status": "BENCHMARKED",
                "pdf_page_render_175dpi_ms": pdf_render_ms,
                "ocr_single_page_ms": ocr_page_ms,
                "ocr_mean_confidence": ocr_out.mean_confidence,
                "minilm_cold_load_and_encode_ms": minilm_cold_ms,
                "clip_switch_cold_batch1_ms": clip_switch_and_cold_bs1_ms,
                "clip_warm_batch1_ms": clip_warm_bs1_ms,
                "clip_warm_batch2_ms": clip_warm_bs2_ms,
                "clip_text_query_ms": clip_text_query_ms,
                "clip_to_minilm_switch_ms": clip_to_minilm_switch_ms,
                "rss_mb": {
                    "baseline": rss_start_mb,
                    "after_minilm": rss_after_minilm_mb,
                    "after_clip": rss_after_clip_mb,
                    "peak_observed": max(rss_start_mb, rss_after_minilm_mb, rss_after_clip_mb),
                },
                "storage": {
                    "clip_model_bytes": clip_dir_bytes,
                    "clip_model_mb": round(clip_dir_bytes / (1024 * 1024), 2),
                    "project_core_gb": round(proj_bytes / (1024**3), 4),
                    "ceiling_gb": 3.0,
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
