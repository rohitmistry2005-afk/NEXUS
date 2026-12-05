"""Phase 9 CPU performance & RSS memory benchmark across video stages."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
import numpy as np  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.database.session import DatabaseManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.ml.text_encoder import TextEncoder  # noqa: E402
from backend.app.retrieval.video_search import VideoSearchService  # noqa: E402
from backend.app.vector.qdrant_store import QdrantLocalVectorStore  # noqa: E402
from backend.app.video.video_decoder import BoundedVideoDecoder  # noqa: E402
from backend.app.video.video_ocr_processor import VideoOcrProcessor  # noqa: E402
from backend.app.video.video_validator import VideoValidator  # noqa: E402
from backend.app.vision.clip_encoder import ClipEncoder  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def main() -> None:
    spoken = REPO_ROOT / "tests" / "fixtures" / "audio" / "briefing_david.flac"
    res_in = av.AudioResampler(format="flt", layout="mono", rate=16000)
    parts = []
    with av.open(str(spoken), mode="r") as ain:
        for fr in ain.decode(audio=0):
            for rf in res_in.resample(fr):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    parts.append(arr)
    samples = np.concatenate(parts)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "bench_video.db",
            uploads_dir=tmp / "storage" / "uploads",
            processed_dir=tmp / "storage" / "processed",
            vectors_dir=tmp / "storage" / "vectors",
            backup_dir=tmp / "storage" / "backups",
            tmp_dir=tmp / "storage" / "tmp",
            log_dir=tmp / "storage" / "logs",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
        )
        cfg.ensure_storage_directories()
        ac = Config(str(REPO_ROOT / "alembic.ini"))
        ac.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(ac, "head")

        mp4 = tmp / "bench.mp4"
        fps = 5
        total_v = max(10, int(round((len(samples) / 16000.0) * fps)))
        im = Image.new("RGB", (640, 360), color=(248, 248, 248))
        d = ImageDraw.Draw(im)
        d.rectangle([30, 30, 180, 330], fill=(35, 90, 190))
        try:
            f = ImageFont.truetype("arial.ttf", 28)
        except Exception:
            f = ImageFont.load_default()
        d.text((210, 140), "NEXUS BENCHMARK METRICS", fill=(10, 10, 10), font=f)

        with av.open(str(mp4), mode="w", format="mp4") as out:
            vst = out.add_stream("libx264", rate=fps)
            vst.width = 640
            vst.height = 360
            vst.pix_fmt = "yuv420p"
            ast = out.add_stream("aac", rate=16000, layout="mono")
            ast.time_base = Fraction(1, 16000)
            res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            for idx in range(total_v):
                vf = av.VideoFrame.from_image(im)
                vf.pts = idx
                for pkt in vst.encode(vf):
                    out.mux(pkt)
            for pkt in vst.encode(None):
                out.mux(pkt)
            apts = 0
            for off in range(0, len(samples), 1024):
                af = av.AudioFrame.from_ndarray(
                    samples[off : off + 1024].reshape(1, -1), format="flt", layout="mono"
                )
                af.sample_rate = 16000
                for rf in res_out.resample(af):
                    rf.pts = apts
                    apts += rf.samples
                    for pkt in ast.encode(rf):
                        out.mux(pkt)
            for rf in res_out.resample(None):
                rf.pts = apts
                apts += rf.samples
                for pkt in ast.encode(rf):
                    out.mux(pkt)
            for pkt in ast.encode(None):
                out.mux(pkt)

        sm = StorageManager(cfg)
        mm = ModelManager(cfg, ResourceGuard(cfg, sm, probe=_HealthyProbe()), sm)
        register_default_models(mm, cfg)
        db = DatabaseManager(cfg)
        vs = QdrantLocalVectorStore(cfg)

        rss_before = _rss_mb()

        t0 = time.perf_counter()
        meta = VideoValidator(cfg).validate_video_file(mp4, original_filename="bench.mp4")
        validate_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        dec = BoundedVideoDecoder(cfg).decode_sampled_frames(
            mp4, metadata=meta, knowledge_base_id="kb_b", source_id="src_b"
        )
        decode_sample_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        ocr_out = VideoOcrProcessor(cfg).extract_frames_ocr(dec.frames)
        ocr_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        from backend.app.video.video_audio_processor import VideoAudioProcessor

        t0 = time.perf_counter()
        _am, tr_out, a_stat, _aw = VideoAudioProcessor(cfg).process_video_audio(
            file_path=mp4, metadata=meta, model_manager=mm
        )
        whisper_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after_whisper = _rss_mb()

        clip = ClipEncoder(cfg, mm)
        t0 = time.perf_counter()
        _qvis = clip.encode_text_query("blue rectangle chart")
        clip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after_clip = _rss_mb()

        txt = TextEncoder(cfg, mm)
        t0 = time.perf_counter()
        _qtxt = txt.encode_query("quarterly revenue")
        minilm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after_minilm = _rss_mb()

        _vss = VideoSearchService(
            settings=cfg, db=db, text_encoder=txt, vector_store=vs, clip_encoder=clip
        )
        active_models_at_end = len(mm.active_heavy_model_ids())

        mm.shutdown()
        vs.close()
        db.dispose()

        print(
            json.dumps(
                {
                    "status": "BENCHMARKED",
                    "video_duration_ms": meta.duration_ms,
                    "decoded_frames": dec.decoded_frame_count,
                    "retained_frames": len(dec.frames),
                    "ocr_evaluated": ocr_out.evaluated_count,
                    "ocr_reused": ocr_out.reused_count,
                    "audio_status": a_stat,
                    "transcript_segments": len(tr_out.segments) if tr_out else 0,
                    "timings_ms": {
                        "validate": validate_ms,
                        "decode_and_sample": decode_sample_ms,
                        "ocr": ocr_ms,
                        "whisper_asr": whisper_ms,
                        "clip_encode": clip_ms,
                        "minilm_encode": minilm_ms,
                    },
                    "rss_mb": {
                        "baseline": rss_before,
                        "after_whisper": rss_after_whisper,
                        "after_clip": rss_after_clip,
                        "after_minilm": rss_after_minilm,
                    },
                    "max_active_models_enforced": active_models_at_end <= 1,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
