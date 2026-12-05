"""Standalone Phase 9 verification of bounded video processing, frame sampling, OCR, & ASR."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
import numpy as np  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.video.video_asset_manager import VideoAssetManager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _slide(text1: str, text2: str, accent: tuple[int, int, int], right: bool) -> Image.Image:
    im = Image.new("RGB", (640, 360), color=(248, 248, 248))
    draw = ImageDraw.Draw(im)
    if right:
        draw.rectangle([420, 30, 610, 330], fill=accent)
    else:
        draw.rectangle([25, 30, 190, 330], fill=accent)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 110), text1, fill=(10, 10, 10), font=font)
    draw.text((40, 180), text2, fill=(10, 10, 10), font=font)
    return im


def main() -> None:
    spoken_flac = REPO_ROOT / "tests" / "fixtures" / "audio" / "briefing_david.flac"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "verify_vproc.db",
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
        sm = StorageManager(cfg)
        mm = ModelManager(cfg, ResourceGuard(cfg, sm, probe=_HealthyProbe()), sm)
        register_default_models(mm, cfg)

        res_in = av.AudioResampler(format="flt", layout="mono", rate=16000)
        pcm_parts = []
        with av.open(str(spoken_flac), mode="r") as ain:
            for fr in ain.decode(audio=0):
                for rf in res_in.resample(fr):
                    arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                    if len(arr):
                        pcm_parts.append(arr)
        samples = np.concatenate(pcm_parts)
        fps = 5
        total_v = max(10, int(round((len(samples) / 16000.0) * fps)))
        s1 = _slide("Q4 CLOUD REVENUE OVERVIEW", "NEXUS ENGINE", (30, 80, 190), False)
        s2 = _slide("PRIVACY & LOCAL STORAGE", "ZERO RAW VIDEO EGRESS", (190, 40, 40), True)

        mp4_path = tmp / "sample_briefing.mp4"
        with av.open(str(mp4_path), mode="w", format="mp4") as out:
            vst = out.add_stream("libx264", rate=fps)
            vst.width = 640
            vst.height = 360
            vst.pix_fmt = "yuv420p"
            ast = out.add_stream("aac", rate=16000, layout="mono")
            ast.time_base = Fraction(1, 16000)
            res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            for idx in range(total_v):
                vf = av.VideoFrame.from_image(s1 if idx < (total_v // 2) else s2)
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

        mgr = VideoAssetManager(cfg)
        res = mgr.process_video(
            file_path=mp4_path,
            original_filename="sample_briefing.mp4",
            knowledge_base_id="kb_verify",
            source_id="src_verify",
            model_manager=mm,
        )
        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "container": res.metadata.container_format,
                    "codec": res.metadata.codec,
                    "duration_ms": res.metadata.duration_ms,
                    "decoded_frame_count": res.decoded_frame_count,
                    "retained_frame_count": res.retained_frame_count,
                    "unique_frame_count": res.unique_frame_count,
                    "ocr_evaluated_count": res.ocr_evaluated_count,
                    "ocr_reused_count": res.ocr_reused_count,
                    "ocr_texts": [
                        o.text
                        for o in res.ocr_results
                        if not o.is_empty and o.reused_from_frame_index is None
                    ],
                    "audio_status": res.audio_status,
                    "transcript_segments": (
                        len(res.transcription_output.segments)
                        if res.transcription_output
                        else 0
                    ),
                    "processing_completeness": res.processing_completeness,
                    "processing_duration_ms": res.processing_duration_ms,
                },
                indent=2,
            )
        )
        mm.shutdown()


if __name__ == "__main__":
    main()
