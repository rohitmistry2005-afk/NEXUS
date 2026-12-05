"""Phase 9 evaluation: adaptive frame sampling coverage, scene recall, dedup & frame OCR CER/WER."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from datetime import UTC, datetime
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
from backend.app.video.frame_sampler import AdaptiveFrameSampler  # noqa: E402
from backend.app.video.video_asset_manager import VideoAssetManager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

_WORD_RE = re.compile(r"[a-z0-9]+")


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


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[m]


def _make_slide(lines: list[str], *, bg: tuple[int, int, int], shape: int) -> Image.Image:
    im = Image.new("RGB", (640, 360), color=(250, 250, 250))
    d = ImageDraw.Draw(im)
    if shape == 0:
        d.rectangle([25, 30, 175, 330], fill=bg)
    elif shape == 1:
        d.rectangle([450, 30, 615, 330], fill=bg)
    else:
        d.ellipse([230, 220, 410, 345], fill=bg)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    for idx, ln in enumerate(lines):
        d.text((195 if shape == 0 else 45, 70 + idx * 60), ln, fill=(10, 10, 10), font=font)
    return im


def main() -> None:
    scenes = [
        (["NEXUS SYSTEM AUDIT", "PIPELINE STAGE ONE"], (25, 85, 195), 0, 15),
        (["MEMORY CEILING TWO", "CPU ONLY BUDGET"], (185, 45, 45), 1, 15),
        (["FINAL ARCHIVE STEP", "SQLITE PROVENANCE"], (30, 140, 80), 2, 15),
    ]
    ref_texts = [" ".join(s[0]) for s in scenes]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_vframes.db",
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

        mp4 = tmp / "three_scenes_static.mp4"
        fps = 5
        with av.open(str(mp4), mode="w", format="mp4") as out:
            vst = out.add_stream("libx264", rate=fps)
            vst.width = 640
            vst.height = 360
            vst.pix_fmt = "yuv420p"
            pts = 0
            for lines, bg, sh, count in scenes:
                im = _make_slide(lines, bg=bg, shape=sh)
                for _ in range(count):
                    vf = av.VideoFrame.from_image(im)
                    vf.pts = pts
                    pts += 1
                    for pkt in vst.encode(vf):
                        out.mux(pkt)
            for pkt in vst.encode(None):
                out.mux(pkt)

        # Evaluate real pipeline on 3-scene 9s video with repeated static slides
        v_cfg = cfg.model_copy(
            update={
                "video_target_sampling_interval_seconds": 1.0,
                "video_scene_diff_threshold": 0.08,
            }
        )
        res = VideoAssetManager(v_cfg).process_video(
            file_path=mp4,
            original_filename="three_scenes_static.mp4",
            knowledge_base_id="kb_eval",
            source_id="src_eval",
            model_manager=mm,
        )

        # Scene capture recall across expected cut timestamps [0ms, 3000ms, 6000ms]
        expected_cuts = [0, 3000, 6000]
        captured_cuts = sum(
            1
            for cut in expected_cuts
            if any(abs(f.timestamp_ms - cut) <= 450 for f in res.frames)
        )
        scene_recall = captured_cuts / len(expected_cuts)

        # OCR WER / CER on captured unique slides
        hyp_joined = " ".join(
            o.text
            for o in res.ocr_results
            if not o.is_empty and o.reused_from_frame_index is None
        ).lower()
        ref_joined = " ".join(ref_texts).lower()
        rw = _WORD_RE.findall(ref_joined)
        hw = _WORD_RE.findall(hyp_joined)
        ocr_wer = _levenshtein(rw, hw) / max(1, len(rw))
        ocr_cer = _levenshtein(" ".join(rw), " ".join(hw)) / max(1, len(" ".join(rw)))

        # Long-duration (900s = 15 min) full-timeline coverage check via AdaptiveFrameSampler
        sampler = AdaptiveFrameSampler(
            declared_duration_ms=900_000,
            max_retained_frames=120,
            target_interval_seconds=5.0,
            scene_diff_threshold=0.14,
        )
        black = np.zeros((36, 64), dtype=np.uint8)
        white = np.full((36, 64), 235, dtype=np.uint8)
        long_ts: list[int] = []
        for s in range(900):
            dec = sampler.evaluate_frame(
                timestamp_ms=s * 1000,
                thumb_gray=white if s in (120, 480, 780) else black,
                is_first_decoded=(s == 0),
            )
            if dec.should_keep:
                long_ts.append(s * 1000)

        dedup_pct = (
            (res.retained_frame_count - res.unique_frame_count)
            / max(1, res.retained_frame_count)
        ) * 100.0
        mm.shutdown()

        print(
            json.dumps(
                {
                    "status": "EVALUATED",
                    "video_duration_ms": res.metadata.duration_ms,
                    "decoded_frames": res.decoded_frame_count,
                    "retained_frames": res.retained_frame_count,
                    "unique_frames": res.unique_frame_count,
                    "duplicate_reduction_pct": round(dedup_pct, 2),
                    "scene_cut_recall": round(scene_recall, 4),
                    "ocr_evaluated": res.ocr_evaluated_count,
                    "ocr_reused": res.ocr_reused_count,
                    "ocr_wer": round(ocr_wer, 4),
                    "ocr_cer": round(ocr_cer, 4),
                    "long_video_900s_retained": len(long_ts),
                    "long_video_span_coverage_pct": round((long_ts[-1] / 900_000.0) * 100.0, 2),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
