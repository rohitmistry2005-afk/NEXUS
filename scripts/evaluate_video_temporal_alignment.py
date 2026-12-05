"""Phase 9 evaluation: cross-stream A/V timeline synchronization & coordinator accuracy."""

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
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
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


def _decode_16k(path: Path) -> np.ndarray:
    res = av.AudioResampler(format="flt", layout="mono", rate=16000)
    parts = []
    with av.open(str(path), mode="r") as inp:
        for fr in inp.decode(audio=0):
            for rf in res.resample(fr):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    parts.append(arr)
    return np.concatenate(parts)


def main() -> None:
    fixtures = REPO_ROOT / "tests" / "fixtures" / "audio"
    arr0 = _decode_16k(fixtures / "briefing_david.flac")
    arr1 = _decode_16k(fixtures / "security_zira.flac")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_vtl.db",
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

        sm = StorageManager(cfg)
        mm = ModelManager(cfg, ResourceGuard(cfg, sm, probe=_HealthyProbe()), sm)
        register_default_models(mm, cfg)

        # Video starts at 0ms; audio track has intentional +2000ms stream delay vs video frames
        delay_ms = 2000
        sil_mid = np.zeros(16000 * 4, dtype=np.float32)
        audio_track = np.concatenate((arr0, sil_mid, arr1))
        total_dur_s = (delay_ms / 1000.0) + (len(audio_track) / 16000.0) + 0.5
        fps = 5
        total_vframes = int(round(total_dur_s * fps))

        # Scene switches right when speech cluster 2 starts!
        c2_start_ms = delay_ms + int(round(((len(arr0) + len(sil_mid)) / 16000.0) * 1000.0))
        switch_v_idx = int(round((c2_start_ms / 1000.0) * fps))

        def _slide(txt: str, accent: tuple[int, int, int], right: bool) -> Image.Image:
            im = Image.new("RGB", (640, 360), color=(248, 248, 248))
            d = ImageDraw.Draw(im)
            d.rectangle([420 if right else 20, 30, 610 if right else 180, 330], fill=accent)
            try:
                f = ImageFont.truetype("arial.ttf", 28)
            except Exception:
                f = ImageFont.load_default()
            d.text((40, 140), txt, fill=(10, 10, 10), font=f)
            return im

        s1 = _slide("QUARTERLY BRIEFING PHASE", (30, 80, 180), False)
        s2 = _slide("USER CONSENT POLICY PHASE", (180, 40, 40), True)

        mp4 = tmp / "offset_av.mp4"
        with av.open(str(mp4), mode="w", format="mp4") as out:
            vst = out.add_stream("libx264", rate=fps)
            vst.width = 640
            vst.height = 360
            vst.pix_fmt = "yuv420p"
            ast = out.add_stream("aac", rate=16000, layout="mono")
            ast.time_base = Fraction(1, 16000)
            res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)

            for i in range(total_vframes):
                vf = av.VideoFrame.from_image(s1 if i < switch_v_idx else s2)
                vf.pts = i
                for pkt in vst.encode(vf):
                    out.mux(pkt)
            for pkt in vst.encode(None):
                out.mux(pkt)

            apts = int(round((delay_ms / 1000.0) * 16000))
            for off in range(0, len(audio_track), 1024):
                af = av.AudioFrame.from_ndarray(
                    audio_track[off : off + 1024].reshape(1, -1), format="flt", layout="mono"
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

        v_cfg = cfg.model_copy(
            update={
                "video_target_sampling_interval_seconds": 3.0,
                "video_scene_diff_threshold": 0.08,
            }
        )
        res = VideoAssetManager(v_cfg).process_video(
            file_path=mp4,
            original_filename="offset_av.mp4",
            knowledge_base_id="kb_tl",
            source_id="src_tl",
            model_manager=mm,
        )
        assert res.transcription_output is not None
        segs = res.transcription_output.segments
        c1_obs = segs[0].start_ms
        c2_segs = [s for s in segs if s.start_ms >= c2_start_ms - 1500]
        c2_obs = c2_segs[0].start_ms if c2_segs else None
        scene_cuts = [f.timestamp_ms for f in res.frames if f.extraction_reason == "scene_change"]
        nearest_cut_err = (
            min(abs(t - c2_start_ms) for t in scene_cuts) if scene_cuts else None
        )
        av_sync_gap = abs(c2_obs - scene_cuts[0]) if (c2_obs is not None and scene_cuts) else None
        a_stream_idx = str(res.metadata.audio_stream_index)
        reported_audio_delay = (
            (res.metadata.timeline_metadata.get("streams") or {})
            .get(a_stream_idx, {})
            .get("start_time_ms")
        )
        mm.shutdown()

        print(
            json.dumps(
                {
                    "status": "EVALUATED",
                    "injected_audio_delay_ms": delay_ms,
                    "detected_audio_stream_start_ms": reported_audio_delay,
                    "speech_cluster1_onset_error_ms": abs(c1_obs - delay_ms),
                    "expected_cluster2_and_scene_cut_ms": c2_start_ms,
                    "observed_speech_cluster2_onset_ms": c2_obs,
                    "observed_scene_cut_timestamps_ms": scene_cuts,
                    "nearest_scene_cut_error_ms": nearest_cut_err,
                    "audio_video_cross_stream_delta_ms": av_sync_gap,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
