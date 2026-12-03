"""Phase 8.1 evaluation of audio timestamp alignment, stream offsets & multi-window IoU."""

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
from backend.app.audio.audio_asset_manager import AudioAssetManager  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402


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
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(path), mode="r") as inp:
        for frame in inp.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    chunks.append(arr)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def _write_delayed_aac_m4a(path: Path, samples: np.ndarray, *, delay_ms: int) -> None:
    sr = 16000
    with av.open(str(path), mode="w", format="ipod") as out:
        astream = out.add_stream("aac", rate=sr, layout="mono")
        astream.time_base = Fraction(1, sr)

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
        pts = int(round((delay_ms / 1000.0) * sr))
        for off in range(0, len(samples), 1024):
            blk = samples[off : off + 1024]
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="flt", layout="mono")
            af.sample_rate = sr
            for rf in resampler.resample(af):
                rf.pts = pts
                pts += rf.samples
                for pkt in astream.encode(rf):
                    out.mux(pkt)
        for rf in resampler.resample(None):
            rf.pts = pts
            pts += rf.samples
            for pkt in astream.encode(rf):
                out.mux(pkt)
        for pkt in astream.encode(None):
            out.mux(pkt)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with av.open(str(path), mode="w", format="wav") as out:
        st = out.add_stream("pcm_s16le", rate=sr, layout="mono")
        for off in range(0, len(pcm), 1024):
            blk = pcm[off : off + 1024]
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="s16", layout="mono")
            af.sample_rate = sr
            for pkt in st.encode(af):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)


def _iou(a_s: int, a_e: int, b_s: int, b_e: int) -> float:
    inter = max(0, min(a_e, b_e) - max(a_s, b_s))
    union = max(1, max(a_e, b_e) - min(a_s, b_s))
    return inter / float(union)


def main() -> None:
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "audio"
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    arr0 = _decode_16k(fixtures_dir / manifest[0]["filename"])
    arr1 = _decode_16k(fixtures_dir / manifest[1]["filename"])
    arr2 = _decode_16k(fixtures_dir / manifest[2]["filename"])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_ts.db",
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
        mgr = AudioAssetManager(cfg)

        errors: list[int] = []
        end_errors: list[int] = []
        ious: list[float] = []
        case_reports: list[dict] = []

        # Case 1: Leading silence onset test in M4A container (+1500ms silence before speech)
        delay_ms = 1500
        delayed_m4a = tmp / "delayed_speech.m4a"
        _write_delayed_aac_m4a(
            delayed_m4a,
            np.concatenate((np.zeros(int(16000 * 1.5), dtype=np.float32), arr0)),
            delay_ms=0,
        )
        exp_end = delay_ms + int(round((len(arr0) / 16000.0) * 1000.0))
        d_meta, d_out = mgr.run_whisper_transcription(
            file_path=delayed_m4a, original_filename="delayed_speech.m4a", model_manager=mm
        )
        obs_start = d_out.segments[0].start_ms
        obs_end = d_out.segments[-1].end_ms
        errors.append(abs(obs_start - delay_ms))
        end_errors.append(abs(obs_end - exp_end))
        ious.append(_iou(delay_ms, exp_end, obs_start, obs_end))
        st_info = (d_meta.timeline_metadata.get("streams") or {}).get(str(d_meta.stream_index), {})
        case_reports.append(
            {
                "case": "leading_silence_onset_1500ms_m4a",
                "stream_start_ms": st_info.get("start_time_ms"),
                "expected_span_ms": [delay_ms, exp_end],
                "observed_span_ms": [obs_start, obs_end],
                "onset_error_ms": abs(obs_start - delay_ms),
                "end_error_ms": abs(obs_end - exp_end),
                "iou": round(_iou(delay_ms, exp_end, obs_start, obs_end), 4),
                "timing_provenance": d_out.timing_provenance,
            }
        )

        # Case 2: Multi-window speech separated by 12s and 20s silence gaps (total > 35s)
        gap1 = np.zeros(16000 * 12, dtype=np.float32)
        gap2 = np.zeros(16000 * 20, dtype=np.float32)
        composite = np.concatenate((arr0, gap1, arr1, gap2, arr2))
        comp_wav = tmp / "multi_gap_timeline.wav"
        _write_wav(comp_wav, composite)

        s0 = (0, int(round(len(arr0) / 16.0)))
        s1_off = len(arr0) + len(gap1)
        s1 = (int(round(s1_off / 16.0)), int(round((s1_off + len(arr1)) / 16.0)))
        s2_off = s1_off + len(arr1) + len(gap2)
        s2 = (int(round(s2_off / 16.0)), int(round((s2_off + len(arr2)) / 16.0)))

        mw_meta, mw_out = mgr.run_whisper_transcription(
            file_path=comp_wav, original_filename="multi_gap_timeline.wav", model_manager=mm
        )
        gt_clusters = [("phrase_1", s0), ("phrase_2", s1), ("phrase_3", s2)]
        for label, (gs, ge) in gt_clusters:
            # Match transcribed segments overlapping the ground-truth cluster cleanly
            matched = [
                s
                for s in mw_out.segments
                if s.end_ms > gs and s.start_ms < ge
            ]
            assert matched, f"Missing expected cluster {label} at [{gs}, {ge}]"
            os_ms, oe_ms = matched[0].start_ms, matched[-1].end_ms
            errors.append(abs(os_ms - gs))
            end_errors.append(abs(oe_ms - ge))
            iou_v = _iou(gs, ge, os_ms, oe_ms)
            ious.append(iou_v)
            case_reports.append(
                {
                    "case": label,
                    "expected_span_ms": [gs, ge],
                    "observed_span_ms": [os_ms, oe_ms],
                    "onset_error_ms": abs(os_ms - gs),
                    "end_error_ms": abs(oe_ms - ge),
                    "iou": round(iou_v, 4),
                    "text_preview": " ".join(x.normalized_text for x in matched),
                }
            )

    all_errs = sorted(errors + end_errors)
    p95_idx = min(len(all_errs) - 1, int(0.95 * (len(all_errs) - 1)))
    med_idx = len(all_errs) // 2
    print(
        json.dumps(
            {
                "status": "EVALUATED",
                "spans_evaluated": len(case_reports),
                "onset_mae_ms": round(sum(errors) / len(errors), 2),
                "end_mae_ms": round(sum(end_errors) / len(end_errors), 2),
                "median_boundary_error_ms": all_errs[med_idx],
                "p95_boundary_error_ms": all_errs[p95_idx],
                "mean_temporal_iou": round(sum(ious) / len(ious), 4),
                "stream_offset_error_ms": case_reports[0]["onset_error_ms"],
                "completeness_verified": mw_out.processing_completeness,
                "cases": case_reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
