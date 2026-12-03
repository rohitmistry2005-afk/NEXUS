"""Phase 8 CPU performance benchmark: decode, Whisper cold/warm, model swap, search, & RSS."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import av
import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.audio.audio_asset_manager import AudioAssetManager  # noqa: E402
from backend.app.audio.audio_decoder import BoundedAudioDecoder  # noqa: E402
from backend.app.audio.audio_validator import AudioValidator  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.ml.text_encoder import TextEncoder  # noqa: E402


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
    parts: list[np.ndarray] = []
    with av.open(str(path), mode="r") as inp:
        for frame in inp.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    parts.append(arr)
    return np.concatenate(parts)


def _make_speech_length_wav(speech: np.ndarray, total_seconds: int, dst: Path) -> None:
    target_n = 16000 * total_seconds
    repeats = (target_n // len(speech)) + 1
    arr = np.tile(speech, repeats)[:target_n]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with av.open(str(dst), mode="w", format="wav") as out:
        s = out.add_stream("pcm_s16le", rate=16000, layout="mono")
        for off in range(0, len(pcm), 1024):
            blk = pcm[off : off + 1024]
            f = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="s16", layout="mono")
            f.sample_rate = 16000
            f.pts = off
            for pkt in s.encode(f):
                out.mux(pkt)
        for pkt in s.encode(None):
            out.mux(pkt)


def main() -> None:
    proc = psutil.Process(os.getpid())
    clip = REPO_ROOT / "tests" / "fixtures" / "audio" / "briefing_david.flac"
    base_speech = _decode_16k(clip)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "bench.db",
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
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        validator = AudioValidator(cfg)
        decoder = BoundedAudioDecoder(cfg)
        sm = StorageManager(cfg)
        guard = ResourceGuard(cfg, sm, probe=_HealthyProbe())
        mm = ModelManager(cfg, guard, sm)
        register_default_models(mm, cfg)
        mgr = AudioAssetManager(cfg)
        enc = TextEncoder(cfg, mm)

        decode_timings: dict[str, dict] = {}
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)
        for sec in (10, 30, 60):
            wpath = tmp / f"speech_{sec}s.wav"
            _make_speech_length_wav(base_speech, sec, wpath)
            t0 = time.perf_counter()
            meta = validator.validate_audio_file(wpath, original_filename=wpath.name)
            wins = list(decoder.iter_windows(wpath, metadata=meta))
            dec_ms = (time.perf_counter() - t0) * 1000.0
            decode_timings[f"{sec}s"] = {
                "decode_resample_ms": round(dec_ms, 2),
                "windows": len(wins),
                "duration_ms": meta.duration_ms,
            }
            peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

        # Cold Whisper run (10s)
        w10 = tmp / "speech_10s.wav"
        validator.validate_audio_file(w10, original_filename=w10.name)
        t0 = time.perf_counter()
        _m_c, tr_cold = mgr.run_whisper_transcription(
            file_path=w10, original_filename=w10.name, model_manager=mm
        )
        cold_ms = (time.perf_counter() - t0) * 1000.0
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

        # Warm Whisper run (10s)
        t0 = time.perf_counter()
        _m_w, tr_warm = mgr.run_whisper_transcription(
            file_path=w10, original_filename=w10.name, model_manager=mm
        )
        warm_ms = (time.perf_counter() - t0) * 1000.0

        # Multi-window 60s Whisper run
        w60 = tmp / "speech_60s.wav"
        t0 = time.perf_counter()
        _m_60, tr_60 = mgr.run_whisper_transcription(
            file_path=w60, original_filename=w60.name, model_manager=mm
        )
        win60_ms = (time.perf_counter() - t0) * 1000.0
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

        # Switch Whisper -> MiniLM -> Whisper
        t0 = time.perf_counter()
        enc.encode_query("quarterly cloud revenue")
        switch_to_minilm_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        mgr.run_whisper_transcription(file_path=w10, original_filename=w10.name, model_manager=mm)
        switch_to_whisper_ms = (time.perf_counter() - t0) * 1000.0
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    real_settings = Settings()
    snap = StorageManager(real_settings).get_snapshot(force_refresh=True).to_dict()
    print(
        json.dumps(
            {
                "status": "BENCHMARKED",
                "decode_and_resample": decode_timings,
                "whisper_cold_10s_ms": round(cold_ms, 2),
                "whisper_warm_10s_ms": round(warm_ms, 2),
                "whisper_60s_multiwindow_ms": round(win60_ms, 2),
                "whisper_60s_rtf": round(win60_ms / 60000.0, 4),
                "whisper_60s_segments": len(tr_60.segments),
                "model_switch_whisper_to_minilm_ms": round(switch_to_minilm_ms, 2),
                "model_switch_minilm_to_whisper_ms": round(switch_to_whisper_ms, 2),
                "peak_process_rss_mb": round(peak_rss_mb, 2),
                "project_total_bytes": snap["project_total_bytes"],
                "project_total_gb": snap["project_total_gb"],
                "project_ceiling_gb": 3.0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
