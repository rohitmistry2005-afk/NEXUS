"""Real Phase 8 evaluation: Whisper Tiny WER, CER, RTF, timestamp accuracy, & silence guard."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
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

_WORD_RE = re.compile(r"[a-z0-9']+")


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


def _normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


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


def _write_audio_file(
    samples: np.ndarray, out_path: Path, fmt: str, codec: str, sr: int = 16000
) -> None:
    target_sr = 48000 if codec == "libopus" else sr
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with av.open(str(out_path), mode="w", format=fmt) as out:
        stream = out.add_stream(codec, rate=target_sr, layout="mono")
        enc_fmt = stream.codec_context.format.name if stream.codec_context.format else "fltp"
        resampler = av.AudioResampler(format=enc_fmt, layout="mono", rate=target_sr)
        chunk = 1024
        pts = 0
        for off in range(0, len(pcm), chunk):
            blk = pcm[off : off + chunk]
            in_frame = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="s16", layout="mono")
            in_frame.sample_rate = sr
            for rf in resampler.resample(in_frame):
                rf.pts = pts
                pts += rf.samples
                for pkt in stream.encode(rf):
                    out.mux(pkt)
        for rf in resampler.resample(None):
            rf.pts = pts
            pts += rf.samples
            for pkt in stream.encode(rf):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)


def _transcode(src: Path, dst: Path, fmt: str, codec: str, sr: int = 16000) -> None:
    arr = _decode_16k(src)
    _write_audio_file(arr, dst, fmt, codec, sr=sr)


def main() -> None:
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "audio"
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_asr.db",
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

        cases: list[dict] = []
        total_word_err = 0
        total_ref_words = 0
        total_char_err = 0
        total_ref_chars = 0
        cold_rtf = None
        warm_rtfs: list[float] = []

        # 1. Core David & Zira English speech clips (.flac)
        for idx, item in enumerate(manifest):
            path = fixtures_dir / item["filename"]
            t0 = time.perf_counter()
            meta, tr_out = mgr.run_whisper_transcription(
                file_path=path, original_filename=path.name, model_manager=mm
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hyp = " ".join(s.normalized_text for s in tr_out.segments)
            ref = item["reference_text"]
            rw = _normalize_words(ref)
            hw = _normalize_words(hyp)
            we = _levenshtein(rw, hw)
            ce = _levenshtein(" ".join(rw), " ".join(hw))
            wer = we / max(1, len(rw))
            cer = ce / max(1, len(" ".join(rw)))
            rtf = (elapsed_ms / max(1, meta.duration_ms))
            if idx == 0:
                cold_rtf = rtf
            else:
                warm_rtfs.append(rtf)
            total_word_err += we
            total_ref_words += len(rw)
            total_char_err += ce
            total_ref_chars += len(" ".join(rw))
            cases.append(
                {
                    "case": item["filename"],
                    "format": "flac",
                    "duration_ms": meta.duration_ms,
                    "segments": len(tr_out.segments),
                    "language": tr_out.detected_language,
                    "wer": round(wer, 4),
                    "cer": round(cer, 4),
                    "rtf": round(rtf, 4),
                    "hypothesis": hyp,
                }
            )

        # 2. Multi-format decode & ASR parity (.wav, .ogg, .m4a, plus .mp3 if libmp3lame installed)
        base_item = manifest[0]
        base_src = fixtures_dir / base_item["filename"]
        multi_specs = [
            ("parity.wav", "wav", "pcm_s16le"),
            ("parity.ogg", "ogg", "libopus"),
            ("parity.m4a", "ipod", "aac"),
            ("parity.mp3", "mp3", "libmp3lame"),
        ]

        for fname, fmt, codec in multi_specs:
            p = tmp / fname
            if not p.exists():
                _transcode(base_src, p, fmt, codec)
            t0 = time.perf_counter()
            meta, tr_out = mgr.run_whisper_transcription(
                file_path=p, original_filename=fname, model_manager=mm
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hyp = " ".join(s.normalized_text for s in tr_out.segments)
            rw = _normalize_words(base_item["reference_text"])
            hw = _normalize_words(hyp)
            we = _levenshtein(rw, hw)
            ce = _levenshtein(" ".join(rw), " ".join(hw))
            rtf = elapsed_ms / max(1, meta.duration_ms)
            warm_rtfs.append(rtf)
            total_word_err += we
            total_ref_words += len(rw)
            total_char_err += ce
            total_ref_chars += len(" ".join(rw))
            cases.append(
                {
                    "case": fname,
                    "format": meta.container_format,
                    "duration_ms": meta.duration_ms,
                    "segments": len(tr_out.segments),
                    "wer": round(we / max(1, len(rw)), 4),
                    "cer": round(ce / max(1, len(" ".join(rw))), 4),
                    "rtf": round(rtf, 4),
                }
            )

        # 3. Multi-window concatenated speech clip (with 25s silence separation -> Window 1 offset)
        arr1 = _decode_16k(fixtures_dir / manifest[0]["filename"])
        arr2 = _decode_16k(fixtures_dir / manifest[1]["filename"])
        gap_samples = int(26.0 * 16000)
        combined = np.concatenate((arr1, np.zeros(gap_samples, dtype=np.float32), arr2))
        expected_second_onset_ms = int(round(((len(arr1) + gap_samples) / 16000.0) * 1000.0))
        expected_second_end_ms = int(round((len(combined) / 16000.0) * 1000.0))
        multi_win_wav = tmp / "multi_window.wav"
        _write_audio_file(combined, multi_win_wav, "wav", "pcm_s16le")
        t0 = time.perf_counter()
        mw_meta, mw_out = mgr.run_whisper_transcription(
            file_path=multi_win_wav, original_filename="multi_window.wav", model_manager=mm
        )
        mw_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        warm_rtfs.append(mw_elapsed_ms / max(1, mw_meta.duration_ms))

        late_segs = [s for s in mw_out.segments if s.start_ms >= 25_000]
        onset_mae_ms = (
            abs(late_segs[0].start_ms - expected_second_onset_ms) if late_segs else None
        )
        end_mae_ms = abs(late_segs[-1].end_ms - expected_second_end_ms) if late_segs else None

        # 4. Pure silence clip -> hallucination/no-speech check
        silent_wav = tmp / "silence_4s.wav"
        _write_audio_file(np.zeros(16000 * 4, dtype=np.float32), silent_wav, "wav", "pcm_s16le")
        sil_meta, sil_out = mgr.run_whisper_transcription(
            file_path=silent_wav, original_filename="silence_4s.wav", model_manager=mm
        )

        # 5. Moderate SNR speech check (SNR ~15dB Gaussian noise)
        rng = np.random.default_rng(42)
        sig_rms = float(np.sqrt(np.mean(np.square(arr1))))
        noise = rng.normal(0.0, sig_rms / (10.0 ** (15.0 / 20.0)), size=len(arr1)).astype(
            np.float32
        )
        noisy_wav = tmp / "noisy_15db.wav"
        _write_audio_file(arr1 + noise, noisy_wav, "wav", "pcm_s16le")
        ns_meta, ns_out = mgr.run_whisper_transcription(
            file_path=noisy_wav, original_filename="noisy_15db.wav", model_manager=mm
        )
        ns_hyp = " ".join(s.normalized_text for s in ns_out.segments)
        ns_rw = _normalize_words(manifest[0]["reference_text"])
        ns_hw = _normalize_words(ns_hyp)
        ns_wer = _levenshtein(ns_rw, ns_hw) / max(1, len(ns_rw))

        # 6. Phase 8.1: Low-volume (-16 dB) speech normalization robustness check
        low_vol_wav = tmp / "low_volume.wav"
        _write_audio_file((arr1 * 0.16).astype(np.float32), low_vol_wav, "wav", "pcm_s16le")
        lv_meta, lv_out = mgr.run_whisper_transcription(
            file_path=low_vol_wav, original_filename="low_volume.wav", model_manager=mm
        )
        lv_hyp = " ".join(s.normalized_text for s in lv_out.segments)
        lv_hw = _normalize_words(lv_hyp)
        lv_wer = _levenshtein(ns_rw, lv_hw) / max(1, len(ns_rw))

        # 7. Phase 8.1: Non-overlap repeated speech preservation across separate spans
        repeat_wav = tmp / "genuine_repeat.wav"
        repeat_gap = np.zeros(16000 * 12, dtype=np.float32)
        _write_audio_file(
            np.concatenate((arr1, repeat_gap, arr1)),
            repeat_wav,
            "wav",
            "pcm_s16le",
        )
        rep_meta, rep_out = mgr.run_whisper_transcription(
            file_path=repeat_wav, original_filename="genuine_repeat.wav", model_manager=mm
        )
        rep_hyp = " ".join(s.normalized_text for s in rep_out.segments)
        rep_rw = ns_rw + ns_rw
        rep_hw = _normalize_words(rep_hyp)
        rep_wer = _levenshtein(rep_rw, rep_hw) / max(1, len(rep_rw))

    print(
        json.dumps(
            {
                "status": "EVALUATED",
                "total_speech_clips_evaluated": len(cases),
                "languages_evaluated": sorted({c["language"] for c in cases if c.get("language")}),
                "non_english_status": "NOT_EVALUATED_OFFLINE_ENGLISH_SAPI_FIXTURES_ONLY",
                "aggregate_wer": round(total_word_err / max(1, total_ref_words), 4),
                "aggregate_cer": round(total_char_err / max(1, total_ref_chars), 4),
                "cold_rtf": round(cold_rtf or 0.0, 4),
                "mean_warm_rtf": round(sum(warm_rtfs) / max(1, len(warm_rtfs)), 4),
                "multi_window": {
                    "duration_ms": mw_meta.duration_ms,
                    "segments": len(mw_out.segments),
                    "expected_window2_onset_ms": expected_second_onset_ms,
                    "observed_window2_onset_ms": late_segs[0].start_ms if late_segs else None,
                    "onset_mae_ms": onset_mae_ms,
                    "end_mae_ms": end_mae_ms,
                },
                "silence_no_speech_status": sil_out.status,
                "silence_hallucinated_segments": len(sil_out.segments),
                "noisy_15db_wer": round(ns_wer, 4),
                "low_volume_wer": round(lv_wer, 4),
                "genuine_repeat_preservation": {
                    "segments": len(rep_out.segments),
                    "wer": round(rep_wer, 4),
                },
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
