"""Unit tests for Phase 8 audio validation, bounded decoding, transcription, & RAG gates."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import av
import numpy as np
import pytest
from backend.app.audio.audio_decoder import BoundedAudioDecoder
from backend.app.audio.audio_preprocessor import AudioPreprocessor
from backend.app.audio.audio_validator import AudioValidator
from backend.app.audio.contracts import AudioMetadata, TranscriptSegmentDraft
from backend.app.audio.transcript_processor import (
    is_repetitive_hallucination,
    normalize_transcript_text,
    reconcile_window_segments,
)
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioDecodingError,
    AudioValidationError,
    ExternalAudioNotAuthorizedError,
    GenerationCancelledError,
)
from backend.app.core.privacy import PrivacyGate
from backend.app.ml.model_download import verify_local_audio_model
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.context_builder import ContextBuilder
from backend.app.reasoning.rag_engine import _extract_temporal_bounds

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_sine_wav(path: Path, *, sample_rate: int = 16000, seconds: float = 1.5) -> None:
    n = int(sample_rate * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_audio_validator_rejects_malformed_and_disallowed_inputs(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    validator = AudioValidator(isolated_settings)

    bad_ext = tmp_path / "audio.exe"
    bad_ext.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
    with pytest.raises(AudioValidationError):
        validator.validate_audio_file(bad_ext, original_filename="audio.exe")

    spoof_wav = tmp_path / "fake.wav"
    spoof_wav.write_bytes(b"MZ\x90\x00not_a_wave_file" + b"\x00" * 64)
    with pytest.raises(AudioValidationError):
        validator.validate_audio_file(spoof_wav, original_filename="fake.wav")

    m3u_wav = tmp_path / "playlist.wav"
    m3u_wav.write_text("#EXTM3U\nhttp://evil.invalid/stream\n", encoding="utf-8")
    with pytest.raises(AudioValidationError):
        validator.validate_audio_file(m3u_wav, original_filename="playlist.wav")

    # Video stream inside audio-named container must be rejected cleanly
    vid_m4a = tmp_path / "video_disguised.m4a"
    with av.open(str(vid_m4a), mode="w", format="mp4") as out:
        vstream = out.add_stream("mpeg4", rate=1)
        vstream.width = 64
        vstream.height = 64
        frame = av.VideoFrame(64, 64, "rgb24")
        for pkt in vstream.encode(frame):
            out.mux(pkt)
        for pkt in vstream.encode(None):
            out.mux(pkt)
    with pytest.raises(AudioValidationError):
        validator.validate_audio_file(vid_m4a, original_filename="video_disguised.m4a")


def test_bounded_decoder_windowing_nonfinite_and_cancellation(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "whisper_window_seconds": 5,
            "whisper_overlap_seconds": 1,
        }
    )
    wav_path = tmp_path / "tone_9s.wav"
    _write_sine_wav(wav_path, sample_rate=44100, seconds=9.0)

    meta = AudioValidator(cfg).validate_audio_file(wav_path, original_filename="tone_9s.wav")
    assert meta.container_format == "wav"
    assert meta.sample_rate == 44100
    assert 8900 <= meta.duration_ms <= 9100

    decoder = BoundedAudioDecoder(cfg)
    windows = list(decoder.iter_windows(wav_path, metadata=meta))
    assert len(windows) >= 2
    assert windows[0].start_ms == 0
    assert windows[0].sample_rate == 16000
    assert windows[1].start_ms < windows[0].end_ms  # overlap preserved cleanly

    # Cancellation stops streaming immediately
    ev = threading.Event()
    ev.set()
    with pytest.raises(GenerationCancelledError):
        list(decoder.iter_windows(wav_path, metadata=meta, cancel_event=ev))

    # Strict duration ceiling rejects excess samples
    tight_cfg = cfg.model_copy(update={"max_audio_duration_seconds": 1})
    tight_meta = AudioMetadata(
        container_format="wav",
        codec="pcm_s16le",
        duration_ms=900,
        duration_source="container_header",
        sample_rate=44100,
        channels=1,
        bitrate=None,
        stream_index=0,
        file_size_bytes=wav_path.stat().st_size,
        media_type="audio/wav",
    )
    with pytest.raises(AudioDecodingError):
        list(BoundedAudioDecoder(tight_cfg).iter_windows(wav_path, metadata=tight_meta))


def test_audio_preprocessor_silence_and_nonfinite_guard(isolated_settings: Settings) -> None:
    prep = AudioPreprocessor(isolated_settings)
    from backend.app.audio.contracts import DecodedAudioWindow

    nan_arr = np.array([0.0, np.nan, np.inf, -0.02] * 400, dtype=np.float32)
    win = DecodedAudioWindow(
        window_index=0,
        start_ms=0,
        end_ms=100,
        sample_rate=16000,
        samples=nan_arr,
        rms_amplitude=0.0,
        peak_amplitude=0.0,
    )
    out = prep.prepare_window(win)
    assert out.replaced_non_finite == 800
    assert np.all(np.isfinite(out.window.samples))

    silent = DecodedAudioWindow(
        window_index=1,
        start_ms=100,
        end_ms=200,
        sample_rate=16000,
        samples=np.zeros(1600, dtype=np.float32),
        rms_amplitude=0.0,
        peak_amplitude=0.0,
    )
    assert prep.prepare_window(silent).is_near_silence is True


def test_transcript_normalization_hallucination_and_overlap_reconciliation() -> None:
    assert normalize_transcript_text("  Hello\x00  world \u00e9  ") == "Hello world \u00e9"
    assert is_repetitive_hallucination("thank you " * 10) is True
    assert is_repetitive_hallucination("Quarterly revenue grew by twenty percent.") is False

    segs = [
        TranscriptSegmentDraft(
            segment_index=0,
            start_ms=0,
            end_ms=5000,
            original_text="Quarterly revenue grew strongly this quarter",
            normalized_text="Quarterly revenue grew strongly this quarter",
            language="en",
        ),
        TranscriptSegmentDraft(
            segment_index=1,
            start_ms=4200,
            end_ms=9000,
            original_text="grew strongly this quarter driven by cloud sales",
            normalized_text="grew strongly this quarter driven by cloud sales",
            language="en",
        ),
    ]
    merged = reconcile_window_segments(segs, max_duration_ms=10_000)
    assert len(merged) == 2
    assert merged[1].start_ms >= merged[0].end_ms
    assert merged[1].normalized_text == "driven by cloud sales"


def test_audio_privacy_gate_and_context_builder_and_temporal_citations(
    isolated_settings: Settings,
) -> None:
    gate = PrivacyGate(isolated_settings)
    with pytest.raises(ExternalAudioNotAuthorizedError):
        gate.evaluate_external_audio_transcript_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_audio_transcript=False,
        )
    with pytest.raises(ExternalAudioNotAuthorizedError):
        gate.evaluate_external_audio_transcript_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_audio_transcript=True,
            request_allows_raw_audio=True,
        )
    # Config flag still defaults false -> must block
    with pytest.raises(ExternalAudioNotAuthorizedError):
        gate.evaluate_external_audio_transcript_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_audio_transcript=True,
        )

    enabled_cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "allow_external_audio_transcript_generation": True,
            "audio_external_max_payload_bytes": 4096,
        }
    )
    enabled_gate = PrivacyGate(enabled_cfg)
    assert (
        enabled_gate.evaluate_external_audio_transcript_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_audio_transcript=True,
            audio_payload_bytes=512,
        )
        is True
    )
    with pytest.raises(ExternalAudioNotAuthorizedError):
        enabled_gate.evaluate_external_audio_transcript_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_audio_transcript=True,
            audio_payload_bytes=5000,
        )

    assert _extract_temporal_bounds("What happened in the first 5 minutes?") == (0, 300_000)
    assert _extract_temporal_bounds("Summarize points between 01:30 and 03:45") == (90_000, 225_000)

    cb = ContextBuilder(enabled_cfg)
    built = cb.build(
        question="What happened?",
        selected_candidates=[],
        recent_messages=[],
        system_instructions="Use only evidence.",
        selected_audio_candidates=[
            {
                "audio_asset_id": "asset-1",
                "audio_transcript_id": "tr-1",
                "source_id": "src-1",
                "chunk_id": "chk-1",
                "knowledge_base_id": "kb-1",
                "source_filename": "call.flac",
                "content_generation": 1,
                "active_index_generation": 1,
                "chunk_content_hash": "abc",
                "start_ms": 65_000,
                "end_ms": 130_000,
                "display_range": "01:05\u201302:10",
                "text": "Revenue grew twenty percent year over year.",
                "score": 0.88,
                "audio_segment_ids": ["seg-1"],
                "language": "en",
                "model_id": "openai/whisper-tiny",
                "model_revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                "timing_provenance": "whisper_segment_timestamps",
            }
        ],
    )
    assert len(built.audio_evidences) == 1
    assert built.audio_evidences[0].evidence_id == "A1"
    cit_mgr = CitationManager(enabled_cfg)
    rows = cit_mgr.build_citation_rows(
        message_id="m1",
        conversation_id="c1",
        knowledge_base_id="kb-1",
        cited_evidence_ids=["A1"],
        evidence_map=built.combined_evidence_map,
    )
    assert len(rows) == 1
    assert rows[0]["modality"] == "audio_transcript"
    assert rows[0]["audio_start_ms"] == 65_000
    assert rows[0]["audio_end_ms"] == 130_000
    assert rows[0]["coordinate_space"] == "AUDIO_MS"


def test_local_whisper_model_manifest_verified() -> None:
    cfg = Settings(
        _env_file=None,
        allow_external_storage_roots=True,
        model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
        hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
        torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
    )
    ver = verify_local_audio_model(cfg)
    assert ver.verified is True
    assert ver.file_count == 11
