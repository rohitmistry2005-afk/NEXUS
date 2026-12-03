"""Phase 8.1 Audio Intelligence Reliability & Temporal Synchronization Hardening tests."""

from __future__ import annotations

import time
import uuid
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from backend.app.audio.audio_decoder import BoundedAudioDecoder
from backend.app.audio.audio_validator import AudioValidator
from backend.app.audio.contracts import AudioMetadata, TranscriptSegmentDraft
from backend.app.audio.transcript_processor import reconcile_window_segments
from backend.app.audio.whisper_engine import WhisperTranscriptionEngine
from backend.app.core.config import Settings
from backend.app.core.exceptions import AudioDecodingError, ValidationError
from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.conversation import Conversation
from backend.app.database.models.embedding_model import (
    EmbeddingModel,
    SourceIndexState,
    VectorReference,
)
from backend.app.database.models.generation_run import GenerationRun
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.message import Message
from backend.app.database.models.source import Source
from backend.app.database.session import DatabaseManager
from backend.app.media.contracts import TimestampProvenance
from backend.app.media.timeline import CanonicalMediaTimeline, exact_pts_to_ms
from backend.app.providers.contracts import GenerationResponse
from backend.app.providers.registry import GenerationProviderRegistry
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.services.generation_manager import GenerationManager
from backend.app.services.search_service import SearchService

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_delayed_aac_mp4(
    path: Path,
    *,
    sample_rate: int = 16000,
    delay_ms: int = 1200,
    audio_seconds: float = 2.0,
) -> None:
    """Mux an MP4 where video starts at 0ms and audio starts cleanly at +delay_ms."""
    with av.open(str(path), mode="w", format="mp4") as out:
        vstream = out.add_stream("mpeg4", rate=10)
        vstream.width = 64
        vstream.height = 64
        vstream.pix_fmt = "yuv420p"
        astream = out.add_stream("aac", rate=sample_rate, layout="mono")
        astream.time_base = Fraction(1, sample_rate)

        total_vframes = int((delay_ms / 1000.0 + audio_seconds) * 10)
        for idx in range(total_vframes):
            vf = av.VideoFrame(64, 64, "rgb24")
            vf.pts = idx
            for pkt in vstream.encode(vf):
                out.mux(pkt)
        for pkt in vstream.encode(None):
            out.mux(pkt)

        n_samples = int(sample_rate * audio_seconds)
        t = np.linspace(0.0, audio_seconds, n_samples, endpoint=False)
        pcm = (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
        pts = int(round((delay_ms / 1000.0) * sample_rate))
        chunk = 1024
        for off in range(0, len(pcm), chunk):
            blk = pcm[off : off + chunk]
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="flt", layout="mono")
            af.sample_rate = sample_rate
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


def _write_plain_wav(path: Path, *, sample_rate: int = 16000, seconds: float = 5.0) -> None:
    n = int(sample_rate * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    with av.open(str(path), mode="w", format="wav") as out:
        st = out.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
        i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
        chunk = 1024
        for off in range(0, len(i16), chunk):
            blk = i16[off : off + chunk]
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="s16", layout="mono")
            af.sample_rate = sample_rate
            for pkt in st.encode(af):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)


def test_canonical_timeline_origin_and_nonzero_stream_delay(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    # 1. Shared large container offset (MPEG-TS 100s baseline) normalizes to 0ms origin
    fake_container = SimpleNamespace(
        start_time=None,
        duration=5_000_000,
        streams=SimpleNamespace(
            video=[
                SimpleNamespace(
                    index=0,
                    time_base=Fraction(1, 90000),
                    start_time=9_000_000,
                    duration=450_000,
                )
            ],
            audio=[
                SimpleNamespace(
                    index=1,
                    time_base=Fraction(1, 90000),
                    start_time=9_045_000,
                    duration=450_000,
                )
            ],
        ),
    )
    tl = CanonicalMediaTimeline.from_av_container(fake_container)
    assert tl.container_origin_ms == 100_000
    assert tl.streams[0].start_time_ms == 0
    assert tl.streams[1].start_time_ms == 500
    v_ms, v_prov = tl.pts_to_source_ms(0, 9_090_000)
    a_ms, a_prov = tl.pts_to_source_ms(1, 9_090_000)
    assert v_ms == 1000 and a_ms == 1000
    assert v_prov == TimestampProvenance.PTS_DERIVED
    assert a_prov == TimestampProvenance.PTS_DERIVED

    # 2. Missing PTS triggers explicit sample_estimated provenance cleanly
    est_ms, est_prov = tl.pts_to_source_ms(1, None, fallback_sample_ms=250)
    assert est_ms == 750
    assert est_prov == TimestampProvenance.SAMPLE_ESTIMATED

    # 3. Exact Fraction PTS conversion preserves precision without float drift
    assert exact_pts_to_ms(44100, Fraction(1, 44100)) == 1000

    # 4. Real delayed audio stream in MP4 decodes with start_ms reflecting stream offset (>0ms)
    mp4_path = tmp_path / "delayed_audio.mp4"
    _write_delayed_aac_mp4(mp4_path, delay_ms=1200, audio_seconds=2.0)
    decoder = BoundedAudioDecoder(isolated_settings)
    meta = AudioMetadata(
        container_format="mp4",
        codec="aac",
        duration_ms=3200,
        duration_source="container_header",
        sample_rate=16000,
        channels=1,
        bitrate=None,
        stream_index=1,
        file_size_bytes=mp4_path.stat().st_size,
        media_type="audio/mp4",
    )
    windows = list(decoder.iter_windows(mp4_path, metadata=meta))
    assert len(windows) >= 1
    assert 900 <= windows[0].start_ms <= 1450
    assert decoder.last_decode_stats.stream_start_ms >= 900


def test_corrupt_packet_telemetry_gap_detection_and_partial_transcription(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_plain_wav(wav_path, seconds=2.0)
    meta = AudioValidator(isolated_settings).validate_audio_file(
        wav_path, original_filename="sample.wav"
    )

    class _CorruptPacket:
        def __init__(self, pts: int | None, *, fail: bool = False, arr: np.ndarray | None = None):
            self.pts = pts
            self.duration = 400
            self._fail = fail
            self._arr = arr

        def decode(self):
            if self._fail:
                raise RuntimeError("corrupt bitstream frame")
            af = av.AudioFrame.from_ndarray(
                self._arr.reshape(1, -1), format="flt", layout="mono"
            )
            af.sample_rate = 16000
            af.pts = self.pts
            return [af]

    chunk = np.full(16000, 0.1, dtype=np.float32)
    fake_stream = SimpleNamespace(
        index=0, time_base=Fraction(1, 16000), start_time=0, duration=64000
    )
    fake_pkts = [
        _CorruptPacket(0, fail=False, arr=chunk),
        _CorruptPacket(16000, fail=True),
        _CorruptPacket(16400, fail=True),
        # +1200ms forward jump from last decoded end
        _CorruptPacket(36000, fail=False, arr=chunk),
        # non-monotonic backward PTS jump
        _CorruptPacket(20000, fail=False, arr=chunk),
    ]
    fake_container = SimpleNamespace(
        start_time=0,
        duration=4_000_000,
        streams=SimpleNamespace(audio=[fake_stream], video=[]),
        demux=lambda st: iter(fake_pkts),
        close=lambda: None,
    )

    decoder = BoundedAudioDecoder(isolated_settings)
    with patch("av.open", return_value=fake_container):
        wins = list(decoder.iter_windows(wav_path, metadata=meta))

    assert len(wins) >= 1
    assert decoder.last_decode_stats.corrupted_packet_count == 2
    assert decoder.last_decode_stats.estimated_lost_ms == 50
    assert len(decoder.last_decode_stats.missing_ranges) == 2
    reasons = [d["reason"] for d in decoder.last_decode_stats.discontinuities]
    assert "pts_timeline_gap" in reasons
    assert "backward_pts_jump" in reasons

    # Verify > 25 corrupted packets fails loudly cleanly
    too_many = [_CorruptPacket(i * 400, fail=True) for i in range(26)]
    bad_container = SimpleNamespace(
        start_time=0,
        duration=1_000_000,
        streams=SimpleNamespace(audio=[fake_stream], video=[]),
        demux=lambda st: iter(too_many),
        close=lambda: None,
    )
    with patch("av.open", return_value=bad_container), pytest.raises(AudioDecodingError):
        list(decoder.iter_windows(wav_path, metadata=meta))


def test_whisper_engine_marks_partial_on_packet_loss_and_sample_estimated_provenance(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    wav_path = tmp_path / "partial.wav"
    _write_plain_wav(wav_path, seconds=2.0)
    meta = AudioValidator(isolated_settings).validate_audio_file(
        wav_path, original_filename="partial.wav"
    )

    fake_mm = MagicMock()
    proc = MagicMock()
    proc.return_value = SimpleNamespace(input_features="feats")
    proc.tokenizer.decode.side_effect = ["<|en|><|0.00|>partial check<|1.50|>", "partial check"]
    proc.tokenizer.convert_tokens_to_ids.return_value = 99999
    model = MagicMock()
    model.generate.return_value = [[1, 2, 3]]
    fake_mm.acquire_model.return_value.__enter__.return_value = {"processor": proc, "model": model}

    engine = WhisperTranscriptionEngine(settings=isolated_settings, model_manager=fake_mm)
    # Simulate 2 dropped packets + sample_estimated provenance
    from backend.app.audio.contracts import DecodedAudioWindow

    win = DecodedAudioWindow(
        window_index=0,
        start_ms=0,
        end_ms=2000,
        sample_rate=16000,
        samples=np.full(32000, 0.1, dtype=np.float32),
        rms_amplitude=0.1,
        peak_amplitude=0.1,
        overlap_prefix_ms=0,
        timing_provenance=TimestampProvenance.SAMPLE_ESTIMATED.value,
        corrupt_packets_in_window=2,
        estimated_lost_ms=50,
    )
    engine._decoder.iter_windows = lambda *a, **kw: iter([win])  # type: ignore[method-assign]
    engine._decoder.last_decode_stats = SimpleNamespace(
        decoded_sample_count=32000,
        decoded_duration_ms=2000,
        stream_start_ms=0,
        container_origin_ms=0,
        timing_provenance=TimestampProvenance.SAMPLE_ESTIMATED.value,
        corrupted_packet_count=2,
        estimated_lost_ms=50,
        window_count=1,
        missing_ranges=[{"start_ms": 500, "end_ms": 550, "estimated_lost_ms": 50}],
        discontinuities=[],
        warnings=["Dropped 2 corrupted audio packet(s)."],
    )

    out = engine.transcribe_file(wav_path, metadata=meta)
    assert out.processing_completeness == "PARTIAL"
    assert out.status == "PARTIALLY_TRANSCRIBED"
    assert out.corrupted_packet_count == 2
    assert out.estimated_lost_ms == 50
    assert out.timing_provenance == TimestampProvenance.SAMPLE_ESTIMATED.value
    assert len(out.segments) == 1
    assert out.segments[0].timing_metadata["timing_provenance"] == "whisper_sample_estimated"


def test_active_decode_timer_pauses_during_yield_and_zero_overlap_only_tail_windows(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "whisper_window_seconds": 5,
            "whisper_overlap_seconds": 2,
        }
    )
    wav_path = tmp_path / "matrix_6s.wav"
    _write_plain_wav(wav_path, seconds=6.0)
    meta = AudioValidator(cfg).validate_audio_file(wav_path, original_filename="matrix_6s.wav")

    # Sleep 0.25s between consumer iterations while active decode limit is 0.40s
    decoder = BoundedAudioDecoder(cfg)
    seen = []
    for w in decoder.iter_windows(wav_path, metadata=meta, timeout_seconds=0.40):
        seen.append(w)
        time.sleep(0.25)
    assert len(seen) >= 2

    # Overall deadline SHOULD trip if cumulative elapsed exceeds overall_timeout_seconds
    with pytest.raises(AudioDecodingError, match="Overall audio job exceeded deadline"):
        for _ in decoder.iter_windows(wav_path, metadata=meta, overall_timeout_seconds=0.12):
            time.sleep(0.20)

    # Exact-boundary matrix: never emit an overlap-only tail window!
    for dur_s in (5.0, 6.0, 8.0, 8.5, 9.0, 11.0):
        p = tmp_path / f"dur_{dur_s}.wav"
        _write_plain_wav(p, seconds=dur_s)
        m = AudioValidator(cfg).validate_audio_file(p, original_filename=p.name)
        wins = list(decoder.iter_windows(p, metadata=m))
        assert len(wins) >= 1
        for idx, w in enumerate(wins):
            actual_dur_ms = len(w.samples) * 1000 / w.sample_rate
            if idx > 0:
                assert actual_dur_ms > w.overlap_prefix_ms


def test_overlap_scoped_deduplication_preserves_genuine_repeats() -> None:
    # Genuine repeated non-overlap phrase MUST be preserved even across adjacent windows
    seg0 = TranscriptSegmentDraft(
        segment_index=0,
        start_ms=1000,
        end_ms=2500,
        original_text="Alpha checkpoint confirmed.",
        normalized_text="Alpha checkpoint confirmed.",
        language="en",
        timing_metadata={"window_index": 0, "window_start_ms": 0, "overlap_prefix_ms": 0},
    )
    # Far outside window 1 overlap prefix (28000..30000ms); genuine repeated spoken phrase at 35s
    seg1_genuine_repeat = TranscriptSegmentDraft(
        segment_index=1,
        start_ms=35000,
        end_ms=36500,
        original_text="Alpha checkpoint confirmed.",
        normalized_text="Alpha checkpoint confirmed.",
        language="en",
        timing_metadata={"window_index": 1, "window_start_ms": 28000, "overlap_prefix_ms": 2000},
    )
    # Cross-window duplicate INSIDE the [28000, 30000] overlap zone
    seg2_overlap_prefix = TranscriptSegmentDraft(
        segment_index=2,
        start_ms=28200,
        end_ms=29500,
        original_text="bridge closed now",
        normalized_text="bridge closed now",
        language="en",
        timing_metadata={"window_index": 0, "window_start_ms": 0, "overlap_prefix_ms": 0},
    )
    seg3_overlap_echo = TranscriptSegmentDraft(
        segment_index=3,
        start_ms=28300,
        end_ms=32000,
        original_text="bridge closed now dispatch team",
        normalized_text="bridge closed now dispatch team",
        language="en",
        timing_metadata={"window_index": 1, "window_start_ms": 28000, "overlap_prefix_ms": 2000},
    )

    reconciled = reconcile_window_segments(
        [seg0, seg1_genuine_repeat, seg2_overlap_prefix, seg3_overlap_echo],
        max_duration_ms=40000,
    )
    texts = [s.normalized_text for s in reconciled]
    assert texts.count("Alpha checkpoint confirmed.") == 2
    assert reconciled[-1].normalized_text == "dispatch team"


def test_audio_search_temporal_filter_modes_and_history_privacy_boundary(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "allow_external_generation": True,
            "allow_external_audio_transcript_generation": False,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
        }
    )
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(cfg)
    try:
        with db.session_scope() as session:
            kb = KnowledgeBase(id="kb1", name="Audio Hardening KB")
            src = Source(
                id="src1",
                knowledge_base_id="kb1",
                original_filename="briefing.wav",
                stored_filename="briefing.wav",
                relative_storage_path="uploads/kb1/src1/briefing.wav",
                media_type="audio/wav",
                file_extension=".wav",
                file_size_bytes=1234,
                content_hash="h1",
                status="READY",
                content_generation=1,
            )
            em = EmbeddingModel(
                id="em1",
                model_name=cfg.embedding_model_name,
                repo_id="sentence-transformers/all-MiniLM-L6-v2",
                revision=cfg.embedding_model_revision,
                model_version=cfg.embedding_model_version,
                modality="text",
                dimension=384,
                max_sequence_length=256,
                status="ACTIVE",
            )
            idx_state = SourceIndexState(
                source_id="src1",
                knowledge_base_id="kb1",
                embedding_model_id="em1",
                collection_name=cfg.qdrant_collection_name,
                active_content_generation=1,
                last_indexed_chunk_count=1,
                index_status="INDEXED",
            )
            asset = AudioAsset(
                id="aa1",
                knowledge_base_id="kb1",
                source_id="src1",
                content_generation=1,
                original_storage_reference="uploads/kb1/src1/briefing.wav",
                original_file_hash="ah1",
                container_format="wav",
                codec="pcm_s16le",
                source_sample_rate=16000,
                source_channels=1,
                media_type="audio/wav",
                duration_ms=10000,
                stream_start_ms=0,
                container_origin_ms=0,
                timing_provenance="pts_derived",
                processing_status="READY",
            )
            tr = AudioTranscript(
                id="at1",
                audio_asset_id="aa1",
                knowledge_base_id="kb1",
                source_id="src1",
                content_generation=1,
                model_id="openai/whisper-tiny",
                model_revision="rev",
                transcription_config_hash="cfghash",
                segment_count=1,
                processed_duration_ms=10000,
                processing_completeness="COMPLETE",
                declared_duration_ms=10000,
                decoded_duration_ms=10000,
                decoded_sample_count=160000,
                corrupted_packet_count=0,
                estimated_lost_ms=0,
                silence_window_count=0,
                coverage_metadata_json={"missing_ranges": [], "timeline_discontinuities": []},
                transcript_hash="trhash",
                status="COMPLETED",
            )
            seg = AudioSegment(
                id="seg1",
                transcript_id="at1",
                audio_asset_id="aa1",
                knowledge_base_id="kb1",
                source_id="src1",
                content_generation=1,
                segment_index=0,
                start_ms=1000,
                end_ms=6000,
                original_text="checkpoint bridge schedule",
                normalized_text="checkpoint bridge schedule",
                language="en",
                timing_provenance="whisper_pts_derived",
            )
            chk = Chunk(
                id="chk1",
                source_id="src1",
                knowledge_base_id="kb1",
                content_generation=1,
                sequence_index=0,
                text="checkpoint bridge schedule",
                token_count=4,
                tokenizer_identifier="minilm",
                tokenizer_version="1",
                chunking_strategy="audio",
                chunking_version="1",
                normalized_start_offset=0,
                normalized_end_offset=26,
                content_hash="chkh1",
                audio_asset_id="aa1",
                audio_transcript_id="at1",
                audio_start_ms=1000,
                audio_end_ms=6000,
            )
            vref = VectorReference(
                chunk_id="chk1",
                source_id="src1",
                knowledge_base_id="kb1",
                content_generation=1,
                embedding_model_id="em1",
                collection_name=cfg.qdrant_collection_name,
                qdrant_point_id="pt1",
                chunk_content_hash="chkh1",
                model_version=cfg.embedding_model_version,
                dimension=384,
                index_status="PUBLISHED",
            )
            conv = Conversation(id="conv1", knowledge_base_id="kb1", title="Audio Priv Test")
            u1 = Message(
                id="u1",
                conversation_id="conv1",
                role="user",
                content="What was said?",
                sequence_index=1,
                status="COMPLETED",
            )
            a1 = Message(
                id="a1",
                conversation_id="conv1",
                role="assistant",
                content="The speaker said SECRET_AUDIO_KEY_42.",
                sequence_index=2,
                status="COMPLETED",
                provider="local",
            )
            r1 = GenerationRun(
                id="r1",
                conversation_id="conv1",
                request_id=str(uuid.uuid4()),
                user_message_id="u1",
                assistant_message_id="a1",
                provider="local",
                generation_mode="extractive",
                prompt_template_version="v1",
                status="COMPLETED",
                audio_evidence_count=1,
            )
            session.add_all([kb, src, em])
            session.flush()
            session.add_all([idx_state, asset, conv])
            session.flush()
            session.add_all([tr, chk])
            session.flush()
            session.add_all([seg, vref, u1, a1])
            session.flush()
            session.add(r1)

        fake_encoder = MagicMock()
        fake_encoder.encode_query.return_value = [0.1] * 384
        fake_vs = MagicMock()
        fake_vs.collection_name = "nexus_text_v1"
        hit_obj = SimpleNamespace(
            point_id="pt1",
            score=0.92,
            payload={
                "record_type": "audio_transcript",
                "modality": "audio_transcript",
                "chunk_id": "chk1",
                "source_id": "src1",
                "knowledge_base_id": "kb1",
                "content_generation": 1,
                "chunk_content_hash": "chkh1",
                "audio_asset_id": "aa1",
                "audio_transcript_id": "at1",
                "audio_segment_id": "seg1",
                "start_ms": 1000,
                "end_ms": 6000,
                "language": "en",
                "source_filename": "briefing.wav",
            },
        )
        fake_vs.search.side_effect = (
            lambda *a, offset=0, **kw: [hit_obj] if offset == 0 else []
        )
        svc = AudioSearchService(
            settings=cfg, db=db, text_encoder=fake_encoder, vector_store=fake_vs
        )

        # Overlap mode keeps [1000, 6000] when querying [4000, 8000]
        res_overlap = svc.search(
            query="bridge",
            knowledge_base_id="kb1",
            start_ms_gte=4000,
            end_ms_lte=8000,
            temporal_filter_mode="overlap",
        )
        assert len(res_overlap["results"]) == 1
        assert res_overlap["results"][0]["processing_completeness"] == "COMPLETE"

        # Contained mode excludes [1000, 6000] for [4000, 8000], keeps it for [0, 7000]
        res_contained_miss = svc.search(
            query="bridge",
            knowledge_base_id="kb1",
            start_ms_gte=4000,
            end_ms_lte=8000,
            temporal_filter_mode="contained",
        )
        assert len(res_contained_miss["results"]) == 0

        res_contained_hit = svc.search(
            query="bridge",
            knowledge_base_id="kb1",
            start_ms_gte=0,
            end_ms_lte=7000,
            temporal_filter_mode="contained",
        )
        assert len(res_contained_hit["results"]) == 1

        # Excessively wide temporal span rejected cleanly
        with pytest.raises(ValidationError, match="temporal query span"):
            svc.search(
                query="bridge",
                knowledge_base_id="kb1",
                start_ms_gte=0,
                end_ms_lte=(cfg.max_audio_duration_seconds * 1000) + 5000,
            )

        # Verify conversation history privacy redaction without external audio opt-in
        captured_history: list[list[dict[str, str]]] = []
        fake_provider = MagicMock()
        fake_provider.is_external = True

        def _capture_gen(req, **kwargs):
            captured_history.append(list(req.conversation_history))
            return GenerationResponse(
                provider="gemini",
                model="gemini-mock",
                text="Safe plain answer.",
                finish_reason="stop",
                attempts_made=1,
            )

        fake_provider.generate.side_effect = _capture_gen
        fake_provider.provider_id = "gemini"
        reg = GenerationProviderRegistry(cfg)
        reg.register(fake_provider)

        # Make plain text hit available so gemini turn proceeds while audio history must be redacted
        plain_vs = MagicMock()
        plain_vs.search.return_value = []
        plain_search = SearchService(
            settings=cfg, db=db, text_encoder=fake_encoder, vector_store=plain_vs
        )
        plain_search.retrieve_for_rag = MagicMock(
            return_value={
                "total_results": 1,
                "filtered_stale_or_orphaned": 0,
                "results": [
                    {
                        "chunk_id": "chk1",
                        "source_id": "src1",
                        "knowledge_base_id": "kb1",
                        "source_filename": "notes.txt",
                        "text": "General non-audio text overview.",
                        "score": 0.9,
                        "content_generation": 1,
                        "chunk_content_hash": "chkh1",
                        "index_generation": 1,
                    }
                ],
            }
        )
        # Verify _build_privacy_safe_history redacts prior audio turn without external opt-in
        gm = GenerationManager(
            settings=cfg,
            db=db,
            search_service=plain_search,
            text_encoder=fake_encoder,
            provider_registry=reg,
            audio_search_service=svc,
        )
        with db.session_scope() as session:
            rows = gm._msg_repo.list_recent_completed(session, conversation_id="conv1", max_turns=6)
            safe_hist = gm._build_privacy_safe_history(
                session=session,
                conversation_id="conv1",
                recent_rows=rows,
                requested_provider="gemini",
                allow_external_visual=False,
                allow_external_structured=False,
                allow_external_audio=False,
            )
            assert any(
                "omitted because external transmission was not authorized" in m["content"]
                for m in safe_hist
            )
            assert not any("SECRET_AUDIO_KEY_42" in m["content"] for m in safe_hist)
    finally:
        db.dispose()
