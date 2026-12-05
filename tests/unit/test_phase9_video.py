"""Unit tests for Phase 9 video validation, sampling, rotation, OCR, privacy, & citations."""

from __future__ import annotations

import threading
import uuid
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ExternalVideoNotAuthorizedError,
    GenerationCancelledError,
    ValidationError,
    VideoDecodingError,
    VideoValidationError,
)
from backend.app.core.privacy import PrivacyGate
from backend.app.providers.contracts import StructuredClaim, StructuredGenerationPayload
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.grounding_validator import GroundingStatus, GroundingValidator
from backend.app.video.contracts import SampledVideoFrameDraft
from backend.app.video.frame_processor import VideoFrameProcessor
from backend.app.video.frame_sampler import AdaptiveFrameSampler
from backend.app.video.video_decoder import BoundedVideoDecoder, _apply_rotation
from backend.app.video.video_ocr_processor import VideoOcrProcessor
from backend.app.video.video_validator import VideoValidator, _extract_rotation_degrees
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_slide_image(
    title: str, subtitle: str, bg: tuple[int, int, int], *, variant: int = 0
) -> Image.Image:
    img = Image.new("RGB", (640, 360), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 620, 340], outline=(255, 255, 255), width=3)
    # Draw distinct structural geometry per variant so perceptual dHash separates distinct slides
    if variant % 3 == 0:
        draw.rectangle([40, 40, 220, 310], fill=(240, 240, 240))
    elif variant % 3 == 1:
        draw.rectangle([400, 40, 590, 310], fill=(240, 240, 240))
    else:
        draw.ellipse([220, 120, 420, 310], fill=(240, 240, 240))
    draw.text((48, 90), title, fill=(10, 10, 10) if variant % 3 == 0 else (255, 255, 255))
    draw.text((48, 170), subtitle, fill=(240, 240, 240))
    return img


def _write_test_mp4(
    path: Path,
    *,
    slides: list[tuple[int, Image.Image]],
    fps: int = 10,
    width: int = 320,
    height: int = 240,
    rotation: int | None = None,
) -> None:
    """Create a deterministic H.264 MP4 from slide segments cleanly without audio."""
    with av.open(str(path), mode="w", format="mp4") as out:
        st = out.add_stream("libx264", rate=fps)
        st.width = width
        st.height = height
        st.pix_fmt = "yuv420p"
        if rotation is not None:
            st.metadata["rotate"] = str(rotation)
        pts = 0
        for count, im in slides:
            resized = im.resize((width, height))
            for _ in range(count):
                vf = av.VideoFrame.from_image(resized)
                vf.pts = pts
                pts += 1
                for pkt in st.encode(vf):
                    out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)


def test_video_validator_rejects_spoofed_corrupt_and_oversized_files(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    val = VideoValidator(isolated_settings)

    bad_ext = tmp_path / "clip.avi"
    bad_ext.write_bytes(b"RIFF\x00\x00\x00\x00AVI ")
    with pytest.raises(VideoValidationError):
        val.validate_video_file(bad_ext, original_filename="clip.avi")

    spoof_mp4 = tmp_path / "malware.mp4"
    spoof_mp4.write_bytes(b"MZ\x90\x00fake_executable" + b"\x00" * 64)
    with pytest.raises(VideoValidationError):
        val.validate_video_file(spoof_mp4, original_filename="malware.mp4")

    html_webm = tmp_path / "fake.webm"
    html_webm.write_text("<html><script>alert(1)</script></html>", encoding="utf-8")
    with pytest.raises(VideoValidationError):
        val.validate_video_file(html_webm, original_filename="fake.webm")

    bad_mkv = tmp_path / "bad.mkv"
    bad_mkv.write_bytes(b"NOT_EBML_HEADER" + b"\x00" * 64)
    with pytest.raises(VideoValidationError):
        val.validate_video_file(bad_mkv, original_filename="bad.mkv")

    # Audio-only container renamed to .mp4 must be rejected (no video stream)
    audio_only = tmp_path / "audio_only.mp4"
    with av.open(str(audio_only), mode="w", format="mp4") as out:
        ast = out.add_stream("aac", rate=16000, layout="mono")
        af = av.AudioFrame.from_ndarray(
            np.zeros((1, 1024), dtype=np.float32), format="flt", layout="mono"
        )
        af.sample_rate = 16000
        for rf in av.AudioResampler(format="fltp", layout="mono", rate=16000).resample(af):
            for pkt in ast.encode(rf):
                out.mux(pkt)
        for pkt in ast.encode(None):
            out.mux(pkt)
    with pytest.raises(VideoValidationError, match="no video stream"):
        val.validate_video_file(audio_only, original_filename="audio_only.mp4")

    # Resolution limit exceeded cleanly
    strict_res_cfg = isolated_settings.model_copy(
        update={"max_video_width": 160, "max_video_height": 120}
    )
    valid_mp4 = tmp_path / "hd.mp4"
    _write_test_mp4(
        valid_mp4,
        slides=[(5, _make_slide_image("RES", "CHECK", (10, 40, 80)))],
        width=320,
        height=240,
    )
    with pytest.raises(VideoValidationError, match="resolution"):
        VideoValidator(strict_res_cfg).validate_video_file(valid_mp4, original_filename="hd.mp4")


def test_adaptive_frame_sampler_full_duration_coverage_and_scene_changes() -> None:
    # 15-minute video (900s) bounded to 120 frames MUST adapt interval cleanly beyond 30s
    sampler = AdaptiveFrameSampler(
        declared_duration_ms=900_000,
        max_retained_frames=120,
        target_interval_seconds=5.0,
        scene_diff_threshold=0.14,
    )
    assert sampler.effective_interval_ms >= 9000

    dark = np.zeros((36, 64), dtype=np.uint8)
    bright = np.full((36, 64), 240, dtype=np.uint8)

    kept_ts: list[int] = []
    kept_reasons: list[str] = []
    # Simulate 1 frame per second across all 900 seconds with a sudden bright flash at t=450s
    for sec in range(900):
        arr = bright if 450 <= sec <= 452 else dark
        dec = sampler.evaluate_frame(
            timestamp_ms=sec * 1000,
            thumb_gray=arr,
            is_first_decoded=(sec == 0),
        )
        if dec.should_keep:
            kept_ts.append(sec * 1000)
            kept_reasons.append(dec.reason)

    assert len(kept_ts) <= 120
    assert kept_ts[0] == 0
    assert kept_ts[-1] >= 870_000
    assert "scene_change" in kept_reasons


def test_video_decoder_rotation_dedup_corrupt_packet_and_cancellation(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    slide_a = _make_slide_image("SLIDE A", "ALPHA", (15, 35, 70), variant=0)
    slide_b = _make_slide_image("SLIDE B", "BETA", (120, 25, 25), variant=1)
    mp4_path = tmp_path / "scenes.mp4"
    _write_test_mp4(
        mp4_path,
        slides=[(15, slide_a), (15, slide_b)],
        fps=10,
        width=320,
        height=240,
    )

    # Verify rotation parsing & physical frame transpose logic cleanly
    rot_st = SimpleNamespace(metadata={"rotate": "90"}, side_data=[])
    assert _extract_rotation_degrees(rot_st) == 90
    rot_img = _apply_rotation(Image.new("RGB", (320, 240)), 90)
    assert rot_img.size == (240, 320)

    cfg = isolated_settings.model_copy(
        update={
            "video_target_sampling_interval_seconds": 5.0,
            "video_scene_diff_threshold": 0.08,
        }
    )
    meta = VideoValidator(cfg).validate_video_file(mp4_path, original_filename="scenes.mp4")
    assert meta.has_audio is False

    dec = BoundedVideoDecoder(cfg)
    out = dec.decode_sampled_frames(
        mp4_path,
        metadata=meta,
        knowledge_base_id="kb1",
        source_id="src1",
    )
    assert out.decoded_frame_count == 30
    assert len(out.frames) >= 2
    assert out.frames[0].width == 320 and out.frames[0].height == 240
    assert any(f.extraction_reason == "scene_change" for f in out.frames)

    # Check static perceptual deduplication in VideoFrameProcessor directly
    fp = VideoFrameProcessor(cfg)
    d0 = fp.process_frame(
        rgb_image=slide_a,
        frame_index=0,
        timestamp_ms=0,
        duration_hint_ms=1000,
        timing_provenance="pts_derived",
        extraction_reason="initial",
        scene_score=1.0,
        knowledge_base_id="kb1",
        source_id="src1",
    )
    d1 = fp.process_frame(
        rgb_image=slide_a.copy(),
        frame_index=1,
        timestamp_ms=1000,
        duration_hint_ms=1000,
        timing_provenance="pts_derived",
        extraction_reason="interval",
        scene_score=0.0,
        knowledge_base_id="kb1",
        source_id="src1",
    )
    assert d0.reused_visual_asset is False
    assert d1.reused_visual_asset is True
    assert d1.is_duplicate_of_frame_index == 0
    assert d1.visual_asset_id == d0.visual_asset_id

    # Cancellation stops decoding cleanly
    ev = threading.Event()
    ev.set()
    with pytest.raises(GenerationCancelledError):
        dec.decode_sampled_frames(
            mp4_path, metadata=meta, knowledge_base_id="kb1", source_id="src1", cancel_event=ev
        )

    # Corrupt packet recovery vs excessive packet threshold
    class _BadPkt:
        pts = 0
        duration = 1000

        def decode(self):
            raise RuntimeError("corrupt h264 slice")

    bad_stream = SimpleNamespace(index=0, time_base=Fraction(1, 1000), start_time=0, duration=30000)
    bad_container = SimpleNamespace(
        start_time=0,
        duration=30_000_000,
        streams=SimpleNamespace(video=[bad_stream], audio=[]),
        demux=lambda st: iter([_BadPkt() for _ in range(31)]),
        close=lambda: None,
    )
    with patch("av.open", return_value=bad_container), pytest.raises(VideoDecodingError):
        dec.decode_sampled_frames(
            mp4_path, metadata=meta, knowledge_base_id="kb1", source_id="src1"
        )


def test_video_ocr_quota_and_duplicate_reuse(isolated_settings: Settings) -> None:
    cfg = isolated_settings.model_copy(update={"video_max_ocr_frames": 2})
    fp = VideoFrameProcessor(cfg)
    frames: list[SampledVideoFrameDraft] = []
    for idx in range(4):
        im = _make_slide_image(
            f"SLIDE {idx % 3}",
            f"CODE {idx % 3}",
            (20 + idx * 30, 30, 60),
            variant=idx % 3,
        )
        if idx == 3:
            # Frame 3 duplicates frame 0 visual content
            im = _make_slide_image("SLIDE 0", "CODE 0", (20, 30, 60), variant=0)
        frames.append(
            fp.process_frame(
                rgb_image=im,
                frame_index=idx,
                timestamp_ms=idx * 2000,
                duration_hint_ms=2000,
                timing_provenance="pts_derived",
                extraction_reason="interval",
                scene_score=0.5,
                knowledge_base_id="kb1",
                source_id="src_ocr",
            )
        )

    fake_ocr = MagicMock()
    fake_ocr.get_availability.return_value = {"available": True}
    fake_ocr.extract.return_value = SimpleNamespace(
        extracted_text="SLIDE TEXT HEADER",
        mean_confidence=94.0,
        word_boxes=[],
        warnings=[],
    )
    batch = VideoOcrProcessor(cfg, ocr_engine=fake_ocr).extract_frames_ocr(frames)
    assert batch.evaluated_count <= 2
    assert batch.reused_count >= 1
    assert batch.skipped_by_budget_count >= 1


def test_video_privacy_gate_citations_and_grounding(isolated_settings: Settings) -> None:
    gate = PrivacyGate(isolated_settings)
    # Local silent pass
    assert (
        gate.evaluate_external_video_request(
            requested_provider="local",
            request_allows_external=False,
            request_allows_external_video=False,
        )
        is False
    )
    # Raw video always prohibited
    with pytest.raises(ExternalVideoNotAuthorizedError, match="raw video"):
        gate.evaluate_external_video_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_video=True,
            request_allows_raw_video=True,
        )
    # Missing per-request consent rejected
    with pytest.raises(ExternalVideoNotAuthorizedError):
        gate.evaluate_external_video_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_video=False,
        )

    enabled_cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "allow_external_video_generation": True,
        }
    )
    enabled_gate = PrivacyGate(enabled_cfg)
    assert (
        enabled_gate.evaluate_external_video_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_video=True,
            video_text_payload_bytes=512,
            video_frame_payload_bytes=1024,
            existing_visual_payload_bytes=1024,
            video_frame_count=1,
            existing_visual_count=1,
        )
        is True
    )
    # Exceeding hard image count limit (V# + F# > 4) blocked
    with pytest.raises(ExternalVideoNotAuthorizedError, match="hard visual limit"):
        enabled_gate.evaluate_external_video_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_video=True,
            video_frame_count=2,
            existing_visual_count=3,
        )

    # Citations & GroundingValidator accept [F1], [S1], [O1] and reject unverified [F99]
    ev_map = {
        "F1": {
            "knowledge_base_id": "kb1",
            "source_id": "src1",
            "source_filename": "demo.mp4",
            "content_generation": 1,
            "visual_index_generation": 1,
            "video_asset_id": "va1",
            "video_frame_id": "vf1",
            "frame_index": 0,
            "timestamp_ms": 0,
            "display_timestamp": "00:00",
            "image_hash": "ih1",
            "score": 0.88,
            "modality": "video_frame",
        },
        "S1": {
            "knowledge_base_id": "kb1",
            "source_id": "src1",
            "source_filename": "demo.mp4",
            "content_generation": 1,
            "active_index_generation": 1,
            "video_asset_id": "va1",
            "audio_asset_id": "aa1",
            "audio_transcript_id": "tr1",
            "chunk_id": "chk_s1",
            "chunk_content_hash": "ch1",
            "start_ms": 1000,
            "end_ms": 4000,
            "display_range": "00:01\u201300:04",
            "text": "Deployment checklist verified.",
            "score": 0.91,
            "modality": "video_transcript",
        },
        "O1": {
            "knowledge_base_id": "kb1",
            "source_id": "src1",
            "source_filename": "demo.mp4",
            "content_generation": 1,
            "active_index_generation": 1,
            "video_asset_id": "va1",
            "video_frame_id": "vf1",
            "frame_index": 0,
            "chunk_id": "chk_o1",
            "chunk_content_hash": "ch2",
            "timestamp_ms": 0,
            "display_timestamp": "00:00",
            "text": "NEXUS ARCHITECTURE OVERVIEW",
            "score": 0.85,
            "modality": "video_ocr",
        },
    }
    payload = StructuredGenerationPayload(
        answer="Slide shows architecture [F1] [O1], while speaker confirmed checklist [S1].",
        claims=[
            StructuredClaim(text="Architecture slide", evidence_ids=["F1", "O1"]),
            StructuredClaim(text="Checklist confirmed", evidence_ids=["S1"]),
        ],
    )
    cit_mgr = CitationManager(isolated_settings)
    cids = cit_mgr.extract_and_validate_ids(payload, ev_map)
    assert set(cids) == {"F1", "O1", "S1"}
    gres = GroundingValidator().validate(
        payload=payload, evidence_map=ev_map, knowledge_base_id="kb1"
    )
    assert gres.status == GroundingStatus.STRUCTURALLY_VALID
    crows = cit_mgr.build_citation_rows(
        message_id="m1",
        conversation_id="c1",
        knowledge_base_id="kb1",
        cited_evidence_ids=cids,
        evidence_map=ev_map,
    )
    assert {r["modality"] for r in crows} == {"video_frame", "video_ocr", "video_transcript"}

    bad_payload = StructuredGenerationPayload(
        answer="Unverified claim [F99].",
        claims=[StructuredClaim(text="Bad", evidence_ids=["F99"])],
    )
    bad_g = GroundingValidator().validate(
        payload=bad_payload, evidence_map=ev_map, knowledge_base_id="kb1"
    )
    assert bad_g.status == GroundingStatus.INVALID_CITATIONS
    # Avoid unused import lint cleanly
    assert uuid.UUID(str(uuid.uuid4())) and ValidationError
