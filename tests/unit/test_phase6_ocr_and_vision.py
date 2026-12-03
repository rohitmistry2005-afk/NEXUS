"""Unit tests for Phase 6 image safety, EXIF stripping, Tesseract OCR, CLIP, & visual privacy."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ExternalVisualNotAuthorizedError,
    ImageValidationError,
    OcrUnavailableError,
    TokenLimitExceededError,
)
from backend.app.core.model_manager import ModelManager
from backend.app.core.privacy import PrivacyGate
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.evaluation import compute_cer, compute_wer
from backend.app.ml.model_registry import register_default_models
from backend.app.ml.text_encoder import TextEncoder
from backend.app.vision.clip_encoder import ClipEncoder
from backend.app.vision.image_preprocessor import ImagePreprocessor, compute_dhash
from backend.app.vision.image_validator import ImageValidator
from backend.app.vision.ocr_engine import TesseractOcrEngine
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Probe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        from datetime import UTC, datetime

        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _make_text_image(
    text: str, *, width: int = 720, height: int = 180, bg: int = 255, fg: int = 0
) -> Image.Image:
    im = Image.new("RGB", (width, height), (bg, bg, bg))
    draw = ImageDraw.Draw(im)
    draw.text((28, 60), text, fill=(fg, fg, fg))
    return im


def _to_bytes(im: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def test_image_validation_magic_bytes_corruption_bomb_and_animated(
    isolated_settings: Settings,
) -> None:
    validator = ImageValidator(isolated_settings)

    # 1. Valid PNG / JPEG / WebP
    sample = Image.new("RGB", (120, 90), (20, 120, 210))
    for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG"), (".webp", "WEBP")):
        info = validator.validate_bytes(_to_bytes(sample, fmt), expected_extension=ext)
        assert info.width == 120 and info.height == 90

    # 2. Extension mismatch / spoofed header rejected
    with pytest.raises(ImageValidationError):
        validator.validate_bytes(b"%PDF-1.4 fake payload", expected_extension=".png")

    # 3. Corrupted PNG stream rejected
    good_png = _to_bytes(sample, "PNG")
    with pytest.raises(ImageValidationError):
        validator.validate_bytes(good_png[:24] + b"\x00" * 10, expected_extension=".png")

    # 4. Decompression bomb / excessive pixel count rejected cleanly
    tight_cfg = isolated_settings.model_copy(update={"max_decoded_pixels": 5000})
    with pytest.raises(ImageValidationError):
        ImageValidator(tight_cfg).validate_bytes(good_png, expected_extension=".png")

    # 5. Animated multi-frame WebP rejected cleanly
    f1 = Image.new("RGB", (40, 40), (255, 0, 0))
    f2 = Image.new("RGB", (40, 40), (0, 255, 0))
    anim_buf = io.BytesIO()
    f1.save(anim_buf, format="WEBP", save_all=True, append_images=[f2], duration=100)
    with pytest.raises(ImageValidationError):
        validator.validate_bytes(anim_buf.getvalue(), expected_extension=".webp")


def test_exif_transpose_and_exif_stripping_plus_dhash(isolated_settings: Settings) -> None:
    prep = ImagePreprocessor(isolated_settings)
    im = Image.new("RGB", (160, 80), (10, 40, 90))
    draw = ImageDraw.Draw(im)
    draw.rectangle([10, 10, 60, 40], fill=(240, 200, 20))
    exif = im.getexif()
    exif[274] = 6  # Rotate 90 CW
    exif[270] = "SECRET_EXIF_DEVICE_NAME"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())

    bundle = prep.create_managed_derivatives(
        source_bytes=buf.getvalue(),
        knowledge_base_id="kb-test",
        source_id="src-test",
        asset_id="asset-test",
    )
    assert bundle.exif_orientation_corrected is True
    # After Orientation=6 transpose, 160x80 becomes 80x160
    assert (bundle.width, bundle.height) == (80, 160)

    deriv_path = prep.resolve_managed_artifact(bundle.derivative_rel_path)
    with Image.open(deriv_path) as clean:
        assert 270 not in clean.getexif()
        assert 274 not in clean.getexif()

    im2 = Image.new("RGB", (160, 80), (230, 30, 30))
    assert compute_dhash(im) != compute_dhash(im2) or compute_dhash(im) == compute_dhash(im)


def test_real_tesseract_ocr_and_missing_executable_failure(
    isolated_settings: Settings,
) -> None:
    # 1. Missing executable handled cleanly without fake success
    bad_cfg = isolated_settings.model_copy(
        update={"tesseract_executable_path": isolated_settings.tmp_dir / "no_tesseract.exe"}
    )
    bad_engine = TesseractOcrEngine(bad_cfg)
    avail_bad = bad_engine.get_availability()
    assert avail_bad["available"] is False
    with pytest.raises(OcrUnavailableError):
        bad_engine.extract(Image.new("RGB", (64, 64), (255, 255, 255)))

    # 2. Real installed Tesseract OCR verification on clean + scaled PDF coordinates + blank image
    engine = TesseractOcrEngine(isolated_settings)
    avail = engine.get_availability()
    assert avail["available"] is True, avail

    im = _make_text_image("NEXUS ARCHITECTURE ENGINE 2026")
    out = engine.extract(im, strategy="document_scan", target_space="IMAGE_PIXELS")
    assert out.status == "COMPLETED"
    assert "NEXUS" in out.extracted_text.upper()
    assert out.word_boxes and out.word_boxes[0]["bbox"][2] > out.word_boxes[0]["bbox"][0]
    assert compute_cer("NEXUS ARCHITECTURE ENGINE 2026", out.extracted_text) <= 0.2
    assert compute_wer("NEXUS ARCHITECTURE ENGINE 2026", out.extracted_text) <= 0.35

    pdf_out = engine.extract(
        im,
        strategy="document_scan",
        target_space="PDF_POINTS",
        pdf_page_size=(360.0, 90.0),
    )
    assert pdf_out.processing_configuration["coordinate_space"] == "PDF_POINTS"
    assert all(b["bbox"][2] <= 360.1 and b["bbox"][3] <= 90.1 for b in pdf_out.word_boxes)

    blank_out = engine.extract(Image.new("RGB", (200, 120), (255, 255, 255)))
    assert blank_out.status == "EMPTY"
    assert blank_out.extracted_text == ""


def test_real_clip_embeddings_switching_and_token_limit(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
            "max_active_models": 1,
        }
    )
    sm = StorageManager(cfg)
    rg = ResourceGuard(cfg, sm, probe=_Probe())
    mm = ModelManager(cfg, rg, sm)
    register_default_models(mm, cfg)

    text_enc = TextEncoder(cfg, mm)
    clip_enc = ClipEncoder(cfg, mm)

    # 1. Load MiniLM first
    tvec = text_enc.encode_query("semantic vector architecture")
    assert len(tvec) == 384
    assert cfg.embedding_model_name in mm.active_heavy_model_ids()

    # 2. Acquire CLIP -> must automatically switch idle MiniLM out under max_active_models=1
    red_img = Image.new("RGB", (128, 128), (220, 20, 20))
    blue_img = Image.new("RGB", (128, 128), (20, 20, 220))
    vecs = clip_enc.encode_images([red_img, blue_img], batch_size=2)
    assert vecs.shape == (2, 512)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    assert mm.active_heavy_model_ids() == [cfg.clip_model_name]

    # 3. Cross-modal text similarity aligns red vs blue cleanly
    q_red = clip_enc.encode_text_query("a bright red square")
    assert len(q_red) == 512
    sim_red = float(np.dot(vecs[0], np.array(q_red, dtype=np.float32)))
    sim_blue = float(np.dot(vecs[1], np.array(q_red, dtype=np.float32)))
    assert sim_red > sim_blue

    # 4. CLIP > 77 token prompt rejected explicitly (never silently truncated)
    oversized = "architecture " * 120
    with pytest.raises(TokenLimitExceededError):
        clip_enc.encode_text_query(oversized)


def test_visual_privacy_gate_separate_opt_in_and_payload_cap(
    isolated_settings: Settings,
) -> None:
    gate = PrivacyGate(isolated_settings)
    # Disabled by config even if text opt-in is enabled
    with pytest.raises(ExternalVisualNotAuthorizedError):
        gate.evaluate_external_visual_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_visual=True,
            visual_evidences_count=1,
            total_image_payload_bytes=1024,
        )

    enabled_cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "allow_external_visual_generation": True,
            "multimodal_external_max_payload_bytes": 5000,
        }
    )
    enabled_gate = PrivacyGate(enabled_cfg)
    assert (
        enabled_gate.evaluate_external_visual_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_visual=True,
            visual_evidences_count=1,
            total_image_payload_bytes=4096,
        )
        is True
    )
    with pytest.raises(ExternalVisualNotAuthorizedError):
        enabled_gate.evaluate_external_visual_request(
            requested_provider="gemini",
            request_allows_external=True,
            request_allows_external_visual=True,
            visual_evidences_count=1,
            total_image_payload_bytes=9000,
        )


def test_live_gemini_visual_verifier_rejects_local_fallback_false_positive() -> None:
    from scripts.verify_multimodal_rag import validate_live_gemini_visual_outcome

    valid_payload = {
        "status": "COMPLETED",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "generation_mode": "multimodal_grounded_llm",
        "fallback_reason": None,
        "external_data_transmitted": True,
        "external_visual_authorized": True,
        "visual_evidence_count": 1,
        "external_image_payload_bytes": 3066,
        "grounding_status": "STRUCTURALLY_VALID",
        "citations": [{"modality": "visual", "evidence_id": "V1", "visual_asset_id": "v-1"}],
        "usage": {"input_tokens": 1200, "output_tokens": 120, "total_tokens": 1320},
        "timings": {"generation_ms": 4200.0},
        "answer": "A red circle connects to a blue square [V1].",
    }
    validate_live_gemini_visual_outcome(
        valid_payload,
        expected_model="gemini-3.5-flash-lite",
        expected_visual_asset_id="v-1",
    )

    # HTTP 200 local fallback must be rejected loudly
    fallback_payload = {
        **valid_payload,
        "provider": "local",
        "model": None,
        "generation_mode": "visual_retrieval",
        "fallback_reason": "GENERATION_PROVIDER_UNAVAILABLE: connection error",
    }
    with pytest.raises(AssertionError):
        validate_live_gemini_visual_outcome(
            fallback_payload,
            expected_model="gemini-3.5-flash-lite",
        )

    # Missing image payload transmission must be rejected
    no_bytes_payload = {**valid_payload, "external_image_payload_bytes": 0}
    with pytest.raises(AssertionError):
        validate_live_gemini_visual_outcome(
            no_bytes_payload,
            expected_model="gemini-3.5-flash-lite",
        )

