"""Unit tests for Phase 4.1 exact token checks, unified admission, and warmup lifecycle."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import ConcurrencyLimitError, TokenLimitExceededError
from backend.app.core.model_manager import ModelManager, ModelStatus
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.ml.model_registry import register_default_models
from backend.app.ml.text_encoder import TextEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]


def _healthy() -> ResourceReading:
    return ResourceReading(
        captured_at_utc=datetime.now(UTC).isoformat(),
        cpu_percent=12.0,
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        ram_used_percent=50.0,
        c_drive_free_gb=30.0,
        project_drive_free_gb=30.0,
        project_storage_gb=0.5,
        reserved_storage_gb=0.0,
        same_volume_as_c_drive=True,
    )


class _FakeProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return _healthy()


def _with_verified_artifacts(isolated_settings: Settings) -> Settings:
    return isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
        }
    )


def test_exact_token_boundary_validation_and_no_silent_truncation(
    isolated_settings: Settings,
) -> None:
    cfg = _with_verified_artifacts(isolated_settings)
    storage = StorageManager(cfg)
    guard = ResourceGuard(cfg, storage, probe=_FakeProbe())
    mm = ModelManager(cfg, guard, storage)
    register_default_models(mm, cfg)
    encoder = TextEncoder(cfg, mm)

    # Construct texts landing at 254, 256, and 257 tokens (including [CLS] and [SEP])
    base_words = ["nexus"] * 254  # 1 wordpiece token each
    text_256 = " ".join(base_words)
    assert encoder.count_tokens_with_special_tokens(text_256) == 256

    text_255 = " ".join(base_words[:253])
    assert encoder.count_tokens_with_special_tokens(text_255) == 255

    text_257 = " ".join(["nexus"] * 255)
    assert encoder.count_tokens_with_special_tokens(text_257) == 257

    # Both 255 and 256 fit cleanly without truncation
    vecs = encoder.encode_texts([text_255, text_256])
    assert vecs.shape == (2, 384)

    # 257 tokens MUST raise TokenLimitExceededError instead of silently truncating
    with pytest.raises(TokenLimitExceededError) as exc_info:
        encoder.encode_query(text_257)
    assert exc_info.value.http_status == 422
    assert exc_info.value.details["token_count"] == 257
    assert exc_info.value.details["max_sequence_length"] == 256

    # Contextual prefix exceeding 256 is also rejected cleanly
    with pytest.raises(TokenLimitExceededError):
        encoder.validate_contextual_prefix("Document context heading:", text_256)

    mm.shutdown()


def test_unified_inference_admission_and_warmup_lifecycle(isolated_settings: Settings) -> None:
    cfg = _with_verified_artifacts(
        isolated_settings.model_copy(update={"inference_admission_timeout_seconds": 0.25})
    )
    storage = StorageManager(cfg)
    guard = ResourceGuard(cfg, storage, probe=_FakeProbe())
    mm = ModelManager(cfg, guard, storage)
    register_default_models(mm, cfg)

    # Initial state before warmup -> AVAILABLE, not ready
    pre = mm.get_model_info(cfg.embedding_model_name)
    assert pre["status"] == ModelStatus.AVAILABLE.value
    assert pre["model_ready"] is False
    assert pre["warmed_up"] is False

    # Warmup loads + initializes model cleanly and releases slot afterwards
    warmed = mm.warmup_model(cfg.embedding_model_name)
    assert warmed["status"] == ModelStatus.LOADED.value
    assert warmed["readiness_state"] == "READY"
    assert warmed["model_ready"] is True
    assert warmed["warmed_up"] is True
    assert warmed["last_warmup_ms"] is not None
    assert guard.active_heavy_worker_count == 0

    # Nested re-entry inside existing heavy owner succeeds without deadlock;
    # external caller waits cleanly and is blocked cleanly if slot stays held.
    guard.acquire_heavy_worker_slot("worker-1")
    prev = guard.bind_thread_owner("worker-1")
    try:
        with mm.acquire_model(cfg.embedding_model_name) as bundle:
            assert bundle["dimension"] == 384
    finally:
        guard.bind_thread_owner(prev)

    # Competing thread sees ConcurrencyLimitError when worker-1 exceeds wait timeout
    errors: list[Exception] = []

    def _competing_search() -> None:
        try:
            with mm.acquire_model(cfg.embedding_model_name):
                pass
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=_competing_search)
    t.start()
    t.join(timeout=3.0)
    assert len(errors) == 1
    assert isinstance(errors[0], ConcurrencyLimitError)

    guard.release_heavy_worker_slot("worker-1")
    time.sleep(0.02)
    with mm.acquire_model(cfg.embedding_model_name) as bundle:
        assert bundle["device"] == "cpu"

    mm.shutdown()
