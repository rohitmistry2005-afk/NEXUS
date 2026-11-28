"""Unit tests for Phase 4 local MiniLM verification, CPU TextEncoder, and QdrantLocalVectorStore."""

from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingGenerationError,
    EmbeddingModelUnavailableError,
    ResourceLimitError,
    ServiceConflictError,
    VectorStoreError,
)
from backend.app.core.model_manager import ModelManager, ModelStatus
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.ml.embedding_validator import validate_embedding_matrix, validate_single_vector
from backend.app.ml.model_download import (
    get_embedding_model_dir,
    verify_local_embedding_model,
)
from backend.app.ml.model_registry import register_default_models
from backend.app.ml.text_encoder import TextEncoder
from backend.app.vector.qdrant_store import (
    QdrantLocalVectorStore,
    deterministic_qdrant_point_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _healthy_reading() -> ResourceReading:
    return ResourceReading(
        captured_at_utc=datetime.now(UTC).isoformat(),
        cpu_percent=10.0,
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
        return _healthy_reading()


def _with_verified_local_artifacts(isolated_settings: Settings) -> Settings:
    """Point test settings at verified repo caches while keeping DB/vectors isolated."""
    return isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
        }
    )


def test_embedding_validator_rejects_corrupted_vectors() -> None:
    valid = np.ones((2, 384), dtype=np.float32)
    valid = valid / np.linalg.norm(valid, axis=1, keepdims=True)
    summary = validate_embedding_matrix(valid, expected_count=2, expected_dimension=384)
    assert summary.count == 2
    assert summary.dimension == 384

    with pytest.raises(EmbeddingGenerationError):
        validate_embedding_matrix(np.zeros((1, 384), dtype=np.float32))

    with pytest.raises(EmbeddingGenerationError):
        bad_nan = valid.copy()
        bad_nan[0, 0] = np.nan
        validate_embedding_matrix(bad_nan)

    with pytest.raises(EmbeddingGenerationError):
        validate_embedding_matrix(valid[:, :128], expected_dimension=384)

    with pytest.raises(EmbeddingGenerationError):
        validate_single_vector(valid[0] * 3.0, expected_dimension=384, require_unit_norm=True)


def test_local_model_manifest_verification_and_tamper_detection(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    # Missing model directory -> NOT_INSTALLED
    missing = verify_local_embedding_model(isolated_settings)
    assert missing.verified is False
    assert missing.status == "NOT_INSTALLED"

    # Real downloaded model directory -> VERIFIED
    real_cfg = _with_verified_local_artifacts(isolated_settings)
    ok = verify_local_embedding_model(real_cfg)
    assert ok.verified is True
    assert ok.status == "VERIFIED"
    assert ok.file_count == 9

    # Tampered model file -> checksum mismatch (UNAVAILABLE)
    cloned_model_root = tmp_path / "cloned_models"
    target_dir = get_embedding_model_dir(
        isolated_settings.model_copy(update={"model_cache_dir": cloned_model_root})
    )
    shutil.copytree(ok.model_dir, target_dir)
    (target_dir / "config.json").write_text('{"tampered": true}', encoding="utf-8")

    tampered_cfg = real_cfg.model_copy(update={"model_cache_dir": cloned_model_root})
    bad = verify_local_embedding_model(tampered_cfg)
    assert bad.verified is False
    assert bad.status == "UNAVAILABLE"

    # Manifest revision mismatch -> rejected
    manifest_file = target_dir / "manifest.json"
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_data["revision"] = "wrong-revision"
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")
    rev_bad = verify_local_embedding_model(tampered_cfg)
    assert rev_bad.verified is False


def test_real_minilm_cpu_text_encoder_refcounts_and_oom_fallback(
    isolated_settings: Settings,
) -> None:
    import torch

    assert torch.cuda.is_available() is False

    cfg = _with_verified_local_artifacts(isolated_settings)
    storage = StorageManager(cfg)
    guard = ResourceGuard(cfg, storage, probe=_FakeProbe())
    mm = ModelManager(cfg, guard, storage)
    register_default_models(mm, cfg)

    info_before = mm.get_model_info(cfg.embedding_model_name)
    assert info_before["status"] == ModelStatus.AVAILABLE.value

    encoder = TextEncoder(cfg, mm)
    texts = [
        "Neural networks learn layered representations from training examples.",
        "Deep learning models optimize weights with stochastic gradient descent.",
        "Bakers ferment sourdough bread dough inside warm stone ovens.",
    ]
    embeddings = encoder.encode_texts(texts, batch_size=2)
    assert embeddings.shape == (3, 384)
    assert embeddings.dtype == np.float32

    sim_ml = float(np.dot(embeddings[0], embeddings[1]))
    sim_bread = float(np.dot(embeddings[0], embeddings[2]))
    assert sim_ml > sim_bread + 0.15

    # Active inference protection must block concurrent unload while acquired
    entered = threading.Event()
    release = threading.Event()

    def _hold_inference() -> None:
        with mm.acquire_model(cfg.embedding_model_name):
            entered.set()
            release.wait(timeout=5.0)

    t = threading.Thread(target=_hold_inference)
    t.start()
    assert entered.wait(timeout=5.0)
    assert mm.unload_idle_models(now_monotonic=time.monotonic() + 10000.0) == []
    with pytest.raises(ServiceConflictError):
        mm.unload_model(cfg.embedding_model_name, raise_if_busy=True)
    release.set()
    t.join(timeout=5.0)

    # Adaptive batch_size=1 fallback on simulated MemoryError
    original_encode_batch = encoder._encode_batch
    calls: list[int] = []

    def _flaky_batch(bundle, batch_texts):
        calls.append(len(batch_texts))
        if len(batch_texts) > 1:
            raise MemoryError("Simulated transient OOM")
        return original_encode_batch(bundle, batch_texts)

    encoder._encode_batch = _flaky_batch  # type: ignore[method-assign]
    fallback_vecs = encoder.encode_texts(texts[:2], batch_size=2)
    assert fallback_vecs.shape == (2, 384)
    assert calls[0] == 2
    assert calls[1:] == [1, 1]

    # Empty or invalid model raises clean errors
    with pytest.raises(EmbeddingGenerationError):
        encoder.encode_query("   ")

    mm.shutdown()
    assert mm.get_model_info(cfg.embedding_model_name)["status"] == ModelStatus.UNLOADED.value

    # Missing artifacts raise EmbeddingModelUnavailableError without hitting network
    broken_storage = StorageManager(isolated_settings)
    broken_mm = ModelManager(
        isolated_settings,
        ResourceGuard(isolated_settings, broken_storage, probe=_FakeProbe()),
        broken_storage,
    )
    register_default_models(broken_mm, isolated_settings)
    broken_encoder = TextEncoder(isolated_settings, broken_mm)
    with pytest.raises(EmbeddingModelUnavailableError):
        broken_encoder.encode_texts(["offline check"])


def test_qdrant_local_store_persistence_and_policy_limits(isolated_settings: Settings) -> None:
    cfg = isolated_settings.model_copy(update={"qdrant_max_vectors_policy": 2})
    pid1 = deterministic_qdrant_point_id("v1", "src-1", 1, "chunk-1")
    pid2 = deterministic_qdrant_point_id("v1", "src-1", 1, "chunk-2")
    pid3 = deterministic_qdrant_point_id("v1", "src-1", 1, "chunk-3")
    assert pid1 == deterministic_qdrant_point_id("v1", "src-1", 1, "chunk-1")
    assert pid1 != pid2

    vec1 = np.zeros(384, dtype=np.float32)
    vec1[0] = 1.0
    vec2 = np.zeros(384, dtype=np.float32)
    vec2[1] = 1.0

    store = QdrantLocalVectorStore(cfg)
    store.upsert_points(
        [
            {
                "id": pid1,
                "vector": vec1.tolist(),
                "payload": {"source_id": "src-1", "file_type": "txt"},
            },
            {
                "id": pid2,
                "vector": vec2.tolist(),
                "payload": {"source_id": "src-1", "file_type": "md"},
            },
        ]
    )
    assert store.count_points() == 2

    # Exceeding qdrant_max_vectors_policy is blocked cleanly
    with pytest.raises(ResourceLimitError):
        store.upsert_points(
            [{"id": pid3, "vector": vec1.tolist(), "payload": {"source_id": "src-1"}}]
        )

    store.close()

    # Re-open from persistent disk path and search without re-upserting
    reopened = QdrantLocalVectorStore(cfg)
    hits = reopened.search(vec1.tolist(), limit=2, file_types=["txt"])
    assert len(hits) == 1
    assert hits[0].point_id == pid1
    assert hits[0].score > 0.99
    reopened.close()

    # Mismatched configured vector dimension fails loudly instead of silently corrupting collection
    bad_dim_cfg = cfg.model_copy(update={"embedding_dimension": 768})
    mismatched_store = QdrantLocalVectorStore(bad_dim_cfg)
    with pytest.raises(VectorStoreError):
        mismatched_store.ensure_collection()
    mismatched_store.close()
