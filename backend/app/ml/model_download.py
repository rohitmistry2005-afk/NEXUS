"""Controlled local download and SHA-256 verification for NEXUS embedding models."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import EmbeddingModelUnavailableError, ResourceLimitError
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager

logger = get_logger("ml.model_download")

REQUIRED_MINILM_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelVerificationResult:
    """Integrity verification summary for a locally materialized embedding model."""

    verified: bool
    status: str
    model_dir: Path
    manifest_path: Path
    reason: str
    file_count: int = 0
    total_size_bytes: int = 0
    model_weights_sha256: str | None = None
    tokenizer_sha256: str | None = None


def get_embedding_model_dir(settings: Settings) -> Path:
    """Return project-scoped directory for the configured embedding model."""
    return (
        settings.resolved_model_cache_dir / "embeddings" / settings.embedding_model_name
    ).resolve()


def _verify_existing_tokenizer(settings: Settings) -> Path:
    tokenizer_path = (
        settings.resolved_tokenizer_dir / settings.embedding_model_name / "tokenizer.json"
    ).resolve()
    if not tokenizer_path.is_file():
        raise EmbeddingModelUnavailableError(
            "Verified local tokenizer.json is missing; run setup/verification first.",
            details={"tokenizer_path": str(tokenizer_path)},
        )
    actual_sha = compute_file_sha256(tokenizer_path)
    if actual_sha != settings.expected_tokenizer_sha256:
        raise EmbeddingModelUnavailableError(
            "Local tokenizer.json checksum mismatch.",
            details={
                "expected_sha256": settings.expected_tokenizer_sha256,
                "actual_sha256": actual_sha,
            },
        )
    return tokenizer_path


def download_embedding_model(
    settings: Settings,
    *,
    resource_guard: ResourceGuard | None = None,
    force: bool = False,
) -> ModelVerificationResult:
    """Download approved safetensors + config files for sentence-transformers/all-MiniLM-L6-v2.

    Never invoked automatically at server startup or test time. Reuses the already-verified
    tokenizer artifact when checksum matches, downloads only pinned safetensors and minimal
    configs directly into storage/models/embeddings/<model_name>, verifies hashes, and records
    manifest.json.
    """
    settings.ensure_storage_directories()
    settings.configure_process_ml_caches()

    guard = resource_guard or ResourceGuard(settings, StorageManager(settings))
    evaluation = guard.evaluate(
        estimated_peak_storage_bytes=150 * 1024 * 1024,
        is_storage_intensive=True,
        force_refresh=True,
    )
    if not evaluation.allowed:
        raise ResourceLimitError(
            evaluation.primary_explanation,
            details={"reason_code": evaluation.primary_reason_code},
        )

    model_dir = get_embedding_model_dir(settings)
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"

    if not force and manifest_path.is_file():
        existing = verify_local_embedding_model(settings)
        if existing.verified:
            return existing

    verified_tokenizer = _verify_existing_tokenizer(settings)
    shutil.copy2(verified_tokenizer, model_dir / "tokenizer.json")

    from huggingface_hub import hf_hub_download

    repo_id = settings.embedding_model_id
    revision = settings.embedding_model_revision

    for rel_path in REQUIRED_MINILM_FILES:
        if rel_path == "tokenizer.json":
            continue
        target_path = model_dir / rel_path
        if not force and target_path.is_file() and target_path.stat().st_size > 0:
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            revision=revision,
            local_dir=str(model_dir),
        )

    # Remove transient huggingface_hub .cache directory inside model_dir to keep disk clean
    hf_meta_cache = model_dir / ".cache"
    if hf_meta_cache.exists():
        shutil.rmtree(hf_meta_cache, ignore_errors=True)

    # Build authoritative manifest with SHA-256 of every required file
    files_manifest: dict[str, dict[str, Any]] = {}
    total_size = 0
    for rel_path in REQUIRED_MINILM_FILES:
        file_path = model_dir / rel_path
        if not file_path.is_file():
            raise EmbeddingModelUnavailableError(
                f"Downloaded embedding model is missing required file '{rel_path}'.",
                details={"model_dir": str(model_dir)},
            )
        size_bytes = file_path.stat().st_size
        total_size += size_bytes
        files_manifest[rel_path] = {
            "size_bytes": size_bytes,
            "sha256": compute_file_sha256(file_path),
        }

    manifest_payload = {
        "model_id": settings.embedding_model_name,
        "repo_id": repo_id,
        "revision": revision,
        "model_version": settings.embedding_model_version,
        "modality": "text",
        "device": "cpu",
        "dimension": settings.embedding_dimension,
        "max_sequence_length": settings.embedding_max_sequence_length,
        "pooling_mode": "mean",
        "normalize_embeddings": True,
        "use_safetensors": True,
        "tokenizer_sha256": files_manifest["tokenizer.json"]["sha256"],
        "weights_sha256": files_manifest["model.safetensors"]["sha256"],
        "total_size_bytes": total_size,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "verification_status": "VERIFIED",
        "files": files_manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return verify_local_embedding_model(settings)


def verify_local_embedding_model(settings: Settings) -> ModelVerificationResult:
    """Verify local model files exist, match manifest SHA-256, and use safetensors."""
    model_dir = get_embedding_model_dir(settings)
    manifest_path = model_dir / "manifest.json"
    if not model_dir.is_dir() or not manifest_path.is_file():
        return ModelVerificationResult(
            verified=False,
            status="NOT_INSTALLED",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Embedding model directory or manifest.json is not present.",
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason=f"Manifest JSON unreadable: {exc}",
        )

    if manifest.get("revision") != settings.embedding_model_revision:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Manifest revision does not match configured embedding_model_revision.",
        )

    files = manifest.get("files") or {}
    if not isinstance(files, dict) or not files:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Manifest contains no verified file entries.",
        )

    total_size = 0
    for rel_path in REQUIRED_MINILM_FILES:
        entry = files.get(rel_path)
        file_path = model_dir / rel_path
        if not entry or not file_path.is_file():
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Missing required model file '{rel_path}'.",
            )
        actual_size = file_path.stat().st_size
        actual_sha = compute_file_sha256(file_path)
        if actual_size != entry.get("size_bytes") or actual_sha != entry.get("sha256"):
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Checksum or size mismatch for '{rel_path}'.",
            )
        if rel_path == "tokenizer.json" and actual_sha != settings.expected_tokenizer_sha256:
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason="Model tokenizer.json SHA-256 differs from expected_tokenizer_sha256.",
            )
        total_size += actual_size

    try:
        sb_cfg = json.loads((model_dir / "sentence_bert_config.json").read_text(encoding="utf-8"))
        configured_seq = int(sb_cfg.get("max_seq_length", 0))
        if configured_seq > 0 and settings.embedding_max_sequence_length > configured_seq:
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=(
                    f"Configured max sequence length ({settings.embedding_max_sequence_length}) "
                    f"exceeds sentence_bert_config.json max_seq_length ({configured_seq})."
                ),
            )
    except Exception as exc:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason=f"sentence_bert_config.json validation failed: {exc}",
        )

    return ModelVerificationResult(
        verified=True,
        status="VERIFIED",
        model_dir=model_dir,
        manifest_path=manifest_path,
        reason="All model files and manifest SHA-256 checksums verified.",
        file_count=len(REQUIRED_MINILM_FILES),
        total_size_bytes=total_size,
        model_weights_sha256=manifest.get("weights_sha256"),
        tokenizer_sha256=manifest.get("tokenizer_sha256"),
    )


REQUIRED_CLIP_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def get_visual_model_dir(settings: Settings) -> Path:
    """Return project-scoped directory for the configured visual CLIP model."""
    return (settings.resolved_model_cache_dir / "vision" / settings.clip_model_name).resolve()


def download_visual_model(
    settings: Settings,
    *,
    resource_guard: ResourceGuard | None = None,
    force: bool = False,
) -> ModelVerificationResult:
    """Download pinned safetensors + config files for openai/clip-vit-base-patch32."""
    settings.ensure_storage_directories()
    settings.configure_process_ml_caches()

    guard = resource_guard or ResourceGuard(settings, StorageManager(settings))
    evaluation = guard.evaluate(
        estimated_peak_storage_bytes=700 * 1024 * 1024,
        is_storage_intensive=True,
        is_optional_download=True,
        force_refresh=True,
    )
    if not evaluation.allowed:
        raise ResourceLimitError(
            evaluation.primary_explanation,
            details={"reason_code": evaluation.primary_reason_code},
        )

    model_dir = get_visual_model_dir(settings)
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"

    if not force and manifest_path.is_file():
        existing = verify_local_visual_model(settings)
        if existing.verified:
            return existing

    from huggingface_hub import hf_hub_download

    repo_id = settings.clip_model_id
    revision = settings.clip_model_revision

    for rel_path in REQUIRED_CLIP_FILES:
        target_path = model_dir / rel_path
        if not force and target_path.is_file() and target_path.stat().st_size > 0:
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            revision=revision,
            local_dir=str(model_dir),
        )

    hf_meta_cache = model_dir / ".cache"
    if hf_meta_cache.exists():
        shutil.rmtree(hf_meta_cache, ignore_errors=True)

    files_manifest: dict[str, dict[str, Any]] = {}
    total_size = 0
    for rel_path in REQUIRED_CLIP_FILES:
        file_path = model_dir / rel_path
        if not file_path.is_file():
            raise EmbeddingModelUnavailableError(
                f"Downloaded visual model is missing required file '{rel_path}'.",
                details={"model_dir": str(model_dir)},
            )
        size_bytes = file_path.stat().st_size
        total_size += size_bytes
        files_manifest[rel_path] = {
            "size_bytes": size_bytes,
            "sha256": compute_file_sha256(file_path),
        }

    manifest_payload = {
        "model_id": settings.clip_model_name,
        "repo_id": repo_id,
        "revision": revision,
        "model_version": settings.clip_model_version,
        "modality": "vision_language",
        "device": "cpu",
        "projection_dim": settings.clip_embedding_dimension,
        "max_position_embeddings": settings.clip_max_sequence_length,
        "use_safetensors": True,
        "tokenizer_sha256": files_manifest["tokenizer.json"]["sha256"],
        "weights_sha256": files_manifest["model.safetensors"]["sha256"],
        "total_size_bytes": total_size,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "verification_status": "VERIFIED",
        "files": files_manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return verify_local_visual_model(settings)


def verify_local_visual_model(settings: Settings) -> ModelVerificationResult:
    """Verify local CLIP model files exist, match manifest SHA-256, and use safetensors."""
    model_dir = get_visual_model_dir(settings)
    manifest_path = model_dir / "manifest.json"
    if not model_dir.is_dir() or not manifest_path.is_file():
        return ModelVerificationResult(
            verified=False,
            status="NOT_INSTALLED",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Visual CLIP model directory or manifest.json is not present.",
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason=f"Visual manifest JSON unreadable: {exc}",
        )

    if manifest.get("revision") != settings.clip_model_revision:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Visual manifest revision does not match configured clip_model_revision.",
        )

    files = manifest.get("files") or {}
    if not isinstance(files, dict) or not files:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Visual manifest contains no verified file entries.",
        )

    total_size = 0
    for rel_path in REQUIRED_CLIP_FILES:
        entry = files.get(rel_path)
        file_path = model_dir / rel_path
        if not entry or not file_path.is_file():
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Missing required visual model file '{rel_path}'.",
            )
        actual_size = file_path.stat().st_size
        actual_sha = compute_file_sha256(file_path)
        if actual_size != entry.get("size_bytes") or actual_sha != entry.get("sha256"):
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Checksum or size mismatch for visual file '{rel_path}'.",
            )
        total_size += actual_size

    return ModelVerificationResult(
        verified=True,
        status="VERIFIED",
        model_dir=model_dir,
        manifest_path=manifest_path,
        reason="All visual CLIP files and manifest SHA-256 checksums verified.",
        file_count=len(REQUIRED_CLIP_FILES),
        total_size_bytes=total_size,
        model_weights_sha256=manifest.get("weights_sha256"),
        tokenizer_sha256=manifest.get("tokenizer_sha256"),
    )


REQUIRED_WHISPER_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
)


def get_audio_model_dir(settings: Settings) -> Path:
    """Return project-scoped directory for the configured Whisper Tiny model."""
    return (
        settings.resolved_model_cache_dir / "audio" / settings.whisper_model_name
    ).resolve()


def download_audio_model(
    settings: Settings,
    *,
    resource_guard: ResourceGuard | None = None,
    force: bool = False,
) -> ModelVerificationResult:
    """Download pinned safetensors + config files for openai/whisper-tiny."""
    settings.ensure_storage_directories()
    settings.configure_process_ml_caches()

    guard = resource_guard or ResourceGuard(settings, StorageManager(settings))
    evaluation = guard.evaluate(
        estimated_peak_storage_bytes=200 * 1024 * 1024,
        is_storage_intensive=True,
        is_optional_download=True,
        force_refresh=True,
    )
    if not evaluation.allowed:
        raise ResourceLimitError(
            evaluation.primary_explanation,
            details={"reason_code": evaluation.primary_reason_code},
        )

    model_dir = get_audio_model_dir(settings)
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"

    if not force and manifest_path.is_file():
        existing = verify_local_audio_model(settings)
        if existing.verified:
            return existing

    from huggingface_hub import hf_hub_download

    repo_id = settings.whisper_model_id
    revision = settings.whisper_model_revision

    for rel_path in REQUIRED_WHISPER_FILES:
        target_path = model_dir / rel_path
        if not force and target_path.is_file() and target_path.stat().st_size > 0:
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            revision=revision,
            local_dir=str(model_dir),
        )

    hf_meta_cache = model_dir / ".cache"
    if hf_meta_cache.exists():
        shutil.rmtree(hf_meta_cache, ignore_errors=True)

    files_manifest: dict[str, dict[str, Any]] = {}
    total_size = 0
    for rel_path in REQUIRED_WHISPER_FILES:
        file_path = model_dir / rel_path
        if not file_path.is_file():
            raise EmbeddingModelUnavailableError(
                f"Downloaded audio model is missing required file '{rel_path}'.",
                details={"model_dir": str(model_dir)},
            )
        size_bytes = file_path.stat().st_size
        total_size += size_bytes
        files_manifest[rel_path] = {
            "size_bytes": size_bytes,
            "sha256": compute_file_sha256(file_path),
        }

    manifest_payload = {
        "model_id": settings.whisper_model_name,
        "repo_id": repo_id,
        "revision": revision,
        "model_version": settings.whisper_model_version,
        "license": "apache-2.0",
        "modality": "audio_asr",
        "device": "cpu",
        "expected_sample_rate": settings.audio_target_sample_rate,
        "max_window_seconds": settings.whisper_window_seconds,
        "use_safetensors": True,
        "timestamps_supported": True,
        "tokenizer_sha256": files_manifest["tokenizer.json"]["sha256"],
        "weights_sha256": files_manifest["model.safetensors"]["sha256"],
        "total_size_bytes": total_size,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "verification_status": "VERIFIED",
        "files": files_manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return verify_local_audio_model(settings)


def verify_local_audio_model(settings: Settings) -> ModelVerificationResult:
    """Verify local Whisper Tiny model files exist, match manifest SHA-256, & use safetensors."""
    model_dir = get_audio_model_dir(settings)
    manifest_path = model_dir / "manifest.json"
    if not model_dir.is_dir() or not manifest_path.is_file():
        return ModelVerificationResult(
            verified=False,
            status="NOT_INSTALLED",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Audio Whisper Tiny model directory or manifest.json is not present.",
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason=f"Audio manifest JSON unreadable: {exc}",
        )

    if manifest.get("revision") != settings.whisper_model_revision:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Audio manifest revision does not match configured whisper_model_revision.",
        )

    files = manifest.get("files") or {}
    if not isinstance(files, dict) or not files:
        return ModelVerificationResult(
            verified=False,
            status="UNAVAILABLE",
            model_dir=model_dir,
            manifest_path=manifest_path,
            reason="Audio manifest contains no verified file entries.",
        )

    total_size = 0
    for rel_path in REQUIRED_WHISPER_FILES:
        entry = files.get(rel_path)
        file_path = model_dir / rel_path
        if not entry or not file_path.is_file():
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Missing required audio model file '{rel_path}'.",
            )
        actual_size = file_path.stat().st_size
        actual_sha = compute_file_sha256(file_path)
        if actual_size != entry.get("size_bytes") or actual_sha != entry.get("sha256"):
            return ModelVerificationResult(
                verified=False,
                status="UNAVAILABLE",
                model_dir=model_dir,
                manifest_path=manifest_path,
                reason=f"Checksum or size mismatch for audio file '{rel_path}'.",
            )
        total_size += actual_size

    return ModelVerificationResult(
        verified=True,
        status="VERIFIED",
        model_dir=model_dir,
        manifest_path=manifest_path,
        reason="All audio Whisper Tiny files and manifest SHA-256 checksums verified.",
        file_count=len(REQUIRED_WHISPER_FILES),
        total_size_bytes=total_size,
        model_weights_sha256=manifest.get("weights_sha256"),
        tokenizer_sha256=manifest.get("tokenizer_sha256"),
    )
