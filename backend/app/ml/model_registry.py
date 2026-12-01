"""Model registry wiring for Phase 4 local CPU embedding models."""

from __future__ import annotations

import gc
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import EmbeddingModelUnavailableError
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager, ModelSpec
from backend.app.ml.model_download import (
    get_embedding_model_dir,
    verify_local_embedding_model,
)

logger = get_logger("ml.model_registry")


def build_minilm_model_spec(settings: Settings) -> ModelSpec:
    """Create the ModelSpec for sentence-transformers/all-MiniLM-L6-v2 (CPU, local-only)."""
    model_dir = get_embedding_model_dir(settings)

    def _check_availability(_spec: ModelSpec) -> tuple[bool, str]:
        result = verify_local_embedding_model(settings)
        return result.verified, result.status

    def _load_minilm(_spec: ModelSpec) -> Any:
        settings.configure_process_ml_caches()
        verification = verify_local_embedding_model(settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"Embedding model '{settings.embedding_model_name}' is not installed or verified: "
                f"{verification.reason}",
                details={"status": verification.status, "model_dir": str(verification.model_dir)},
            )

        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(settings.embedding_torch_num_threads)
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        model = AutoModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        model.to("cpu")
        model.eval()
        return {
            "tokenizer": tokenizer,
            "model": model,
            "model_dir": str(model_dir),
            "weights_sha256": verification.model_weights_sha256,
            "tokenizer_sha256": verification.tokenizer_sha256,
            "dimension": settings.embedding_dimension,
            "max_sequence_length": settings.embedding_max_sequence_length,
            "device": "cpu",
        }

    def _unload_minilm(instance: Any) -> None:
        if isinstance(instance, dict):
            instance.clear()
        gc.collect()

    def _warmup_minilm(instance: Any) -> None:
        import torch

        tokenizer = instance["tokenizer"]
        model = instance["model"]
        encoded = tokenizer(
            ["NEXUS embedding warmup pass"],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        with torch.inference_mode():
            _ = model(**encoded)

    return ModelSpec(
        model_id=settings.embedding_model_name,
        name="all-MiniLM-L6-v2",
        modality="text",
        device=settings.default_model_device,
        estimated_memory_mb=180.0,
        is_heavy=True,
        requires_download=False,
        is_test_double=False,
        idle_timeout_seconds=settings.model_idle_timeout_seconds,
        repo_id=settings.embedding_model_id,
        revision=settings.embedding_model_revision,
        dimension=settings.embedding_dimension,
        max_sequence_length=settings.embedding_max_sequence_length,
        artifact_path=str(model_dir),
        metadata={
            "model_version": settings.embedding_model_version,
            "pooling_mode": "mean",
            "normalize_embeddings": True,
            "local_files_only": True,
            "trust_remote_code": False,
        },
        loader=_load_minilm,
        unloader=_unload_minilm,
        availability_checker=_check_availability,
        warmup_fn=_warmup_minilm,
    )


def register_default_models(model_manager: ModelManager, settings: Settings) -> None:
    """Register approved NEXUS Phase 4 models lazily without downloading or loading weights."""
    spec = build_minilm_model_spec(settings)
    model_manager.register_model(spec, replace=True)
