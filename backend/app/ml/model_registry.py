"""Model registry wiring for Phase 4 local CPU embedding models."""

from __future__ import annotations

import gc
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioModelUnavailableError,
    EmbeddingModelUnavailableError,
    VisualModelUnavailableError,
)
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager, ModelSpec
from backend.app.ml.model_download import (
    get_audio_model_dir,
    get_embedding_model_dir,
    get_visual_model_dir,
    verify_local_audio_model,
    verify_local_embedding_model,
    verify_local_visual_model,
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


def build_clip_model_spec(settings: Settings) -> ModelSpec:
    """Create the ModelSpec for openai/clip-vit-base-patch32 (CPU, local-only safetensors)."""
    model_dir = get_visual_model_dir(settings)

    def _check_clip_availability(_spec: ModelSpec) -> tuple[bool, str]:
        result = verify_local_visual_model(settings)
        return result.verified, result.status

    def _load_clip(_spec: ModelSpec) -> Any:
        settings.configure_process_ml_caches()
        verification = verify_local_visual_model(settings)
        if not verification.verified:
            raise VisualModelUnavailableError(
                f"Visual model '{settings.clip_model_name}' is not installed or verified: "
                f"{verification.reason}",
                details={"status": verification.status, "model_dir": str(verification.model_dir)},
            )

        import torch
        from transformers import CLIPModel, CLIPProcessor

        torch.set_num_threads(settings.vision_torch_num_threads)
        processor = CLIPProcessor.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        model = CLIPModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        model.to("cpu")
        model.eval()
        max_pos = int(
            getattr(getattr(model.config, "text_config", None), "max_position_embeddings", 77)
        )
        proj_dim = int(getattr(model.config, "projection_dim", settings.clip_embedding_dimension))
        return {
            "processor": processor,
            "model": model,
            "model_dir": str(model_dir),
            "weights_sha256": verification.model_weights_sha256,
            "tokenizer_sha256": verification.tokenizer_sha256,
            "dimension": proj_dim,
            "max_sequence_length": max_pos,
            "device": "cpu",
        }

    def _unload_clip(instance: Any) -> None:
        if isinstance(instance, dict):
            instance.clear()
        gc.collect()

    def _warmup_clip(instance: Any) -> None:
        import torch
        from PIL import Image

        processor = instance["processor"]
        model = instance["model"]
        dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
        inputs = processor(
            text=["NEXUS visual warmup"],
            images=[dummy],
            return_tensors="pt",
            padding=True,
        )
        with torch.inference_mode():
            _ = model.get_text_features(input_ids=inputs["input_ids"])
            _ = model.get_image_features(pixel_values=inputs["pixel_values"])

    return ModelSpec(
        model_id=settings.clip_model_name,
        name="clip-vit-base-patch32",
        modality="vision_language",
        device=settings.vision_device,
        estimated_memory_mb=620.0,
        is_heavy=True,
        requires_download=False,
        is_test_double=False,
        idle_timeout_seconds=settings.model_idle_timeout_seconds,
        repo_id=settings.clip_model_id,
        revision=settings.clip_model_revision,
        dimension=settings.clip_embedding_dimension,
        max_sequence_length=settings.clip_max_sequence_length,
        artifact_path=str(model_dir),
        metadata={
            "model_version": settings.clip_model_version,
            "pooling_mode": "clip_projection",
            "normalize_embeddings": True,
            "local_files_only": True,
            "trust_remote_code": False,
        },
        loader=_load_clip,
        unloader=_unload_clip,
        availability_checker=_check_clip_availability,
        warmup_fn=_warmup_clip,
    )


def build_whisper_model_spec(settings: Settings) -> ModelSpec:
    """Create the ModelSpec for openai/whisper-tiny (CPU, local-only safetensors)."""
    model_dir = get_audio_model_dir(settings)

    def _check_audio_availability(_spec: ModelSpec) -> tuple[bool, str]:
        result = verify_local_audio_model(settings)
        return result.verified, result.status

    def _load_whisper(_spec: ModelSpec) -> Any:
        settings.configure_process_ml_caches()
        verification = verify_local_audio_model(settings)
        if not verification.verified:
            raise AudioModelUnavailableError(
                f"Audio model '{settings.whisper_model_name}' is not installed or verified: "
                f"{verification.reason}",
                details={"status": verification.status, "model_dir": str(verification.model_dir)},
            )

        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(settings.audio_torch_num_threads)
        processor = WhisperProcessor.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=False,
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        model.to("cpu")
        model.eval()
        return {
            "processor": processor,
            "model": model,
            "model_dir": str(model_dir),
            "weights_sha256": verification.model_weights_sha256,
            "tokenizer_sha256": verification.tokenizer_sha256,
            "expected_sample_rate": settings.audio_target_sample_rate,
            "device": "cpu",
            "revision": settings.whisper_model_revision,
        }

    def _unload_whisper(instance: Any) -> None:
        if isinstance(instance, dict):
            instance.clear()
        gc.collect()

    def _warmup_whisper(instance: Any) -> None:
        import numpy as np
        import torch

        processor = instance["processor"]
        model = instance["model"]
        silence = np.zeros(settings.audio_target_sample_rate, dtype=np.float32)
        feats = processor(
            silence,
            sampling_rate=settings.audio_target_sample_rate,
            return_tensors="pt",
        ).input_features
        with torch.inference_mode():
            _ = model.generate(
                feats,
                task="transcribe",
                max_new_tokens=8,
                return_timestamps=False,
            )

    return ModelSpec(
        model_id=settings.whisper_model_name,
        name="whisper-tiny",
        modality="audio_asr",
        device=settings.audio_device,
        estimated_memory_mb=240.0,
        is_heavy=True,
        requires_download=False,
        is_test_double=False,
        idle_timeout_seconds=settings.model_idle_timeout_seconds,
        repo_id=settings.whisper_model_id,
        revision=settings.whisper_model_revision,
        dimension=None,
        max_sequence_length=448,
        artifact_path=str(model_dir),
        metadata={
            "model_version": settings.whisper_model_version,
            "license": "apache-2.0",
            "expected_sample_rate": settings.audio_target_sample_rate,
            "timestamps_supported": True,
            "batch_size": settings.whisper_batch_size,
            "local_files_only": True,
            "trust_remote_code": False,
        },
        loader=_load_whisper,
        unloader=_unload_whisper,
        availability_checker=_check_audio_availability,
        warmup_fn=_warmup_whisper,
    )


def register_default_models(model_manager: ModelManager, settings: Settings) -> None:
    """Register approved NEXUS text, visual, and audio models lazily without loading weights."""
    minilm_spec = build_minilm_model_spec(settings)
    model_manager.register_model(minilm_spec, replace=True)
    clip_spec = build_clip_model_spec(settings)
    model_manager.register_model(clip_spec, replace=True)
    whisper_spec = build_whisper_model_spec(settings)
    model_manager.register_model(whisper_spec, replace=True)
