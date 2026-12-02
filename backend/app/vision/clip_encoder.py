"""CPU-only local CLIP ViT-B/32 visual and cross-modal text encoder (512-d L2 normalized)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingGenerationError,
    JobCancellationError,
    TokenLimitExceededError,
)
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager
from backend.app.ml.embedding_validator import validate_embedding_matrix, validate_single_vector

logger = get_logger("vision.clip_encoder")

PREPROCESSING_VERSION = "clip-vit-b32-v1"


def _extract_tensor_output(output: Any) -> Any:
    """Handle both tensor returns and ModelOutput containers cleanly across Transformers 5.x."""
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    return output


class ClipEncoder:
    """Thread-safe CPU encoder for 512-d CLIP image and shared text-space embeddings."""

    def __init__(self, settings: Settings, model_manager: ModelManager) -> None:
        self._settings = settings
        self._model_manager = model_manager

    @property
    def model_id(self) -> str:
        return self._settings.clip_model_name

    @property
    def model_version(self) -> str:
        return self._settings.clip_model_version

    @property
    def dimension(self) -> int:
        return self._settings.clip_embedding_dimension

    @property
    def max_sequence_length(self) -> int:
        return self._settings.clip_max_sequence_length

    @property
    def preprocessing_version(self) -> str:
        return PREPROCESSING_VERSION

    @staticmethod
    def _l2_normalize_matrix(raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not np.all(np.isfinite(arr)):
            raise EmbeddingGenerationError("CLIP encoder produced non-finite values.")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise EmbeddingGenerationError("CLIP encoder produced zero-norm vector.")
        return (arr / norms).astype(np.float32)

    def encode_images(
        self,
        images: list[Image.Image],
        *,
        batch_size: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Encode RGB Pillow images into L2-normalized 512-d float32 vectors in bounded batches."""
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)

        effective_bs = max(
            self._settings.clip_min_batch_size,
            min(batch_size or self._settings.clip_batch_size, 8),
        )
        import torch

        with self._model_manager.acquire_model(self.model_id) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]
            expected_dim = int(bundle.get("dimension") or self.dimension)

            batches: list[np.ndarray] = []
            idx = 0
            cur_bs = effective_bs
            while idx < len(images):
                if cancel_check is not None and cancel_check():
                    raise JobCancellationError("CLIP image encoding cancelled between batches.")
                sub = [im.convert("RGB") for im in images[idx : idx + cur_bs]]
                try:
                    inputs = processor(images=sub, return_tensors="pt")
                    with torch.inference_mode():
                        raw_out = model.get_image_features(pixel_values=inputs["pixel_values"])
                        tensor = _extract_tensor_output(raw_out)
                    normed = self._l2_normalize_matrix(tensor.detach().cpu().numpy())
                    validate_embedding_matrix(normed, expected_dimension=expected_dim)
                    batches.append(normed)
                    idx += len(sub)
                except MemoryError:
                    if cur_bs <= self._settings.clip_min_batch_size:
                        raise
                    cur_bs = self._settings.clip_min_batch_size
                    logger.warning("CLIP OOM/MemoryError on CPU; falling back to batch_size=1.")

            return np.vstack(batches).astype(np.float32)

    def encode_query_image(self, image: Image.Image) -> list[float]:
        mat = self.encode_images([image], batch_size=1)
        vec = mat[0].tolist()
        validate_single_vector(vec, expected_dimension=self.dimension)
        return vec

    def encode_text_query(self, query: str) -> list[float]:
        """Encode a visual search text query into CLIP's 512-d shared embedding space cleanly."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingGenerationError("Visual search text query cannot be empty.")

        import torch

        with self._model_manager.acquire_model(self.model_id) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]
            max_len = int(bundle.get("max_sequence_length") or self.max_sequence_length)
            expected_dim = int(bundle.get("dimension") or self.dimension)

            # Validate token length strictly WITHOUT silent truncation
            tok_out = processor.tokenizer(
                [cleaned],
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            tok_count = len(tok_out["input_ids"][0])
            if tok_count > max_len:
                raise TokenLimitExceededError(
                    f"CLIP visual query exceeds maximum sequence length ({tok_count} > {max_len}).",
                    details={"token_count": tok_count, "max_sequence_length": max_len},
                )

            inputs = processor(
                text=[cleaned],
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            with torch.inference_mode():
                raw_out = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                tensor = _extract_tensor_output(raw_out)
            normed = self._l2_normalize_matrix(tensor.detach().cpu().numpy())
            validate_embedding_matrix(normed, expected_dimension=expected_dim)
            vec = normed[0].tolist()
            validate_single_vector(vec, expected_dimension=expected_dim)
            return vec
