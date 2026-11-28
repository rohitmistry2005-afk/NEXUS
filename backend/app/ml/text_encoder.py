"""CPU-only local transformer text encoder with masked mean pooling and L2 normalization."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend.app.core.config import Settings
from backend.app.core.exceptions import EmbeddingGenerationError, JobCancellationError
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager
from backend.app.ml.embedding_validator import validate_embedding_matrix, validate_single_vector

logger = get_logger("ml.text_encoder")


class TextEncoder:
    """Thread-safe CPU text encoder backed by ModelManager-governed local MiniLM weights."""

    def __init__(self, settings: Settings, model_manager: ModelManager) -> None:
        self._settings = settings
        self._model_manager = model_manager

    @property
    def model_id(self) -> str:
        return self._settings.embedding_model_name

    @property
    def model_version(self) -> str:
        return self._settings.embedding_model_version

    @property
    def dimension(self) -> int:
        return self._settings.embedding_dimension

    def encode_texts(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings on CPU with batch-size fallback."""
        if not texts:
            return np.zeros((0, self._settings.embedding_dimension), dtype=np.float32)

        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingGenerationError(
                    f"Input text at index {idx} is empty or whitespace-only.",
                    details={"index": idx},
                )

        effective_batch = max(1, min(batch_size or self._settings.embedding_batch_size, 64))
        total = len(texts)

        with self._model_manager.acquire_model(self._settings.embedding_model_name) as bundle:
            vectors_batches: list[np.ndarray] = []
            offset = 0
            while offset < total:
                if cancel_check is not None:
                    cancel_check()

                end = min(offset + effective_batch, total)
                batch_texts = texts[offset:end]
                try:
                    batch_arr = self._encode_batch(bundle, batch_texts)
                except MemoryError as exc:
                    if effective_batch > 1:
                        logger.warning(
                            "Memory pressure during embedding batch; falling back to batch_size=1",
                            extra={"extra_fields": {"previous_batch_size": effective_batch}},
                        )
                        effective_batch = 1
                        continue
                    raise EmbeddingGenerationError(
                        f"CPU memory exhausted even with batch_size=1: {exc}",
                        retryable=True,
                    ) from exc
                except JobCancellationError:
                    raise
                except Exception as exc:
                    if effective_batch > 1 and "memory" in str(exc).lower():
                        effective_batch = 1
                        continue
                    raise EmbeddingGenerationError(
                        f"Failed to encode text batch: {exc}",
                        retryable=False,
                        details={"offset": offset, "batch_size": effective_batch},
                    ) from exc

                vectors_batches.append(batch_arr)
                offset = end
                if progress_cb is not None:
                    progress_cb(offset, total)

        result = np.vstack(vectors_batches).astype(np.float32, copy=False)
        validate_embedding_matrix(
            result,
            expected_count=total,
            expected_dimension=self._settings.embedding_dimension,
            require_unit_norm=True,
        )
        return result

    def encode_query(self, query: str) -> list[float]:
        """Encode a single semantic search query into a validated 384-d unit vector."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingGenerationError("Search query text cannot be empty.")
        matrix = self.encode_texts([cleaned], batch_size=1)
        return validate_single_vector(
            matrix[0],
            expected_dimension=self._settings.embedding_dimension,
            require_unit_norm=True,
        )

    def _encode_batch(self, bundle: dict, batch_texts: list[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F  # noqa: N812

        tokenizer = bundle["tokenizer"]
        model = bundle["model"]
        max_len = int(
            bundle.get("max_sequence_length") or self._settings.embedding_max_sequence_length
        )

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        with torch.inference_mode():
            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"]
            input_mask_expanded = (
                attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            )
            summed = torch.sum(token_embeddings * input_mask_expanded, dim=1)
            counts = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
            normalized = F.normalize(mean_pooled, p=2, dim=1)
            return normalized.cpu().numpy().astype(np.float32, copy=False)
