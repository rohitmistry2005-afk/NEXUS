"""CPU-only local transformer text encoder with exact token checks and mean pooling."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingGenerationError,
    JobCancellationError,
    TokenLimitExceededError,
)
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.ml.embedding_validator import validate_embedding_matrix, validate_single_vector

logger = get_logger("ml.text_encoder")


class TextEncoder:
    """Thread-safe CPU text encoder backed by ModelManager-governed local MiniLM weights."""

    def __init__(self, settings: Settings, model_manager: ModelManager) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._tokenizer_guard = TokenizerManager(settings, allow_fallback=False)

    @property
    def model_id(self) -> str:
        return self._settings.embedding_model_name

    @property
    def model_version(self) -> str:
        return self._settings.embedding_model_version

    @property
    def dimension(self) -> int:
        return self._settings.embedding_dimension

    @property
    def max_sequence_length(self) -> int:
        return self._settings.embedding_max_sequence_length

    def count_tokens_with_special_tokens(self, text: str) -> int:
        """Return exact special-token-inclusive length using verified local tokenizer."""
        return self._tokenizer_guard.count_tokens_with_special_tokens(text)

    def validate_token_lengths(
        self,
        texts: list[str],
        *,
        max_length: int | None = None,
        context_role: str = "chunk",
    ) -> list[int]:
        """Validate all inputs fit within sequence limits without silent truncation."""
        limit = int(max_length or self._settings.embedding_max_sequence_length)
        counts: list[int] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingGenerationError(
                    f"Input text at index {idx} is empty or whitespace-only.",
                    details={"index": idx, "role": context_role},
                )
            token_count = self._tokenizer_guard.count_tokens_with_special_tokens(text)
            if token_count > limit:
                raise TokenLimitExceededError(
                    f"{context_role.capitalize()} at index {idx} requires {token_count} tokens "
                    f"(including special tokens), exceeding maximum model sequence length "
                    f"of {limit}; reprocess/re-chunk or shorten input without silent truncation.",
                    details={
                        "index": idx,
                        "role": context_role,
                        "token_count": token_count,
                        "max_sequence_length": limit,
                        "model_id": self._settings.embedding_model_name,
                        "recommendation": "Shorten query or re-chunk source with smaller target.",
                    },
                )
            counts.append(token_count)
        return counts

    def validate_contextual_prefix(self, prefix: str | None, text: str) -> str:
        """Validate optional contextual prefix + text fits sequence bounds intact."""
        if not prefix or not prefix.strip():
            self.validate_token_lengths([text], context_role="chunk")
            return text
        combined = f"{prefix.strip()}\n{text}"
        self.validate_token_lengths([combined], context_role="contextual_chunk")
        return combined

    def encode_texts(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
        role: str = "chunk",
    ) -> np.ndarray:
        """Encode validated texts into L2-normalized float32 embeddings on CPU."""
        if not texts:
            return np.zeros((0, self._settings.embedding_dimension), dtype=np.float32)

        # Fail fast before model acquisition if local model or tokenizer files are unverified
        # AND enforce exact special-token sequence limit without silent truncation.
        with self._model_manager.acquire_model(self._settings.embedding_model_name) as bundle:
            max_len = int(
                bundle.get("max_sequence_length") or self._settings.embedding_max_sequence_length
            )
            self._validate_with_model_tokenizer(
                bundle["tokenizer"], texts, max_length=max_len, role=role
            )

            effective_batch = max(1, min(batch_size or self._settings.embedding_batch_size, 64))
            total = len(texts)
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
        """Validate exact query tokens and encode into a 384-d unit vector without truncation."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingGenerationError("Search query text cannot be empty.")
        matrix = self.encode_texts([cleaned], batch_size=1, role="query")
        return validate_single_vector(
            matrix[0],
            expected_dimension=self._settings.embedding_dimension,
            require_unit_norm=True,
        )

    def _validate_with_model_tokenizer(
        self, tokenizer, texts: list[str], *, max_length: int, role: str
    ) -> None:
        """Exact special-token length verification against active model tokenizer."""
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingGenerationError(
                    f"Input text at index {idx} is empty or whitespace-only.",
                    details={"index": idx, "role": role},
                )
            token_ids = tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )["input_ids"]
            token_count = len(token_ids)
            if token_count > max_length:
                raise TokenLimitExceededError(
                    f"{role.capitalize()} at index {idx} has {token_count} tokens "
                    f"(including special tokens), exceeding maximum model sequence length "
                    f"of {max_length}; truncation is disabled.",
                    details={
                        "index": idx,
                        "role": role,
                        "token_count": token_count,
                        "max_sequence_length": max_length,
                        "model_id": self._settings.embedding_model_name,
                        "recommendation": (
                            "Shorten query text."
                            if role == "query"
                            else "Re-chunk source below model sequence limit before indexing."
                        ),
                    },
                )

    def _encode_batch(self, bundle: dict, batch_texts: list[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F  # noqa: N812

        tokenizer = bundle["tokenizer"]
        model = bundle["model"]

        # Pre-validated lengths allow truncation=False so inputs are never silently dropped
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=False,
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
