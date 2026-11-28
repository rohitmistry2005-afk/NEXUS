"""Numerical and structural validation utilities for dense embedding vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.app.core.exceptions import EmbeddingGenerationError


@dataclass(frozen=True)
class EmbeddingValidationSummary:
    """Validation result for a batch of generated embedding vectors."""

    count: int
    dimension: int
    min_norm: float
    max_norm: float
    dtype: str


def validate_embedding_matrix(
    vectors: np.ndarray,
    *,
    expected_count: int | None = None,
    expected_dimension: int = 384,
    require_unit_norm: bool = True,
    norm_tolerance: float = 1e-3,
) -> EmbeddingValidationSummary:
    """Validate finite, non-zero, fixed-dimension float32 vectors."""
    if not isinstance(vectors, np.ndarray):
        raise EmbeddingGenerationError("Embeddings must be returned as a numpy ndarray.")

    if vectors.ndim != 2:
        raise EmbeddingGenerationError(
            "Embedding matrix must be 2-dimensional.",
            details={"ndim": int(vectors.ndim), "shape": list(vectors.shape)},
        )

    if expected_count is not None and vectors.shape[0] != expected_count:
        raise EmbeddingGenerationError(
            "Embedding count does not match input text count.",
            details={"expected": expected_count, "actual": int(vectors.shape[0])},
        )

    if vectors.shape[1] != expected_dimension:
        raise EmbeddingGenerationError(
            "Embedding vector dimension mismatch.",
            details={"expected_dimension": expected_dimension, "actual": int(vectors.shape[1])},
        )

    if vectors.shape[0] == 0:
        return EmbeddingValidationSummary(
            count=0,
            dimension=expected_dimension,
            min_norm=0.0,
            max_norm=0.0,
            dtype=str(vectors.dtype),
        )

    if not np.isfinite(vectors).all():
        raise EmbeddingGenerationError("Embedding matrix contains NaN or Inf values.")

    norms = np.linalg.norm(vectors, axis=1)
    min_norm = float(norms.min())
    max_norm = float(norms.max())
    if min_norm <= 1e-6:
        raise EmbeddingGenerationError(
            "Embedding matrix contains near-zero vector norm.",
            details={"min_norm": min_norm},
        )

    if require_unit_norm and (
        abs(min_norm - 1.0) > norm_tolerance or abs(max_norm - 1.0) > norm_tolerance
    ):
        raise EmbeddingGenerationError(
            "Embedding vectors failed L2 unit normalization check.",
            details={"min_norm": min_norm, "max_norm": max_norm, "tolerance": norm_tolerance},
        )

    return EmbeddingValidationSummary(
        count=int(vectors.shape[0]),
        dimension=int(vectors.shape[1]),
        min_norm=min_norm,
        max_norm=max_norm,
        dtype=str(vectors.dtype),
    )


def validate_single_vector(
    vector: list[float] | np.ndarray,
    *,
    expected_dimension: int = 384,
    require_unit_norm: bool = True,
) -> list[float]:
    """Validate and return a single float32 list representation of an embedding."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise EmbeddingGenerationError(
            "Query embedding must be 1-dimensional.",
            details={"ndim": int(arr.ndim)},
        )
    validate_embedding_matrix(
        arr.reshape(1, -1),
        expected_count=1,
        expected_dimension=expected_dimension,
        require_unit_norm=require_unit_norm,
    )
    return arr.tolist()
