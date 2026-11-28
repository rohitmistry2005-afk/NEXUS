"""Vector store statistics, consistency health, and reconciliation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_index_service
from backend.app.schemas.vector import (
    VectorHealthResponse,
    VectorReconcileRequest,
    VectorReconcileResponse,
    VectorStatsResponse,
)
from backend.app.services.index_service import IndexService

router = APIRouter(prefix="/vectors", tags=["Vectors"])


@router.get("/stats", response_model=VectorStatsResponse)
def get_vector_stats(
    index_service: IndexService = Depends(get_index_service),
) -> VectorStatsResponse:
    return VectorStatsResponse(**index_service.get_vector_stats())


@router.get("/health", response_model=VectorHealthResponse)
def get_vector_health(
    index_service: IndexService = Depends(get_index_service),
) -> VectorHealthResponse:
    return VectorHealthResponse(**index_service.get_vector_health())


@router.post("/reconcile", response_model=VectorReconcileResponse)
def reconcile_vectors(
    payload: VectorReconcileRequest | None = None,
    index_service: IndexService = Depends(get_index_service),
) -> VectorReconcileResponse:
    dry_run = payload.dry_run if payload is not None else False
    return VectorReconcileResponse(**index_service.reconcile_vectors(dry_run=dry_run))
