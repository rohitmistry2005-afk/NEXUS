"""Generation provider availability, health, metrics, and run inspection endpoints."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_generation_manager
from backend.app.schemas.rag import GenerationRunResponse
from backend.app.services.generation_manager import GenerationManager

router = APIRouter(prefix="/generation", tags=["Generation"])


@router.get("/providers")
def list_generation_providers(
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> dict[str, Any]:
    return generation_manager.get_providers()


@router.get("/health")
def get_generation_health(
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> dict[str, Any]:
    return generation_manager.get_health()


@router.get("/metrics")
def get_generation_metrics(
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> dict[str, Any]:
    return generation_manager.get_metrics()


@router.get("/runs/{run_id}", response_model=GenerationRunResponse)
def get_generation_run(
    run_id: UUID,
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> GenerationRunResponse:
    res = generation_manager.get_run(str(run_id))
    return GenerationRunResponse.model_validate(res)
