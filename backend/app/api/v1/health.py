"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from backend.app.api.dependencies import get_system_service
from backend.app.schemas.system import HealthResponse, ReadinessResponse
from backend.app.services.system_service import SystemService

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", response_model=HealthResponse, status_code=status.HTTP_200_OK)
def get_health(system_service: SystemService = Depends(get_system_service)) -> HealthResponse:
    return HealthResponse(**system_service.get_health())


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"description": "Application is not ready"}},
)
def get_readiness(
    response: Response,
    system_service: SystemService = Depends(get_system_service),
) -> ReadinessResponse:
    readiness = system_service.get_readiness()
    if not readiness["ready"]:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(**readiness)
