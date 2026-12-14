"""System resource, storage, model registry, and worker telemetry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.api.dependencies import get_system_service
from backend.app.schemas.system import (
    ModelsResponse,
    ResourceResponse,
    StorageResponse,
    WorkersResponse,
)
from backend.app.services.system_service import SystemService

router = APIRouter(prefix="/system", tags=["System"])


@router.get("/resources", response_model=ResourceResponse)
def get_resources(
    system_service: SystemService = Depends(get_system_service),
) -> ResourceResponse:
    return ResourceResponse(**system_service.get_resources())


@router.get("/storage", response_model=StorageResponse)
def get_storage(
    system_service: SystemService = Depends(get_system_service),
) -> StorageResponse:
    return StorageResponse(**system_service.get_storage())


@router.get("/models", response_model=ModelsResponse)
def get_models(
    system_service: SystemService = Depends(get_system_service),
) -> ModelsResponse:
    return ModelsResponse(**system_service.get_models())


@router.post("/models/{model_id}/warmup")
def warmup_model(
    model_id: str,
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    return system_service.warmup_model(model_id)


@router.get("/workers", response_model=WorkersResponse)
def get_workers(
    system_service: SystemService = Depends(get_system_service),
) -> WorkersResponse:
    return WorkersResponse(**system_service.get_workers())


@router.get("/ocr")
def get_ocr_diagnostics(
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    return system_service.get_ocr_diagnostics()


@router.get("/structured")
def get_structured_diagnostics(
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    return system_service.get_structured_diagnostics()


@router.get("/audio")
def get_audio_diagnostics(
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    return system_service.get_audio_diagnostics()


@router.get("/video")
def get_video_diagnostics(
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    return system_service.get_video_diagnostics()


@router.get("/security-status")
def get_security_status(
    request: Request,
    system_service: SystemService = Depends(get_system_service),
) -> dict[str, object]:
    container = request.app.state.container
    return system_service.get_security_status(
        security_audit_service=container.security_audit_service,
        key_count=container.api_key_verifier.key_count,
    )
