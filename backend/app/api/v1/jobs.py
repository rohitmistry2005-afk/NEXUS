"""IngestionJob REST API endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from backend.app.api.dependencies import get_job_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.job import JobCancelResponse, JobCreate, JobResponse
from backend.app.services.job_service import JobService

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.post("", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def create_job(
    payload: JobCreate,
    service: JobService = Depends(get_job_service),
) -> JobResponse:
    job = service.create_job(
        knowledge_base_id=str(payload.knowledge_base_id),
        source_id=str(payload.source_id) if payload.source_id else None,
        job_type=payload.job_type,
        priority=payload.priority,
        max_attempts=payload.max_attempts,
        payload_json=payload.payload_json,
    )
    return JobResponse.model_validate(job)


@router.get("", response_model=PaginatedResponse[JobResponse])
def list_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    knowledge_base_id: UUID | None = Query(default=None),
    source_id: UUID | None = Query(default=None),
    job_status: str | None = Query(default=None, alias="status"),
    job_type: str | None = Query(default=None),
    service: JobService = Depends(get_job_service),
) -> PaginatedResponse[JobResponse]:
    items, total = service.list_jobs(
        offset=offset,
        limit=limit,
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
        source_id=str(source_id) if source_id else None,
        status=job_status,
        job_type=job_type,
    )
    return PaginatedResponse(
        items=[JobResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: UUID,
    service: JobService = Depends(get_job_service),
) -> JobResponse:
    job = service.get_job(str(job_id))
    return JobResponse.model_validate(job)


@router.post("/{job_id}/cancel", response_model=JobCancelResponse)
def cancel_job(
    job_id: UUID,
    service: JobService = Depends(get_job_service),
) -> JobCancelResponse:
    job = service.cancel_job(str(job_id))
    return JobCancelResponse(
        id=UUID(job.id),
        status=job.status,
        cancellation_requested=job.cancellation_requested,
        message=f"Job status is now {job.status}.",
    )
