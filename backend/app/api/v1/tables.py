"""Structured table inspection, profiling, analytical query, & analytics-run endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_structured_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.structured import (
    AnalyticalQueryRunResponse,
    StructuredRowResponse,
    StructuredTableProfileResponse,
    StructuredTableQueryRequest,
    StructuredTableResponse,
)
from backend.app.services.structured_service import StructuredService

router = APIRouter(prefix="/tables", tags=["Structured Tables"])
analytics_router = APIRouter(prefix="/analytics", tags=["Structured Analytics"])


@router.get("/{table_id}", response_model=StructuredTableResponse)
def get_structured_table(
    table_id: UUID,
    structured_service: StructuredService = Depends(get_structured_service),
) -> StructuredTableResponse:
    return StructuredTableResponse(**structured_service.get_table(str(table_id)))


@router.get("/{table_id}/rows", response_model=PaginatedResponse[StructuredRowResponse])
def get_structured_table_rows(
    table_id: UUID,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    structured_service: StructuredService = Depends(get_structured_service),
) -> PaginatedResponse[StructuredRowResponse]:
    items, total = structured_service.get_table_rows(str(table_id), offset=offset, limit=limit)
    return PaginatedResponse(
        items=[StructuredRowResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{table_id}/profile", response_model=StructuredTableProfileResponse)
def get_structured_table_profile(
    table_id: UUID,
    structured_service: StructuredService = Depends(get_structured_service),
) -> StructuredTableProfileResponse:
    return StructuredTableProfileResponse(**structured_service.get_table_profile(str(table_id)))


@router.post("/{table_id}/query", response_model=AnalyticalQueryRunResponse)
def query_structured_table(
    table_id: UUID,
    payload: StructuredTableQueryRequest,
    structured_service: StructuredService = Depends(get_structured_service),
) -> AnalyticalQueryRunResponse:
    res = structured_service.execute_table_query(
        table_id=str(table_id),
        question=payload.question,
        plan_dict=payload.plan.model_dump() if payload.plan is not None else None,
    )
    return AnalyticalQueryRunResponse(**res)


@analytics_router.get("/runs/{run_id}", response_model=AnalyticalQueryRunResponse)
def get_analytical_query_run(
    run_id: UUID,
    structured_service: StructuredService = Depends(get_structured_service),
) -> AnalyticalQueryRunResponse:
    return AnalyticalQueryRunResponse(**structured_service.get_query_run(str(run_id)))
