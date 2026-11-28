"""Source metadata REST API endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status

from backend.app.api.dependencies import get_source_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.source import SourceCreate, SourceResponse
from backend.app.services.source_service import SourceService

router = APIRouter(prefix="/sources", tags=["Sources"])


@router.post("", response_model=SourceResponse, status_code=status.HTTP_201_CREATED)
def register_source(
    payload: SourceCreate,
    service: SourceService = Depends(get_source_service),
) -> SourceResponse:
    src = service.register(
        knowledge_base_id=str(payload.knowledge_base_id),
        original_filename=payload.original_filename,
        relative_storage_path=payload.relative_storage_path,
        media_type=payload.media_type,
        file_size_bytes=payload.file_size_bytes,
        content_hash=payload.content_hash,
        metadata_json=payload.metadata_json,
    )
    return SourceResponse.model_validate(src)


@router.get("", response_model=PaginatedResponse[SourceResponse])
def list_sources(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    knowledge_base_id: UUID | None = Query(default=None),
    source_status: str | None = Query(default=None, alias="status"),
    service: SourceService = Depends(get_source_service),
) -> PaginatedResponse[SourceResponse]:
    items, total = service.list(
        offset=offset,
        limit=limit,
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
        status=source_status,
    )
    return PaginatedResponse(
        items=[SourceResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{source_id}", response_model=SourceResponse)
def get_source(
    source_id: UUID,
    service: SourceService = Depends(get_source_service),
) -> SourceResponse:
    src = service.get(str(source_id))
    return SourceResponse.model_validate(src)


@router.delete("/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_source(
    source_id: UUID,
    service: SourceService = Depends(get_source_service),
) -> Response:
    service.delete(str(source_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
