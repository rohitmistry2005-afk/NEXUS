"""KnowledgeBase REST API endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status

from backend.app.api.dependencies import get_knowledge_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.knowledge import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from backend.app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/knowledge-bases", tags=["Knowledge Bases"])


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeBaseResponse:
    kb = service.create(name=payload.name, description=payload.description)
    return KnowledgeBaseResponse.model_validate(kb)


@router.get("", response_model=PaginatedResponse[KnowledgeBaseResponse])
def list_knowledge_bases(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    kb_status: str | None = Query(default=None, alias="status"),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> PaginatedResponse[KnowledgeBaseResponse]:
    items, total = service.list(offset=offset, limit=limit, status=kb_status)
    return PaginatedResponse(
        items=[KnowledgeBaseResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{kb_id}", response_model=KnowledgeBaseResponse)
def get_knowledge_base(
    kb_id: UUID,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeBaseResponse:
    kb = service.get(str(kb_id))
    return KnowledgeBaseResponse.model_validate(kb)


@router.patch("/{kb_id}", response_model=KnowledgeBaseResponse)
def update_knowledge_base(
    kb_id: UUID,
    payload: KnowledgeBaseUpdate,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeBaseResponse:
    kb = service.update(
        str(kb_id),
        name=payload.name,
        description=payload.description,
        status=payload.status,
    )
    return KnowledgeBaseResponse.model_validate(kb)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_knowledge_base(
    kb_id: UUID,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> Response:
    service.delete(str(kb_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
