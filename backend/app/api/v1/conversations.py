"""Conversation management and message history REST API endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status

from backend.app.api.dependencies import get_conversation_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.rag import (
    ConversationCreate,
    ConversationResponse,
    ConversationUpdate,
    MessageResponse,
)
from backend.app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: ConversationCreate,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    conv = service.create(
        knowledge_base_id=str(payload.knowledge_base_id),
        title=payload.title,
    )
    return ConversationResponse.model_validate(conv)


@router.get("", response_model=PaginatedResponse[ConversationResponse])
def list_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    knowledge_base_id: UUID | None = Query(default=None),
    service: ConversationService = Depends(get_conversation_service),
) -> PaginatedResponse[ConversationResponse]:
    items, total = service.list(
        offset=offset,
        limit=limit,
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
    )
    return PaginatedResponse(
        items=[ConversationResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{conversation_id}", response_model=ConversationResponse)
def get_conversation(
    conversation_id: UUID,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    conv = service.get(str(conversation_id))
    return ConversationResponse.model_validate(conv)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
def update_conversation(
    conversation_id: UUID,
    payload: ConversationUpdate,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    conv = service.update(
        str(conversation_id),
        title=payload.title,
        status=payload.status,
    )
    return ConversationResponse.model_validate(conv)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: UUID,
    service: ConversationService = Depends(get_conversation_service),
) -> Response:
    service.delete(str(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{conversation_id}/messages", response_model=PaginatedResponse[MessageResponse])
def list_conversation_messages(
    conversation_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: ConversationService = Depends(get_conversation_service),
) -> PaginatedResponse[MessageResponse]:
    items, total = service.list_messages(
        conversation_id=str(conversation_id),
        offset=offset,
        limit=limit,
    )
    return PaginatedResponse(
        items=[MessageResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )
