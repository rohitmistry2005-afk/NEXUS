"""Direct Chunk retrieval endpoint."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_content_service
from backend.app.schemas.chunk import ChunkResponse
from backend.app.services.content_service import ContentService

router = APIRouter(prefix="/chunks", tags=["Chunks"])


@router.get("/{chunk_id}", response_model=ChunkResponse)
def get_chunk(
    chunk_id: UUID,
    content_service: ContentService = Depends(get_content_service),
) -> ChunkResponse:
    chunk = content_service.get_chunk(str(chunk_id))
    return ChunkResponse(**chunk)
