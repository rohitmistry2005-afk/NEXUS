"""Direct ContentUnit retrieval endpoint."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_content_service
from backend.app.schemas.content import ContentUnitResponse
from backend.app.services.content_service import ContentService

router = APIRouter(prefix="/content", tags=["Content"])


@router.get("/{unit_id}", response_model=ContentUnitResponse)
def get_content_unit(
    unit_id: UUID,
    content_service: ContentService = Depends(get_content_service),
) -> ContentUnitResponse:
    unit = content_service.get_content_unit(str(unit_id))
    return ContentUnitResponse.model_validate(unit)
