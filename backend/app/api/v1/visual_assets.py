"""Visual asset inspection and safe derived-image delivery endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from backend.app.api.dependencies import get_visual_service
from backend.app.schemas.vision import VisualAssetResponse
from backend.app.services.visual_service import VisualService

router = APIRouter(prefix="/visual-assets", tags=["Visual Assets"])


@router.get("/{asset_id}", response_model=VisualAssetResponse)
def get_visual_asset(
    asset_id: UUID,
    visual_service: VisualService = Depends(get_visual_service),
) -> VisualAssetResponse:
    return VisualAssetResponse(**visual_service.get_asset(str(asset_id)))


@router.get("/{asset_id}/image")
def get_visual_asset_image(
    asset_id: UUID,
    thumbnail: bool = Query(default=False),
    visual_service: VisualService = Depends(get_visual_service),
) -> FileResponse:
    path = visual_service.resolve_derivative_file(str(asset_id), thumbnail=thumbnail)
    return FileResponse(path=str(path), media_type="image/png", filename=f"{asset_id}.png")
