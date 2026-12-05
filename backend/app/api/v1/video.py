"""Video asset frame inspection and lifecycle status REST endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_video_service
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.video import VideoFrameResponse, VideoStatusResponse
from backend.app.services.video_service import VideoService

router = APIRouter(prefix="/video", tags=["Video"])


@router.get("/{video_asset_id}/frames", response_model=PaginatedResponse[VideoFrameResponse])
def list_video_frames(
    video_asset_id: UUID,
    start_ms_gte: int | None = Query(default=None, ge=0),
    end_ms_lte: int | None = Query(default=None, ge=1),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    video_service: VideoService = Depends(get_video_service),
) -> PaginatedResponse[VideoFrameResponse]:
    items, total = video_service.list_asset_frames(
        str(video_asset_id),
        start_ms_gte=start_ms_gte,
        end_ms_lte=end_ms_lte,
        offset=offset,
        limit=limit,
    )
    return PaginatedResponse(
        items=[VideoFrameResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{video_asset_id}/status", response_model=VideoStatusResponse)
def get_video_asset_status(
    video_asset_id: UUID,
    video_service: VideoService = Depends(get_video_service),
) -> VideoStatusResponse:
    return VideoStatusResponse(**video_service.get_asset_status(str(video_asset_id)))
