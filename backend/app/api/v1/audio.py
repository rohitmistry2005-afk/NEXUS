"""Audio asset segment inspection and lifecycle status REST endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_audio_service
from backend.app.schemas.audio import AudioSegmentResponse, AudioStatusResponse
from backend.app.schemas.common import PaginatedResponse
from backend.app.services.audio_service import AudioService

router = APIRouter(prefix="/audio", tags=["Audio"])


@router.get("/{audio_asset_id}/segments", response_model=PaginatedResponse[AudioSegmentResponse])
def list_audio_segments(
    audio_asset_id: UUID,
    start_ms_gte: int | None = Query(default=None, ge=0),
    end_ms_lte: int | None = Query(default=None, ge=1),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    audio_service: AudioService = Depends(get_audio_service),
) -> PaginatedResponse[AudioSegmentResponse]:
    items, total = audio_service.list_asset_segments(
        str(audio_asset_id),
        start_ms_gte=start_ms_gte,
        end_ms_lte=end_ms_lte,
        offset=offset,
        limit=limit,
    )
    return PaginatedResponse(
        items=[AudioSegmentResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{audio_asset_id}/status", response_model=AudioStatusResponse)
def get_audio_asset_status(
    audio_asset_id: UUID,
    audio_service: AudioService = Depends(get_audio_service),
) -> AudioStatusResponse:
    return AudioStatusResponse(**audio_service.get_asset_status(str(audio_asset_id)))
