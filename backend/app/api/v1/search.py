"""Semantic, visual, and multimodal vector search endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, UploadFile

from backend.app.api.dependencies import (
    get_audio_search_service,
    get_search_service,
    get_table_search_service,
    get_video_search_service,
)
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.table_search import TableSearchService
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.schemas.audio import AudioSearchRequest, AudioSearchResponse
from backend.app.schemas.structured import TableSearchRequest, TableSearchResponse
from backend.app.schemas.vector import (
    HybridSearchRequest,
    HybridSearchResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from backend.app.schemas.video import VideoSearchRequest, VideoSearchResponse
from backend.app.schemas.vision import (
    MultimodalSearchRequest,
    MultimodalSearchResponse,
    VisualSearchResponse,
    VisualTextSearchRequest,
)
from backend.app.services.search_service import SearchService

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/semantic", response_model=SemanticSearchResponse)
def semantic_search(
    payload: SemanticSearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> SemanticSearchResponse:
    res = search_service.semantic_search(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        file_types=payload.file_types,
        min_score=payload.min_score,
        require_kb_scope=payload.require_kb_scope,
        mode=payload.mode,
    )
    return SemanticSearchResponse(**res)


@router.post("/hybrid", response_model=HybridSearchResponse)
def hybrid_search(
    payload: HybridSearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> HybridSearchResponse:
    res = search_service.hybrid_search(
        query=payload.query,
        mode=payload.mode,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        file_types=payload.file_types,
        modalities=payload.modalities,
        min_score=payload.min_score,
        dense_weight=payload.dense_weight,
        bm25_weight=payload.bm25_weight,
        rrf_k=payload.rrf_k,
        use_reranker=payload.use_reranker,
        use_deduplication=payload.use_deduplication,
        include_visual=payload.include_visual,
        visual_top_k=payload.visual_top_k,
        include_tables=payload.include_tables,
        table_top_k=payload.table_top_k,
        require_kb_scope=payload.require_kb_scope,
    )
    return HybridSearchResponse(**res)


@router.post("/visual/text", response_model=VisualSearchResponse)
def visual_text_search(
    payload: VisualTextSearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> VisualSearchResponse:
    res = search_service.visual_text_search(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        asset_types=payload.asset_types,
        min_score=payload.min_score,
        require_kb_scope=payload.require_kb_scope,
    )
    return VisualSearchResponse(**res)


@router.post("/visual/image", response_model=VisualSearchResponse)
def visual_image_search(
    file: UploadFile = File(...),
    knowledge_base_id: UUID | None = Form(default=None),
    top_k: int = Form(default=5, ge=1, le=20),
    min_score: float | None = Form(default=None),
    require_kb_scope: bool = Form(default=False),
    search_service: SearchService = Depends(get_search_service),
) -> VisualSearchResponse:
    raw_bytes = file.file.read()
    ext = Path(file.filename or "").suffix.lower() or None
    res = search_service.visual_image_search(
        image_bytes=raw_bytes,
        expected_extension=ext,
        top_k=top_k,
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
        min_score=min_score,
        require_kb_scope=require_kb_scope,
    )
    return VisualSearchResponse(**res)


@router.post("/multimodal", response_model=MultimodalSearchResponse)
def multimodal_search(
    payload: MultimodalSearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> MultimodalSearchResponse:
    res = search_service.multimodal_search(
        query=payload.query,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        text_top_k=payload.text_top_k,
        visual_top_k=payload.visual_top_k,
        include_text=payload.include_text,
        include_visual=payload.include_visual,
        require_kb_scope=payload.require_kb_scope,
        file_types=payload.file_types,
        asset_types=payload.asset_types,
    )
    return MultimodalSearchResponse(**res)


@router.post("/tables", response_model=TableSearchResponse)
def search_structured_tables(
    payload: TableSearchRequest,
    table_search_service: TableSearchService = Depends(get_table_search_service),
) -> TableSearchResponse:
    res = table_search_service.search_tables(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        require_kb_scope=payload.require_kb_scope,
    )
    return TableSearchResponse(**res)


@router.post("/audio", response_model=AudioSearchResponse)
def search_audio_transcripts(
    payload: AudioSearchRequest,
    audio_search_service: AudioSearchService = Depends(get_audio_search_service),
) -> AudioSearchResponse:
    res = audio_search_service.search(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        audio_asset_id=str(payload.audio_asset_id) if payload.audio_asset_id else None,
        language=payload.language,
        start_ms_gte=payload.start_ms_gte,
        end_ms_lte=payload.end_ms_lte,
        temporal_filter_mode=payload.temporal_filter_mode,
        min_score=payload.min_score,
        require_kb_scope=payload.require_kb_scope,
    )
    return AudioSearchResponse(**res)


@router.post("/video", response_model=VideoSearchResponse)
def search_video_content(
    payload: VideoSearchRequest,
    video_search_service: VideoSearchService = Depends(get_video_search_service),
) -> VideoSearchResponse:
    res = video_search_service.search(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        video_asset_id=str(payload.video_asset_id) if payload.video_asset_id else None,
        modalities=payload.modalities,
        language=payload.language,
        start_ms_gte=payload.start_ms_gte,
        end_ms_lte=payload.end_ms_lte,
        temporal_filter_mode=payload.temporal_filter_mode,
        min_score=payload.min_score,
        require_kb_scope=payload.require_kb_scope,
    )
    return VideoSearchResponse(**res)


@router.post("/video/image", response_model=VideoSearchResponse)
def search_video_by_image(
    file: UploadFile = File(...),
    knowledge_base_id: UUID | None = Form(default=None),
    video_asset_id: UUID | None = Form(default=None),
    top_k: int = Form(default=5, ge=1, le=20),
    start_ms_gte: int | None = Form(default=None, ge=0),
    end_ms_lte: int | None = Form(default=None, ge=1),
    min_score: float | None = Form(default=None),
    require_kb_scope: bool = Form(default=False),
    video_search_service: VideoSearchService = Depends(get_video_search_service),
) -> VideoSearchResponse:
    raw_bytes = file.file.read()
    ext = Path(file.filename or ".png").suffix.lower() or ".png"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"query{ext}"
        tmp_path.write_bytes(raw_bytes)
        res = video_search_service.search_frames_by_image(
            image_path=tmp_path,
            top_k=top_k,
            knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
            video_asset_id=str(video_asset_id) if video_asset_id else None,
            start_ms_gte=start_ms_gte,
            end_ms_lte=end_ms_lte,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
        )
    return VideoSearchResponse(**res)
