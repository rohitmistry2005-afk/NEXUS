"""Source metadata, multipart upload, ingestion, reprocessing, and inspection endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.api.dependencies import (
    get_audio_service,
    get_content_service,
    get_index_service,
    get_ingestion_service,
    get_ocr_service,
    get_source_service,
    get_structured_service,
    get_table_search_service,
    get_video_service,
    get_visual_service,
)
from backend.app.retrieval.table_search import TableSearchService
from backend.app.schemas.audio import (
    AudioAssetResponse,
    AudioTranscribeRequest,
    AudioTranscriptResponse,
)
from backend.app.schemas.chunk import ChunkResponse
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.content import ContentUnitResponse
from backend.app.schemas.ingestion import (
    IngestRequest,
    ReprocessRequest,
    SourcePreviewResponse,
    SourceProcessingResponse,
    UploadSourceResponse,
)
from backend.app.schemas.job import JobResponse
from backend.app.schemas.source import SourceCreate, SourceResponse
from backend.app.schemas.structured import (
    StructuredIndexRequest,
    StructuredIndexResponse,
    StructuredTableResponse,
)
from backend.app.schemas.vector import (
    EmbedJobResponse,
    EmbedRequest,
    SourceIndexStatusResponse,
)
from backend.app.schemas.video import VideoAssetResponse, VideoFrameResponse
from backend.app.schemas.vision import (
    OcrResultResponse,
    OcrTriggerRequest,
    VisualAssetResponse,
    VisualIndexStatusResponse,
)
from backend.app.services.audio_service import AudioService
from backend.app.services.content_service import ContentService
from backend.app.services.index_service import IndexService
from backend.app.services.ingestion_service import IngestionService
from backend.app.services.ocr_service import OcrService
from backend.app.services.source_service import SourceService
from backend.app.services.structured_service import StructuredService
from backend.app.services.video_service import VideoService
from backend.app.services.visual_service import VisualService

router = APIRouter(prefix="/sources", tags=["Sources"])


@router.post("/upload", response_model=UploadSourceResponse, status_code=status.HTTP_201_CREATED)
def upload_source_document(
    request: Request,
    knowledge_base_id: UUID = Form(...),
    auto_ingest: bool = Form(default=False),
    file: UploadFile = File(...),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> UploadSourceResponse:
    raw_len = request.headers.get("content-length")
    declared_len = int(raw_len) if raw_len and raw_len.isdigit() else None
    source, job, warnings = ingestion_service.upload_document(
        knowledge_base_id=str(knowledge_base_id),
        upload_file=file,
        auto_ingest=auto_ingest,
        declared_content_length=declared_len,
    )
    return UploadSourceResponse(
        source_id=UUID(source.id),
        knowledge_base_id=UUID(source.knowledge_base_id),
        original_filename=source.original_filename,
        media_type=source.media_type,
        file_extension=source.file_extension,
        file_size_bytes=source.file_size_bytes,
        content_hash=source.content_hash or "",
        status=source.status,
        storage_verified=source.storage_verified,
        source_origin=source.source_origin,
        page_count=source.page_count,
        ingestion_job_id=UUID(job.id) if job is not None else None,
        warnings=warnings,
        created_at=source.created_at,
    )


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


@router.get("/{source_id}/media")
def stream_source_media(
    source_id: UUID,
    service: SourceService = Depends(get_source_service),
) -> FileResponse:
    path, media_type, filename = service.resolve_media_file(str(source_id))
    return FileResponse(path=str(path), media_type=media_type, filename=filename)


@router.delete("/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_source(
    source_id: UUID,
    service: SourceService = Depends(get_source_service),
) -> Response:
    service.delete(str(source_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{source_id}/processing", response_model=SourceProcessingResponse)
def get_source_processing(
    source_id: UUID,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> SourceProcessingResponse:
    info = ingestion_service.get_processing_status(str(source_id))
    return SourceProcessingResponse(**info)


@router.post(
    "/{source_id}/ingest",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def ingest_source(
    source_id: UUID,
    payload: IngestRequest | None = None,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> JobResponse:
    prio = payload.priority if payload is not None else 5
    job = ingestion_service.queue_ingestion(
        source_id=str(source_id), priority=prio, reprocess=False
    )
    return JobResponse.model_validate(job)


@router.post(
    "/{source_id}/reprocess",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def reprocess_source(
    source_id: UUID,
    payload: ReprocessRequest | None = None,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> JobResponse:
    req = payload or ReprocessRequest()
    ingestion_service.validate_reprocess_confirm(req.confirm_replace)
    job = ingestion_service.queue_ingestion(
        source_id=str(source_id), priority=req.priority, reprocess=True
    )
    return JobResponse.model_validate(job)


@router.get("/{source_id}/content", response_model=PaginatedResponse[ContentUnitResponse])
def list_source_content_units(
    source_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    unit_type: str | None = Query(default=None),
    content_service: ContentService = Depends(get_content_service),
) -> PaginatedResponse[ContentUnitResponse]:
    items, total = content_service.list_content_units(
        source_id=str(source_id),
        offset=offset,
        limit=limit,
        unit_type=unit_type,
    )
    return PaginatedResponse(
        items=[ContentUnitResponse.model_validate(u) for u in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{source_id}/chunks", response_model=PaginatedResponse[ChunkResponse])
def list_source_chunks(
    source_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    content_service: ContentService = Depends(get_content_service),
) -> PaginatedResponse[ChunkResponse]:
    items, total = content_service.list_chunks(
        source_id=str(source_id),
        offset=offset,
        limit=limit,
    )
    return PaginatedResponse(
        items=[ChunkResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{source_id}/preview", response_model=SourcePreviewResponse)
def get_source_preview(
    source_id: UUID,
    max_chars: int = Query(default=2000, ge=100, le=8000),
    content_service: ContentService = Depends(get_content_service),
) -> SourcePreviewResponse:
    preview = content_service.get_source_preview(source_id=str(source_id), max_chars=max_chars)
    return SourcePreviewResponse(**preview)


@router.post(
    "/{source_id}/embed",
    response_model=EmbedJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def embed_source(
    source_id: UUID,
    payload: EmbedRequest | None = None,
    index_service: IndexService = Depends(get_index_service),
) -> EmbedJobResponse:
    req = payload or EmbedRequest()
    job = index_service.queue_embedding(
        source_id=str(source_id),
        force_reindex=req.force_reindex,
        priority=req.priority,
    )
    return EmbedJobResponse(
        job_id=UUID(job.id),
        source_id=UUID(str(job.source_id)),
        knowledge_base_id=UUID(job.knowledge_base_id),
        job_type=job.job_type,
        status=job.status,
        priority=job.priority,
        content_generation=int((job.payload_json or {}).get("content_generation", 0)),
        created_at=job.created_at,
    )


@router.post(
    "/{source_id}/reindex",
    response_model=EmbedJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def reindex_source(
    source_id: UUID,
    payload: EmbedRequest | None = None,
    index_service: IndexService = Depends(get_index_service),
) -> EmbedJobResponse:
    req = payload or EmbedRequest(force_reindex=True)
    job = index_service.queue_embedding(
        source_id=str(source_id),
        force_reindex=True,
        priority=req.priority,
    )
    return EmbedJobResponse(
        job_id=UUID(job.id),
        source_id=UUID(str(job.source_id)),
        knowledge_base_id=UUID(job.knowledge_base_id),
        job_type=job.job_type,
        status=job.status,
        priority=job.priority,
        content_generation=int((job.payload_json or {}).get("content_generation", 0)),
        created_at=job.created_at,
    )


@router.get("/{source_id}/index-status", response_model=SourceIndexStatusResponse)
def get_source_index_status(
    source_id: UUID,
    index_service: IndexService = Depends(get_index_service),
) -> SourceIndexStatusResponse:
    return SourceIndexStatusResponse(**index_service.get_source_index_status(str(source_id)))


@router.post("/{source_id}/ocr", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def trigger_source_ocr(
    source_id: UUID,
    payload: OcrTriggerRequest | None = None,
    ocr_service: OcrService = Depends(get_ocr_service),
) -> JobResponse:
    req = payload or OcrTriggerRequest()
    job = ocr_service.queue_ocr(
        source_id=str(source_id),
        strategy=req.strategy,
        page_numbers=req.page_numbers,
        priority=req.priority,
    )
    return JobResponse.model_validate(job)


@router.get("/{source_id}/ocr", response_model=list[OcrResultResponse])
def list_source_ocr_results(
    source_id: UUID,
    ocr_service: OcrService = Depends(get_ocr_service),
) -> list[OcrResultResponse]:
    return [OcrResultResponse(**item) for item in ocr_service.list_for_source(str(source_id))]


@router.post(
    "/{source_id}/visual-index",
    response_model=EmbedJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def index_source_visuals(
    source_id: UUID,
    payload: EmbedRequest | None = None,
    index_service: IndexService = Depends(get_index_service),
) -> EmbedJobResponse:
    req = payload or EmbedRequest()
    job = index_service.queue_visual_embedding(
        source_id=str(source_id),
        force_reindex=req.force_reindex,
        priority=req.priority,
    )
    return EmbedJobResponse(
        job_id=UUID(job.id),
        source_id=UUID(str(job.source_id)),
        knowledge_base_id=UUID(job.knowledge_base_id),
        job_type=job.job_type,
        status=job.status,
        priority=job.priority,
        content_generation=int((job.payload_json or {}).get("content_generation", 0)),
        created_at=job.created_at,
    )


@router.get("/{source_id}/visual-index-status", response_model=VisualIndexStatusResponse)
def get_source_visual_index_status(
    source_id: UUID,
    index_service: IndexService = Depends(get_index_service),
) -> VisualIndexStatusResponse:
    return VisualIndexStatusResponse(**index_service.get_visual_index_status(str(source_id)))


@router.get("/{source_id}/visual-assets", response_model=PaginatedResponse[VisualAssetResponse])
def list_source_visual_assets(
    source_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    visual_service: VisualService = Depends(get_visual_service),
) -> PaginatedResponse[VisualAssetResponse]:
    items, total = visual_service.list_for_source(str(source_id), offset=offset, limit=limit)
    return PaginatedResponse(
        items=[VisualAssetResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{source_id}/tables", response_model=PaginatedResponse[StructuredTableResponse])
def list_source_tables(
    source_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    structured_service: StructuredService = Depends(get_structured_service),
) -> PaginatedResponse[StructuredTableResponse]:
    items, total = structured_service.list_for_source(str(source_id), offset=offset, limit=limit)
    return PaginatedResponse(
        items=[StructuredTableResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/{source_id}/structured-index", response_model=StructuredIndexResponse)
def index_source_structured_tables(
    source_id: UUID,
    payload: StructuredIndexRequest | None = None,
    table_search_service: TableSearchService = Depends(get_table_search_service),
) -> StructuredIndexResponse:
    req = payload or StructuredIndexRequest()
    res = table_search_service.index_source_tables(str(source_id), force_reindex=req.force_reindex)
    return StructuredIndexResponse(**res)


@router.post(
    "/{source_id}/transcribe",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def transcribe_audio_source(
    source_id: UUID,
    payload: AudioTranscribeRequest | None = None,
    audio_service: AudioService = Depends(get_audio_service),
) -> JobResponse:
    req = payload or AudioTranscribeRequest()
    job = audio_service.queue_transcription(
        source_id=str(source_id),
        language=req.language,
        priority=req.priority,
    )
    return JobResponse.model_validate(job)


@router.get("/{source_id}/audio", response_model=AudioAssetResponse)
def get_source_audio_metadata(
    source_id: UUID,
    audio_service: AudioService = Depends(get_audio_service),
) -> AudioAssetResponse:
    return AudioAssetResponse(**audio_service.get_source_audio(str(source_id)))


@router.get("/{source_id}/transcript", response_model=AudioTranscriptResponse)
def get_source_audio_transcript(
    source_id: UUID,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    audio_service: AudioService = Depends(get_audio_service),
) -> AudioTranscriptResponse:
    return AudioTranscriptResponse(
        **audio_service.get_source_transcript(str(source_id), offset=offset, limit=limit)
    )


@router.get("/{source_id}/video", response_model=VideoAssetResponse)
def get_source_video_metadata(
    source_id: UUID,
    video_service: VideoService = Depends(get_video_service),
) -> VideoAssetResponse:
    return VideoAssetResponse(**video_service.get_source_video(str(source_id)))


@router.get("/{source_id}/video/frames", response_model=PaginatedResponse[VideoFrameResponse])
def list_source_video_frames(
    source_id: UUID,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    video_service: VideoService = Depends(get_video_service),
) -> PaginatedResponse[VideoFrameResponse]:
    items, total = video_service.list_source_frames(str(source_id), offset=offset, limit=limit)
    return PaginatedResponse(
        items=[VideoFrameResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )
