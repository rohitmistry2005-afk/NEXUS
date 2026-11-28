"""Pydantic schemas for document upload, ingestion triggering, reprocessing, and previews."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class UploadSourceResponse(BaseModel):
    source_id: UUID
    knowledge_base_id: UUID
    original_filename: str
    media_type: str
    file_extension: str
    file_size_bytes: int
    content_hash: str
    status: str
    storage_verified: bool
    source_origin: str
    content_generation: int = 0
    chunking_config_hash: str | None = None
    page_count: int | None = None
    ingestion_job_id: UUID | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime


class IngestRequest(BaseModel):
    priority: int = Field(default=5, ge=1, le=10)


class ReprocessRequest(BaseModel):
    priority: int = Field(default=5, ge=1, le=10)
    confirm_replace: bool = True


class SourceProcessingResponse(BaseModel):
    source_id: UUID
    knowledge_base_id: UUID
    status: str
    storage_verified: bool
    source_origin: str
    content_generation: int = 0
    chunking_config_hash: str | None = None
    page_count: int | None = None
    content_unit_count: int = 0
    chunk_count: int = 0
    extracted_text_bytes: int = 0
    processing_version: str | None = None
    extraction_completeness: str | None = None
    ocr_required: bool = False
    ocr_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    processed_at: datetime | None = None
    latest_job_id: UUID | None = None
    latest_job_status: str | None = None


class SourcePreviewResponse(BaseModel):
    source_id: UUID
    status: str
    preview_text: str
    returned_chars: int
    total_extracted_bytes: int
    truncated: bool
