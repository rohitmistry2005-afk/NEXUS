"""Pydantic schemas for Source metadata registration, upload, and retrieval."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_METADATA_JSON_BYTES = 16384


class SourceCreate(BaseModel):
    knowledge_base_id: UUID
    original_filename: str = Field(..., min_length=1, max_length=255)
    relative_storage_path: str = Field(..., min_length=1, max_length=512)
    media_type: str = Field(..., min_length=1, max_length=128)
    file_size_bytes: int = Field(default=0, ge=0, le=10 * 1024 * 1024 * 1024)
    content_hash: str | None = Field(default=None, min_length=8, max_length=128)
    metadata_json: dict[str, Any] = Field(default_factory=dict)

    @field_validator("original_filename", "media_type")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("metadata_json")
    @classmethod
    def _check_metadata_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_METADATA_JSON_BYTES:
            raise ValueError(f"metadata_json exceeds {MAX_METADATA_JSON_BYTES} bytes limit.")
        return value


class SourceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_base_id: UUID
    original_filename: str
    stored_filename: str
    relative_storage_path: str
    media_type: str
    file_extension: str
    file_size_bytes: int
    content_hash: str | None
    status: str
    storage_verified: bool = False
    source_origin: str = "METADATA_ONLY"
    page_count: int | None = None
    content_unit_count: int = 0
    chunk_count: int = 0
    extracted_text_bytes: int = 0
    processing_version: str | None = None
    extraction_completeness: str | None = None
    ocr_required: bool = False
    ocr_pages_json: list[int] | None = None
    processing_warnings_json: list[str] | None = None
    processed_at: datetime | None = None
    content_generation: int = 0
    chunking_config_hash: str | None = None
    metadata_json: dict[str, Any]
    error_message: str | None
    created_at: datetime
    updated_at: datetime
