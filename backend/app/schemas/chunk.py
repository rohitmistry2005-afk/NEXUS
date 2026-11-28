"""Pydantic schemas for Chunk inspection and provenance."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ChunkResponse(BaseModel):
    id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    primary_content_unit_id: UUID | None = None
    contributing_content_unit_ids: list[UUID] = Field(default_factory=list)
    sequence_index: int
    text: str
    token_count: int
    tokenizer_identifier: str
    tokenizer_version: str
    tokenizer_checksum: str | None = None
    content_generation: int = 1
    chunking_strategy: str
    chunking_version: str
    normalized_start_offset: int
    normalized_end_offset: int
    content_hash: str
    page_number: int | None = None
    heading_path_json: list[str]
    metadata_json: dict[str, Any]
    created_at: datetime
