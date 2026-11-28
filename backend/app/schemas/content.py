"""Pydantic schemas for ContentUnit inspection."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ContentUnitResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    unit_type: str
    sequence_index: int
    raw_text: str
    normalized_text: str
    page_number: int | None = None
    paragraph_index: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    heading_path_json: list[str]
    bounding_box_json: list[float] | None = None
    metadata_json: dict[str, Any]
    extraction_status: str
    processor_version: str
    created_at: datetime
    updated_at: datetime
