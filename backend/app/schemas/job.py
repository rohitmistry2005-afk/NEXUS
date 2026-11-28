"""Pydantic schemas for IngestionJob endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_PAYLOAD_JSON_BYTES = 65536


class JobCreate(BaseModel):
    knowledge_base_id: UUID
    source_id: UUID | None = None
    job_type: str = Field(..., min_length=1, max_length=64)
    priority: int = Field(default=5, ge=1, le=10)
    max_attempts: int = Field(default=3, ge=1, le=10)
    payload_json: dict[str, Any] = Field(default_factory=dict)

    @field_validator("job_type")
    @classmethod
    def _strip_job_type(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("job_type cannot be blank.")
        return cleaned

    @field_validator("payload_json")
    @classmethod
    def _check_payload_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_PAYLOAD_JSON_BYTES:
            raise ValueError(f"payload_json exceeds {MAX_PAYLOAD_JSON_BYTES} bytes limit.")
        return value


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_base_id: UUID
    source_id: UUID | None
    job_type: str
    status: str
    priority: int
    progress: int = Field(ge=0, le=100)
    payload_json: dict[str, Any]
    result_json: dict[str, Any] | None
    error_message: str | None
    attempt_count: int
    max_attempts: int
    cancellation_requested: bool
    worker_id: str | None
    heartbeat_at: datetime | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    updated_at: datetime


class JobCancelResponse(BaseModel):
    id: UUID
    status: str
    cancellation_requested: bool
    message: str
