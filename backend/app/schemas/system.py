"""Pydantic schemas for health, readiness, and system telemetry endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    env: str
    timestamp_utc: str


class ReadinessResponse(BaseModel):
    ready: bool
    database: dict[str, Any]
    resource_state: str
    supported_job_types: list[str]
    timestamp_utc: str


class ResourceResponse(BaseModel):
    state: str
    allowed: bool
    primary_reason_code: str
    primary_explanation: str
    cancellation_recommended: bool
    warnings: list[str]
    active_heavy_workers: int
    max_heavy_workers: int
    phase_budget_exceeded: bool
    reading: dict[str, Any] | None
    process_tree: dict[str, Any] = {}
    thresholds: dict[str, Any]
    recent_events: list[dict[str, Any]]


class StorageResponse(BaseModel):
    snapshot: dict[str, Any]
    usage_by_category: dict[str, Any] = {}
    stale_candidates_count: int


class ModelsResponse(BaseModel):
    cache_accounting: dict[str, Any]
    models: list[dict[str, Any]]


class WorkersResponse(BaseModel):
    active_workers: list[dict[str, Any]]
    active_count: int
    tracked_process_count: int
    max_heavy_workers: int
    process_tree: dict[str, Any] = {}
    recent_workers: list[dict[str, Any]]
