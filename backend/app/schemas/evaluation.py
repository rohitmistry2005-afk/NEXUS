"""Pydantic API schemas for Phase 14 evaluation runs & baseline regression comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExperimentMetricSchema(BaseModel):
    id: str
    suite_name: str
    metric_name: str
    metric_value: float
    unit: str
    higher_is_better: bool
    threshold: float | None = None
    passed: bool


class ExperimentRunSummarySchema(BaseModel):
    id: str
    run_name: str
    git_commit_sha: str | None = None
    seed: int
    config_hash: str
    suites: list[str]
    status: str
    overall_passed: bool
    peak_rss_mb: float
    storage_bytes: int
    total_duration_ms: float
    is_baseline: bool
    created_at: str
    completed_at: str | None = None


class ExperimentRunDetailSchema(ExperimentRunSummarySchema):
    metrics: list[ExperimentMetricSchema] = Field(default_factory=list)


class ExperimentRunListResponse(BaseModel):
    runs: list[ExperimentRunSummarySchema]
    total_returned: int


class ExperimentCompareRequest(BaseModel):
    baseline_run_id: str | None = None
    candidate_run_id: str = Field(..., min_length=1, max_length=64)
    quality_tolerance: float | None = Field(default=None, ge=0.0, le=0.5)
    latency_regression_pct: float | None = Field(default=None, ge=0.0, le=500.0)


class RegressionDeltaSchema(BaseModel):
    suite: str
    metric_name: str
    baseline_value: float
    candidate_value: float
    delta: float
    pct_change: float | None = None
    unit: str
    higher_is_better: bool
    status: Literal["REGRESSED", "IMPROVED", "UNCHANGED"]
    reason: str


class RegressionComparisonResponse(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    regressed_metrics: list[RegressionDeltaSchema]
    improved_metrics: list[RegressionDeltaSchema]
    unchanged_count: int
    overall_passed: bool
