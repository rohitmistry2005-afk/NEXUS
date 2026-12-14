"""Typed contracts for NEXUS Phase 14 Unified Experiments & Benchmarking Framework."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal


class ExperimentSuiteName(StrEnum):
    """Canonical subsystem experiment and benchmark suites."""

    RETRIEVAL = "RETRIEVAL"
    HYBRID_RETRIEVAL = "HYBRID_RETRIEVAL"
    RAG_GROUNDING = "RAG_GROUNDING"
    NUMERICAL_REASONING = "NUMERICAL_REASONING"
    OCR = "OCR"
    AUDIO_ASR = "AUDIO_ASR"
    VIDEO_INTELLIGENCE = "VIDEO_INTELLIGENCE"
    ML_ROUTING = "ML_ROUTING"
    KNOWLEDGE_GRAPH = "KNOWLEDGE_GRAPH"
    MULTIMODAL_REASONING = "MULTIMODAL_REASONING"
    RESOURCE_PROFILE = "RESOURCE_PROFILE"
    FAILURE_RECOVERY = "FAILURE_RECOVERY"


@dataclass(frozen=True)
class ExperimentConfig:
    """Seed-locked experiment configuration with deterministic config digest."""

    run_name: str
    mode: Literal["fast", "full"] = "fast"
    seed: int = 42
    suites: list[ExperimentSuiteName] = field(default_factory=lambda: list(ExperimentSuiteName))
    git_commit_sha: str | None = None
    quality_regression_tolerance: float = 0.02
    latency_regression_pct: float = 25.0
    max_active_models: int = 1
    cpu_threads: int = 4

    @property
    def config_hash(self) -> str:
        payload = {
            "mode": self.mode,
            "seed": int(self.seed),
            "suites": sorted(s.value for s in self.suites),
            "quality_regression_tolerance": float(self.quality_regression_tolerance),
            "latency_regression_pct": float(self.latency_regression_pct),
            "max_active_models": int(self.max_active_models),
            "cpu_threads": int(self.cpu_threads),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "mode": self.mode,
            "seed": int(self.seed),
            "suites": [s.value for s in self.suites],
            "git_commit_sha": self.git_commit_sha,
            "config_hash": self.config_hash,
            "quality_regression_tolerance": float(self.quality_regression_tolerance),
            "latency_regression_pct": float(self.latency_regression_pct),
            "max_active_models": int(self.max_active_models),
            "cpu_threads": int(self.cpu_threads),
        }


@dataclass(frozen=True)
class MetricRecord:
    """Single measured subsystem metric with pass/fail threshold evaluation."""

    suite: ExperimentSuiteName
    metric_name: str
    value: float
    unit: str = "score"
    higher_is_better: bool = True
    threshold: float | None = None
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite.value,
            "metric_name": self.metric_name,
            "value": round(float(self.value), 6),
            "unit": self.unit,
            "higher_is_better": self.higher_is_better,
            "threshold": self.threshold,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ResourceSnapshot:
    """Process RAM, disk storage delta, CPU duration, & model residency telemetry."""

    peak_rss_mb: float
    start_rss_mb: float
    end_rss_mb: float
    cpu_duration_ms: float
    storage_bytes_before: int
    storage_bytes_after: int
    storage_delta_bytes: int
    loaded_neural_models_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_rss_mb": round(float(self.peak_rss_mb), 2),
            "start_rss_mb": round(float(self.start_rss_mb), 2),
            "end_rss_mb": round(float(self.end_rss_mb), 2),
            "cpu_duration_ms": round(float(self.cpu_duration_ms), 3),
            "storage_bytes_before": int(self.storage_bytes_before),
            "storage_bytes_after": int(self.storage_bytes_after),
            "storage_delta_bytes": int(self.storage_delta_bytes),
            "loaded_neural_models_count": int(self.loaded_neural_models_count),
        }


@dataclass(frozen=True)
class SuiteResult:
    """Aggregated outcome and execution time of one experiment suite."""

    suite_name: ExperimentSuiteName
    duration_ms: float
    metrics: list[MetricRecord]
    passed: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name.value,
            "duration_ms": round(float(self.duration_ms), 3),
            "metrics": [m.to_dict() for m in self.metrics],
            "passed": self.passed,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RegressionDelta:
    """Single regressed or improved metric comparison against a baseline run."""

    suite: str
    metric_name: str
    baseline_value: float
    candidate_value: float
    delta: float
    pct_change: float | None
    unit: str
    higher_is_better: bool
    status: Literal["REGRESSED", "IMPROVED", "UNCHANGED"]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "metric_name": self.metric_name,
            "baseline_value": round(float(self.baseline_value), 6),
            "candidate_value": round(float(self.candidate_value), 6),
            "delta": round(float(self.delta), 6),
            "pct_change": round(float(self.pct_change), 2) if self.pct_change is not None else None,
            "unit": self.unit,
            "higher_is_better": self.higher_is_better,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RegressionComparison:
    """Complete comparison report between a baseline run and a candidate run."""

    baseline_run_id: str
    candidate_run_id: str
    regressed_metrics: list[RegressionDelta] = field(default_factory=list)
    improved_metrics: list[RegressionDelta] = field(default_factory=list)
    unchanged_count: int = 0
    overall_passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "regressed_metrics": [r.to_dict() for r in self.regressed_metrics],
            "improved_metrics": [i.to_dict() for i in self.improved_metrics],
            "unchanged_count": int(self.unchanged_count),
            "overall_passed": self.overall_passed,
        }


@dataclass(frozen=True)
class ExperimentReport:
    """Unified Phase 14 experiment report across suites, resources, and baseline diff."""

    run_id: str
    timestamp_utc: str
    config: ExperimentConfig
    environment: dict[str, Any]
    suite_results: list[SuiteResult]
    resource_profile: ResourceSnapshot
    regression_comparison: RegressionComparison | None = None
    overall_passed: bool = True
    status: str = "COMPLETED"

    @property
    def all_metrics(self) -> list[MetricRecord]:
        return [m for sr in self.suite_results for m in sr.metrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp_utc": self.timestamp_utc,
            "status": self.status,
            "overall_passed": self.overall_passed,
            "config": self.config.to_dict(),
            "environment": dict(self.environment),
            "suite_results": [sr.to_dict() for sr in self.suite_results],
            "resource_profile": self.resource_profile.to_dict(),
            "regression_comparison": (
                self.regression_comparison.to_dict()
                if self.regression_comparison is not None
                else None
            ),
        }
