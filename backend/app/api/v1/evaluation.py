"""Phase 14 Evaluation API endpoints for listing, inspecting & comparing experiment runs."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_evaluation_service
from backend.app.schemas.evaluation import (
    ExperimentCompareRequest,
    ExperimentRunDetailSchema,
    ExperimentRunListResponse,
    RegressionComparisonResponse,
)
from backend.app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.get("/runs", response_model=ExperimentRunListResponse)
def list_experiment_runs(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> ExperimentRunListResponse:
    res = evaluation_service.list_runs(offset=offset, limit=limit)
    return ExperimentRunListResponse.model_validate(res)


@router.get("/runs/{run_id}", response_model=ExperimentRunDetailSchema)
def get_experiment_run(
    run_id: UUID,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> ExperimentRunDetailSchema:
    res = evaluation_service.get_run_detail(str(run_id))
    return ExperimentRunDetailSchema.model_validate(res)


@router.get("/baseline", response_model=ExperimentRunDetailSchema)
def get_baseline_experiment_run(
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> ExperimentRunDetailSchema:
    res = evaluation_service.get_baseline()
    return ExperimentRunDetailSchema.model_validate(res)


@router.post("/compare", response_model=RegressionComparisonResponse)
def compare_experiment_runs(
    body: ExperimentCompareRequest,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> RegressionComparisonResponse:
    comp = evaluation_service.compare_runs(
        baseline_run_id=body.baseline_run_id,
        candidate_run_id=body.candidate_run_id,
        quality_tolerance=body.quality_tolerance,
        latency_regression_pct=body.latency_regression_pct,
    )
    return RegressionComparisonResponse.model_validate(comp.to_dict())
