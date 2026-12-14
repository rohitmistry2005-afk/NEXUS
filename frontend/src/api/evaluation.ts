import { apiRequest } from './client';
import type {
  ExperimentRunDetail,
  ExperimentRunListResponse,
  RegressionComparisonResponse,
} from './types';

export function listEvaluationRuns(limit = 20, offset = 0) {
  return apiRequest<ExperimentRunListResponse>('/evaluation/runs', {
    query: { limit, offset },
  });
}

export function getEvaluationRun(runId: string) {
  return apiRequest<ExperimentRunDetail>(`/evaluation/runs/${runId}`);
}

export function getEvaluationBaseline() {
  return apiRequest<ExperimentRunDetail>('/evaluation/baseline');
}

export function compareEvaluationRuns(payload: {
  baseline_run_id?: string | null;
  candidate_run_id: string;
  quality_tolerance?: number;
  latency_regression_pct?: number;
}) {
  return apiRequest<RegressionComparisonResponse>('/evaluation/compare', {
    method: 'POST',
    body: payload,
  });
}
