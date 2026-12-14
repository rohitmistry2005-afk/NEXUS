import { apiRequest } from './client';
import type { IngestionJob, PaginatedResponse } from './types';

export function listJobs(params?: {
  knowledge_base_id?: string;
  source_id?: string;
  status?: string;
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}) {
  return apiRequest<PaginatedResponse<IngestionJob>>('/jobs', {
    query: {
      knowledge_base_id: params?.knowledge_base_id,
      source_id: params?.source_id,
      status: params?.status,
      limit: params?.limit ?? 25,
      offset: params?.offset ?? 0,
    },
    signal: params?.signal,
  });
}

export function cancelJob(jobId: string) {
  return apiRequest<{ id: string; status: string; cancellation_requested: boolean; message: string }>(
    `/jobs/${jobId}/cancel`,
    { method: 'POST' }
  );
}
