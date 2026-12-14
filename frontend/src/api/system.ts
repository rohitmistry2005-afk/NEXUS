import { apiRequest } from './client';
import type {
  HealthResponse,
  ModelsResponse,
  ReadinessResponse,
  ResourceResponse,
  StorageResponse,
  VectorHealthResponse,
  VectorReconcileResponse,
  VectorStatsResponse,
  WorkersResponse,
} from './types';

export function getHealth(signal?: AbortSignal) {
  return apiRequest<HealthResponse>('/health', { signal });
}

export function getReadiness(signal?: AbortSignal) {
  return apiRequest<ReadinessResponse>('/health/ready', { signal });
}

export function getSystemResources(signal?: AbortSignal) {
  return apiRequest<ResourceResponse>('/system/resources', { signal });
}

export function getSystemStorage(signal?: AbortSignal) {
  return apiRequest<StorageResponse>('/system/storage', { signal });
}

export function getSystemModels(signal?: AbortSignal) {
  return apiRequest<ModelsResponse>('/system/models', { signal });
}

export function warmupModel(modelId: string) {
  return apiRequest<Record<string, unknown>>(`/system/models/${encodeURIComponent(modelId)}/warmup`, {
    method: 'POST',
  });
}

export function getSystemWorkers(signal?: AbortSignal) {
  return apiRequest<WorkersResponse>('/system/workers', { signal });
}

export function getRoutingStatus() {
  return apiRequest<Record<string, unknown>>('/routing/status');
}

export function getGenerationHealth() {
  return apiRequest<Record<string, unknown>>('/generation/health');
}

export function getGenerationProviders() {
  return apiRequest<Record<string, unknown>>('/generation/providers');
}

export function getVectorStats() {
  return apiRequest<VectorStatsResponse>('/vectors/stats');
}

export function getVectorHealth() {
  return apiRequest<VectorHealthResponse>('/vectors/health');
}

export function reconcileVectors(dryRun = true) {
  return apiRequest<VectorReconcileResponse>('/vectors/reconcile', {
    method: 'POST',
    body: { dry_run: dryRun },
  });
}

export function getSecurityStatus() {
  return apiRequest<Record<string, unknown>>('/system/security-status');
}
