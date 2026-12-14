import { apiRequest } from './client';
import type { KnowledgeBase, PaginatedResponse } from './types';

export function listKnowledgeBases(params?: {
  limit?: number;
  offset?: number;
  status?: string;
  signal?: AbortSignal;
}) {
  return apiRequest<PaginatedResponse<KnowledgeBase>>('/knowledge-bases', {
    query: {
      limit: params?.limit ?? 50,
      offset: params?.offset ?? 0,
      status: params?.status,
    },
    signal: params?.signal,
  });
}

export function createKnowledgeBase(payload: { name: string; description?: string }) {
  return apiRequest<KnowledgeBase>('/knowledge-bases', {
    method: 'POST',
    body: { name: payload.name, description: payload.description ?? '' },
  });
}

export function deleteKnowledgeBase(kbId: string) {
  return apiRequest<void>(`/knowledge-bases/${kbId}`, {
    method: 'DELETE',
  });
}
