import { apiRequest } from './client';
import type {
  GraphEntityListResponse,
  GraphNeighborsResponse,
  GraphQueryResponse,
  GraphStatsResponse,
} from './types';

export function getGraphStats(knowledgeBaseId?: string) {
  return apiRequest<GraphStatsResponse>('/graph/stats', {
    query: { knowledge_base_id: knowledgeBaseId },
  });
}

export function listGraphEntities(params: {
  knowledge_base_id: string;
  entity_type?: string;
  q?: string;
  limit?: number;
  offset?: number;
}) {
  return apiRequest<GraphEntityListResponse>('/graph/entities', {
    query: {
      knowledge_base_id: params.knowledge_base_id,
      entity_type: params.entity_type,
      q: params.q,
      limit: params.limit ?? 50,
      offset: params.offset ?? 0,
    },
  });
}

export function getEntityNeighbors(params: {
  entityId: string;
  knowledge_base_id?: string;
  max_hops?: number;
}) {
  return apiRequest<GraphNeighborsResponse>(`/graph/entities/${params.entityId}/neighbors`, {
    query: {
      knowledge_base_id: params.knowledge_base_id,
      max_hops: params.max_hops ?? 2,
    },
  });
}

export function queryGraph(payload: {
  query: string;
  knowledge_base_id: string;
  max_hops?: number;
  top_k?: number;
}) {
  return apiRequest<GraphQueryResponse>('/graph/query', {
    method: 'POST',
    body: {
      query: payload.query,
      knowledge_base_id: payload.knowledge_base_id,
      max_hops: payload.max_hops ?? 2,
      top_k: payload.top_k ?? 8,
    },
  });
}
