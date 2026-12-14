import { apiRequest } from './client';
import type {
  AudioSearchResponse,
  HybridSearchResponse,
  SemanticSearchResponse,
  TableSearchResponse,
  VideoSearchResponse,
  VisualSearchResponse,
} from './types';

export function searchHybrid(payload: {
  query: string;
  mode?: 'auto' | 'hybrid' | 'dense' | 'lexical';
  top_k?: number;
  knowledge_base_id?: string | null;
  include_visual?: boolean;
  include_tables?: boolean;
  require_kb_scope?: boolean;
}) {
  return apiRequest<HybridSearchResponse>('/search/hybrid', {
    method: 'POST',
    body: {
      query: payload.query,
      mode: payload.mode ?? 'hybrid',
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      include_visual: payload.include_visual ?? false,
      include_tables: payload.include_tables ?? false,
      require_kb_scope: payload.require_kb_scope ?? Boolean(payload.knowledge_base_id),
    },
  });
}

export function searchSemantic(payload: {
  query: string;
  mode?: 'dense' | 'hybrid' | 'lexical';
  top_k?: number;
  knowledge_base_id?: string | null;
}) {
  return apiRequest<SemanticSearchResponse>('/search/semantic', {
    method: 'POST',
    body: {
      query: payload.query,
      mode: payload.mode ?? 'dense',
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      require_kb_scope: Boolean(payload.knowledge_base_id),
    },
  });
}

export function searchVisualText(payload: {
  query: string;
  top_k?: number;
  knowledge_base_id?: string | null;
}) {
  return apiRequest<VisualSearchResponse>('/search/visual/text', {
    method: 'POST',
    body: {
      query: payload.query,
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      require_kb_scope: Boolean(payload.knowledge_base_id),
    },
  });
}

export function searchVisualByImage(params: {
  file: File;
  knowledge_base_id?: string | null;
  top_k?: number;
}) {
  const form = new FormData();
  form.append('file', params.file);
  if (params.knowledge_base_id) {
    form.append('knowledge_base_id', params.knowledge_base_id);
    form.append('require_kb_scope', 'true');
  }
  form.append('top_k', String(params.top_k ?? 8));
  return apiRequest<VisualSearchResponse>('/search/visual/image', {
    method: 'POST',
    body: form,
  });
}

export function searchTables(payload: {
  query: string;
  top_k?: number;
  knowledge_base_id?: string | null;
}) {
  return apiRequest<TableSearchResponse>('/search/tables', {
    method: 'POST',
    body: {
      query: payload.query,
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      require_kb_scope: Boolean(payload.knowledge_base_id),
    },
  });
}

export function searchAudio(payload: {
  query: string;
  top_k?: number;
  knowledge_base_id?: string | null;
}) {
  return apiRequest<AudioSearchResponse>('/search/audio', {
    method: 'POST',
    body: {
      query: payload.query,
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      require_kb_scope: Boolean(payload.knowledge_base_id),
    },
  });
}

export function searchVideo(payload: {
  query: string;
  top_k?: number;
  knowledge_base_id?: string | null;
}) {
  return apiRequest<VideoSearchResponse>('/search/video', {
    method: 'POST',
    body: {
      query: payload.query,
      top_k: payload.top_k ?? 10,
      knowledge_base_id: payload.knowledge_base_id ?? null,
      require_kb_scope: Boolean(payload.knowledge_base_id),
    },
  });
}
