import { apiRequest, buildApiUrl } from './client';
import type {
  ChunkItem,
  ContentUnitItem,
  EmbedJobResponse,
  IngestionJob,
  PaginatedResponse,
  SourceIndexStatus,
  SourceItem,
  SourcePreviewResponse,
  SourceProcessingResponse,
  UploadSourceResponse,
} from './types';

export function listSources(params?: {
  knowledge_base_id?: string;
  status?: string;
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}) {
  return apiRequest<PaginatedResponse<SourceItem>>('/sources', {
    query: {
      knowledge_base_id: params?.knowledge_base_id,
      status: params?.status,
      limit: params?.limit ?? 50,
      offset: params?.offset ?? 0,
    },
    signal: params?.signal,
  });
}

export function uploadSource(params: {
  knowledgeBaseId: string;
  file: File;
  autoIngest?: boolean;
  signal?: AbortSignal;
}) {
  const form = new FormData();
  form.append('knowledge_base_id', params.knowledgeBaseId);
  form.append('auto_ingest', String(params.autoIngest ?? true));
  form.append('file', params.file);
  return apiRequest<UploadSourceResponse>('/sources/upload', {
    method: 'POST',
    body: form,
    signal: params.signal,
  });
}

export function ingestSource(sourceId: string, priority = 5) {
  return apiRequest<IngestionJob>(`/sources/${sourceId}/ingest`, {
    method: 'POST',
    body: { priority },
  });
}

export function reprocessSource(sourceId: string, priority = 5) {
  return apiRequest<IngestionJob>(`/sources/${sourceId}/reprocess`, {
    method: 'POST',
    body: { priority, confirm_replace: true },
  });
}

export function embedSource(sourceId: string, forceReindex = false) {
  return apiRequest<EmbedJobResponse>(`/sources/${sourceId}/embed`, {
    method: 'POST',
    body: { force_reindex: forceReindex, priority: 5 },
  });
}

export function visualIndexSource(sourceId: string, forceReindex = false) {
  return apiRequest<EmbedJobResponse>(`/sources/${sourceId}/visual-index`, {
    method: 'POST',
    body: { force_reindex: forceReindex, priority: 5 },
  });
}

export function triggerSourceOcr(sourceId: string, strategy: 'auto' | 'document_scan' | 'scene_text' = 'auto') {
  return apiRequest<IngestionJob>(`/sources/${sourceId}/ocr`, {
    method: 'POST',
    body: { strategy, priority: 5 },
  });
}

export function transcribeAudioSource(sourceId: string, language?: string) {
  return apiRequest<IngestionJob>(`/sources/${sourceId}/transcribe`, {
    method: 'POST',
    body: { language: language || null, priority: 5 },
  });
}

export function deleteSource(sourceId: string) {
  return apiRequest<void>(`/sources/${sourceId}`, {
    method: 'DELETE',
  });
}

export function getSourceProcessing(sourceId: string) {
  return apiRequest<SourceProcessingResponse>(`/sources/${sourceId}/processing`);
}

export function getSourceIndexStatus(sourceId: string) {
  return apiRequest<SourceIndexStatus>(`/sources/${sourceId}/index-status`);
}

export function getSourcePreview(sourceId: string, maxChars = 4000) {
  return apiRequest<SourcePreviewResponse>(`/sources/${sourceId}/preview`, {
    query: { max_chars: maxChars },
  });
}

export function listSourceChunks(sourceId: string, limit = 100, offset = 0) {
  return apiRequest<PaginatedResponse<ChunkItem>>(`/sources/${sourceId}/chunks`, {
    query: { limit, offset },
  });
}

export function listSourceContent(sourceId: string, limit = 50, offset = 0) {
  return apiRequest<PaginatedResponse<ContentUnitItem>>(`/sources/${sourceId}/content`, {
    query: { limit, offset },
  });
}

export function getSourceMediaUrl(sourceId: string): string {
  return buildApiUrl(`/sources/${sourceId}/media`);
}
