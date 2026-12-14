import { apiRequest, buildApiUrl } from './client';
import type {
  AnalyticalQueryRun,
  AudioAssetItem,
  AudioTranscriptItem,
  OcrResultItem,
  PaginatedResponse,
  StructuredRowItem,
  StructuredTableItem,
  VideoAssetItem,
  VideoFrameItem,
  VisualAssetItem,
} from './types';

export function listSourceOcr(sourceId: string) {
  return apiRequest<OcrResultItem[]>(`/sources/${sourceId}/ocr`);
}

export function listSourceVisualAssets(sourceId: string, limit = 50) {
  return apiRequest<PaginatedResponse<VisualAssetItem>>(`/sources/${sourceId}/visual-assets`, {
    query: { limit, offset: 0 },
  });
}

export function getVisualAssetImageUrl(assetId: string, thumbnail = false): string {
  return buildApiUrl(`/visual-assets/${assetId}/image`, { thumbnail });
}

export function listSourceTables(sourceId: string, limit = 50) {
  return apiRequest<PaginatedResponse<StructuredTableItem>>(`/sources/${sourceId}/tables`, {
    query: { limit, offset: 0 },
  });
}

export function getStructuredTableRows(tableId: string, limit = 100, offset = 0) {
  return apiRequest<PaginatedResponse<StructuredRowItem>>(`/tables/${tableId}/rows`, {
    query: { limit, offset },
  });
}

export function queryStructuredTable(tableId: string, question: string) {
  return apiRequest<AnalyticalQueryRun>(`/tables/${tableId}/query`, {
    method: 'POST',
    body: { question },
  });
}

export function getSourceAudio(sourceId: string) {
  return apiRequest<AudioAssetItem>(`/sources/${sourceId}/audio`);
}

export function getSourceTranscript(sourceId: string, limit = 200, offset = 0) {
  return apiRequest<AudioTranscriptItem>(`/sources/${sourceId}/transcript`, {
    query: { limit, offset },
  });
}

export function getSourceVideo(sourceId: string) {
  return apiRequest<VideoAssetItem>(`/sources/${sourceId}/video`);
}

export function listSourceVideoFrames(sourceId: string, limit = 200, offset = 0) {
  return apiRequest<PaginatedResponse<VideoFrameItem>>(`/sources/${sourceId}/video/frames`, {
    query: { limit, offset },
  });
}
