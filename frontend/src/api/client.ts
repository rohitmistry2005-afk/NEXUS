import type { ApiErrorPayload } from './types';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || '/api/v1'
).replace(/\/+$/, '');

export class NexusApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly details: Record<string, unknown>;
  readonly correlationId: string | null;

  constructor(
    status: number,
    payload: Partial<ApiErrorPayload> & { message?: string }
  ) {
    super(payload.message || `HTTP ${status} request failed.`);
    this.name = 'NexusApiError';
    this.status = status;
    this.errorCode = payload.error_code || `HTTP_${status}`;
    this.details = payload.details || {};
    this.correlationId = payload.correlation_id ?? null;
  }
}

export function buildApiUrl(path: string, query?: Record<string, string | number | boolean | undefined | null>): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const base = `${API_BASE_URL}${normalizedPath}`;
  if (!query) return base;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== '') {
      params.set(key, String(value));
    }
  }
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

async function parseErrorResponse(response: Response): Promise<NexusApiError> {
  const correlationHeader = response.headers.get('X-Correlation-ID');
  try {
    const data = (await response.json()) as Partial<ApiErrorPayload>;
    return new NexusApiError(response.status, {
      error_code: data.error_code || `HTTP_${response.status}`,
      message: data.message || response.statusText || 'Request failed.',
      details: data.details || {},
      correlation_id: data.correlation_id ?? correlationHeader,
    });
  } catch {
    return new NexusApiError(response.status, {
      error_code: `HTTP_${response.status}`,
      message: response.statusText || `Request failed with status ${response.status}`,
      details: {},
      correlation_id: correlationHeader,
    });
  }
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE';
  body?: unknown;
  query?: Record<string, string | number | boolean | undefined | null>;
  signal?: AbortSignal;
  headers?: Record<string, string>;
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, query, signal, headers = {} } = options;
  const url = buildApiUrl(path, query);
  const requestHeaders: Record<string, string> = {
    Accept: 'application/json',
    ...headers,
  };

  let serializedBody: BodyInit | undefined;
  if (body instanceof FormData) {
    serializedBody = body;
  } else if (body !== undefined) {
    requestHeaders['Content-Type'] = 'application/json';
    serializedBody = JSON.stringify(body);
  }

  const response = await fetch(url, {
    method,
    headers: requestHeaders,
    body: serializedBody,
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}
