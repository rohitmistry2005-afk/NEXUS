import type { ApiErrorPayload } from './types';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || '/api/v1'
).replace(/\/+$/, '');

const SESSION_TOKEN_KEY = 'nexus_session_api_token';
let inMemoryToken: string | null = null;

export function getSessionApiToken(): string | null {
  if (inMemoryToken) return inMemoryToken;
  try {
    const stored = window.sessionStorage?.getItem(SESSION_TOKEN_KEY);
    return stored && stored.trim() ? stored.trim() : null;
  } catch {
    return null;
  }
}

export function setSessionApiToken(token: string | null): void {
  const cleaned = token && token.trim() ? token.trim() : null;
  inMemoryToken = cleaned;
  try {
    if (cleaned) {
      window.sessionStorage?.setItem(SESSION_TOKEN_KEY, cleaned);
    } else {
      window.sessionStorage?.removeItem(SESSION_TOKEN_KEY);
    }
  } catch {
    // Fallback cleanly to in-memory storage
  }
}

export function clearSessionApiToken(): void {
  setSessionApiToken(null);
}

export function getAuthHeaders(): Record<string, string> {
  const token = getSessionApiToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export class NexusApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly details: Record<string, unknown>;
  readonly correlationId: string | null;
  readonly retryAfterSeconds: number | null;

  constructor(
    status: number,
    payload: Partial<ApiErrorPayload> & { message?: string; retryAfterSeconds?: number | null }
  ) {
    super(payload.message || `HTTP ${status} request failed.`);
    this.name = 'NexusApiError';
    this.status = status;
    this.errorCode = payload.error_code || `HTTP_${status}`;
    this.details = payload.details || {};
    this.correlationId = payload.correlation_id ?? null;
    this.retryAfterSeconds = payload.retryAfterSeconds ?? null;
  }
}

export function buildApiUrl(
  path: string,
  query?: Record<string, string | number | boolean | undefined | null>
): string {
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

export async function parseErrorResponse(response: Response): Promise<NexusApiError> {
  const correlationHeader = response.headers.get('X-Correlation-ID');
  const retryRaw = response.headers.get('Retry-After');
  const retryParsed = retryRaw && /^\d+$/.test(retryRaw.trim()) ? Number(retryRaw.trim()) : null;

  let data: Partial<ApiErrorPayload> = {};
  try {
    data = (await response.json()) as Partial<ApiErrorPayload>;
  } catch {
    data = {};
  }

  let friendlyMessage = data.message || response.statusText || `Request failed (${response.status}).`;
  if (response.status === 401) {
    friendlyMessage = `Authentication required (401): configure a valid session API token in System & Privacy. ${data.message || ''}`.trim();
  } else if (response.status === 403) {
    friendlyMessage = `Access forbidden (403): ${data.message || 'Insufficient scope or external policy disabled.'}`;
  } else if (response.status === 429) {
    const retryNote = retryParsed !== null ? ` Retry after ${retryParsed}s.` : '';
    friendlyMessage = `Rate limit exceeded (429):${retryNote} ${data.message || ''}`.trim();
  }

  return new NexusApiError(response.status, {
    error_code: data.error_code || `HTTP_${response.status}`,
    message: friendlyMessage,
    details: data.details || {},
    correlation_id: data.correlation_id ?? correlationHeader,
    retryAfterSeconds: retryParsed,
  });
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
    ...getAuthHeaders(),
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
