import { describe, expect, it, vi } from 'vitest';
import {
  apiRequest,
  buildApiUrl,
  clearSessionApiToken,
  NexusApiError,
  setSessionApiToken,
} from '../api/client';

describe('NEXUS Frontend Security & Auth Token Handling', () => {
  it('attaches Authorization Bearer header when configured and never embeds token in URL', async () => {
    setSessionApiToken('nexus-test-token-456');
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: 'ok' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: 'ok' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      );
    vi.stubGlobal('fetch', fetchMock);

    await apiRequest('/system/security-status');
    const [calledUrl, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(calledUrl).toBe(buildApiUrl('/system/security-status'));
    expect(calledUrl).not.toContain('nexus-test-token-456');
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer nexus-test-token-456');

    clearSessionApiToken();
    await apiRequest('/health');
    const [, secondInit] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect((secondInit.headers as Record<string, string>).Authorization).toBeUndefined();
  });

  it('surfaces actionable 401, 403, and 429 Retry-After errors cleanly', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ error_code: 'AUTHENTICATION_FAILED', message: 'Missing key' }), {
            status: 401,
            headers: { 'Content-Type': 'application/json' },
          })
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ error_code: 'INSUFFICIENT_SCOPE', message: 'Admin required' }), {
            status: 403,
            headers: { 'Content-Type': 'application/json' },
          })
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ error_code: 'API_RATE_LIMIT_EXCEEDED', message: 'Too fast' }), {
            status: 429,
            headers: { 'Content-Type': 'application/json', 'Retry-After': '12' },
          })
        )
    );

    await expect(apiRequest('/knowledge-bases')).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof NexusApiError &&
        err.status === 401 &&
        err.message.includes('Authentication required')
    );

    await expect(apiRequest('/vectors/reconcile', { method: 'POST' })).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof NexusApiError &&
        err.status === 403 &&
        err.message.includes('Access forbidden')
    );

    await expect(apiRequest('/search/hybrid', { method: 'POST', body: { query: 'x' } })).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof NexusApiError &&
        err.status === 429 &&
        err.retryAfterSeconds === 12 &&
        err.message.includes('Retry after 12s')
    );
  });
});
