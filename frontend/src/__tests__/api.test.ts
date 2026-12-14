import { describe, expect, it, vi } from 'vitest';
import { apiRequest, buildApiUrl, NexusApiError } from '../api/client';
import { parseSseBlock, sanitizeChatPayload, streamChatTurn } from '../api/chat';
import type { SseEnvelope } from '../api/types';

describe('NEXUS Frontend API & SSE Layer', () => {
  it('builds URLs cleanly with query parameters and omits nulls', () => {
    const url = buildApiUrl('/sources', {
      knowledge_base_id: 'kb-1',
      limit: 20,
      status: undefined,
      empty: '',
    });
    expect(url).toBe('/api/v1/sources?knowledge_base_id=kb-1&limit=20');
  });

  it('parses structured FastAPI ErrorResponse into NexusApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error_code: 'TOKEN_LIMIT_EXCEEDED',
            message: 'Query exceeded safe token limit.',
            details: { limit: 256 },
            correlation_id: 'corr-123',
          }),
          { status: 422, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );

    await expect(apiRequest('/search/semantic', { method: 'POST', body: { query: 'x' } })).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof NexusApiError &&
        err.status === 422 &&
        err.errorCode === 'TOKEN_LIMIT_EXCEEDED' &&
        err.correlationId === 'corr-123'
    );
  });

  it('enforces local privacy default in sanitizeChatPayload unless explicitly authorized', () => {
    const blocked = sanitizeChatPayload({
      knowledge_base_id: 'kb-1',
      question: 'Summarize findings',
      provider: 'gemini',
      allow_external_generation: false,
      allow_external_visual_generation: true,
    });
    expect(blocked.provider).toBe('local');
    expect(blocked.allow_external_generation).toBe(false);
    expect(blocked.allow_external_visual_generation).toBe(false);

    const optedIn = sanitizeChatPayload({
      knowledge_base_id: 'kb-1',
      question: 'Summarize findings',
      provider: 'gemini',
      allow_external_generation: true,
      allow_external_visual_generation: true,
    });
    expect(optedIn.provider).toBe('gemini');
    expect(optedIn.allow_external_generation).toBe(true);
    expect(optedIn.allow_external_visual_generation).toBe(true);
  });

  it('parses SSE blocks and consumes full streaming chat turn cleanly', async () => {
    const rawBlock =
      'event: text_delta\ndata: {"event":"text_delta","request_id":"req-1","sequence":2,"timestamp_utc":"2026-12-14T10:00:00Z","payload":{"delta":"Verified [1]."}}\n\n';
    const parsed = parseSseBlock(rawBlock);
    expect(parsed?.event).toBe('text_delta');
    expect(parsed?.payload.delta).toBe('Verified [1].');

    const encoder = new TextEncoder();
    const ssePayload =
      'event: start\ndata: {"event":"start","request_id":"req-1","sequence":1,"timestamp_utc":"t","payload":{"knowledge_base_id":"kb-1"}}\n\n' +
      rawBlock +
      'event: citation\ndata: {"event":"citation","request_id":"req-1","sequence":3,"timestamp_utc":"t","payload":{"citation_id":"cit-1","evidence_id":"[1]","source_id":"src-1","filename":"guide.pdf"}}\n\n' +
      'event: completed\ndata: {"event":"completed","request_id":"req-1","sequence":4,"timestamp_utc":"t","payload":{"conversation_id":"conv-1","status":"COMPLETED","provider":"local","external_data_transmitted":false}}\n\n';

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(ssePayload));
        controller.close();
      },
    });

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(stream, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      )
    );

    const received: SseEnvelope[] = [];
    await streamChatTurn(
      { knowledge_base_id: 'kb-1', question: 'What is NEXUS?' },
      (ev) => received.push(ev)
    );

    expect(received.map((e) => e.event)).toEqual(['start', 'text_delta', 'citation', 'completed']);
    expect(received[2].payload.filename).toBe('guide.pdf');
    expect(received[3].payload.external_data_transmitted).toBe(false);
  });
});
