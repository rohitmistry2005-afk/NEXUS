import { apiRequest, buildApiUrl, NexusApiError } from './client';
import type {
  ChatMessage,
  ChatRequest,
  ChatResponse,
  CitationDetail,
  Conversation,
  PaginatedResponse,
  ReasoningVerifyResponse,
  RoutingDecisionResponse,
  SseEnvelope,
} from './types';

export function listConversations(knowledgeBaseId?: string, limit = 50) {
  return apiRequest<PaginatedResponse<Conversation>>('/conversations', {
    query: { knowledge_base_id: knowledgeBaseId, limit, offset: 0 },
  });
}

export function createConversation(knowledgeBaseId: string, title = 'New Conversation') {
  return apiRequest<Conversation>('/conversations', {
    method: 'POST',
    body: { knowledge_base_id: knowledgeBaseId, title },
  });
}

export function deleteConversation(conversationId: string) {
  return apiRequest<void>(`/conversations/${conversationId}`, {
    method: 'DELETE',
  });
}

export function listConversationMessages(conversationId: string, limit = 100) {
  return apiRequest<PaginatedResponse<ChatMessage>>(`/conversations/${conversationId}/messages`, {
    query: { limit, offset: 0 },
  });
}

export function getCitationDetail(citationId: string) {
  return apiRequest<CitationDetail>(`/citations/${citationId}`);
}

export function sendChatTurn(payload: ChatRequest, signal?: AbortSignal) {
  return apiRequest<ChatResponse>('/chat', {
    method: 'POST',
    body: sanitizeChatPayload(payload),
    signal,
  });
}

export function cancelChatGeneration(requestId: string, conversationId?: string | null) {
  return apiRequest<Record<string, unknown>>('/chat/cancel', {
    method: 'POST',
    body: { request_id: requestId, conversation_id: conversationId ?? null },
  });
}

export function analyzeRouting(payload: {
  query: string;
  knowledge_base_id?: string | null;
  explicit_retrieval_mode?: 'auto' | 'hybrid' | 'dense' | 'lexical' | null;
  top_k?: number;
}) {
  return apiRequest<RoutingDecisionResponse>('/routing/analyze', {
    method: 'POST',
    body: payload,
  });
}

export function verifyCrossModalReasoning(payload: {
  query: string;
  knowledge_base_id: string;
  retrieval_mode?: string;
  top_k?: number;
  include_visual?: boolean;
  include_structured?: boolean;
  include_audio?: boolean;
  include_video?: boolean;
  include_graph?: boolean;
}) {
  return apiRequest<ReasoningVerifyResponse>('/reasoning/verify', {
    method: 'POST',
    body: payload,
  });
}

/** Ensures external transmission remains disabled unless explicitly opted in. */
export function sanitizeChatPayload(payload: ChatRequest): ChatRequest {
  const allowExternal = Boolean(payload.allow_external_generation);
  return {
    ...payload,
    provider: allowExternal && payload.provider === 'gemini' ? 'gemini' : 'local',
    allow_external_generation: allowExternal,
    allow_external_visual_generation: allowExternal ? Boolean(payload.allow_external_visual_generation) : false,
    allow_external_structured_generation: allowExternal ? Boolean(payload.allow_external_structured_generation) : false,
    allow_external_audio_transcript_generation: allowExternal ? Boolean(payload.allow_external_audio_transcript_generation) : false,
    allow_external_video_generation: allowExternal ? Boolean(payload.allow_external_video_generation) : false,
  };
}

/** Parses one SSE data block into a structured SseEnvelope if valid JSON. */
export function parseSseBlock(block: string): SseEnvelope | null {
  const lines = block.split(/\r?\n/);
  let eventName = '';
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  const rawJson = dataLines.join('\n');
  const parsed = JSON.parse(rawJson) as SseEnvelope;
  return {
    ...parsed,
    event: parsed.event || eventName || 'message',
  };
}

export async function streamChatTurn(
  payload: ChatRequest,
  onEvent: (ev: SseEnvelope) => void,
  signal?: AbortSignal
): Promise<void> {
  const response = await fetch(buildApiUrl('/chat/stream'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(sanitizeChatPayload(payload)),
    signal,
  });

  if (!response.ok) {
    let errData: Record<string, unknown> = {};
    try {
      errData = (await response.json()) as Record<string, unknown>;
    } catch {
      // Fallback below
    }
    throw new NexusApiError(response.status, {
      error_code: String(errData.error_code ?? `HTTP_${response.status}`),
      message: String(errData.message ?? response.statusText ?? 'Streaming request failed'),
    });
  }

  if (!response.body) {
    throw new NexusApiError(500, {
      error_code: 'STREAM_UNAVAILABLE',
      message: 'Streaming response body was empty.',
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? '';
      for (const block of blocks) {
        if (!block.trim()) continue;
        const env = parseSseBlock(block);
        if (env) onEvent(env);
      }
    }
    if (done) {
      if (buffer.trim()) {
        const env = parseSseBlock(buffer);
        if (env) onEvent(env);
      }
      break;
    }
  }
}
