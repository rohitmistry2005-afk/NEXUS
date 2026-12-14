import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  StopCircle,
  Trash2,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { chatApi } from '../api';
import type {
  ChatMessage,
  ChatResponse,
  CitationDetail,
  CitationSummary,
  Conversation,
  CrossModalVerificationReport,
  RoutingDecisionResponse,
} from '../api/types';
import { CitationDrawer, CitationText } from '../components/CitationPanel';
import { EmptyState, ErrorBanner, PrivacyIndicator, StatusBadge } from '../components/ui';
import { formatDateTime } from '../utils/format';

export function ChatPage({ selectedKbId }: { selectedKbId: string }) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState('');
  const [retrievalMode, setRetrievalMode] = useState<'auto' | 'hybrid' | 'dense' | 'lexical'>('auto');
  const [enableGraph, setEnableGraph] = useState(true);
  const [enableVerification, setEnableVerification] = useState(true);

  // Privacy-by-default: external generation ALWAYS defaults to false
  const [allowExternal, setAllowExternal] = useState(false);
  const [allowExternalVisual, setAllowExternalVisual] = useState(false);

  const [streaming, setStreaming] = useState(false);
  const [streamStage, setStreamStage] = useState<string | null>(null);
  const [streamText, setStreamText] = useState('');
  const [streamCitations, setStreamCitations] = useState<CitationSummary[]>([]);
  const [lastRouting, setLastRouting] = useState<RoutingDecisionResponse | null>(null);
  const [lastVerification, setLastVerification] = useState<CrossModalVerificationReport | null>(null);
  const [lastMeta, setLastMeta] = useState<Partial<ChatResponse> | null>(null);

  const [drawerCitation, setDrawerCitation] = useState<CitationSummary | null>(null);
  const [drawerDetail, setDrawerDetail] = useState<CitationDetail | null>(null);
  const [drawerLoading, setDrawerLoading] = useState(false);
  const [drawerError, setDrawerError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const activeRequestIdRef = useRef<string | null>(null);

  const loadConversations = async () => {
    if (!selectedKbId) {
      setConversations([]);
      setActiveConvId(null);
      setMessages([]);
      return;
    }
    try {
      const res = await chatApi.listConversations(selectedKbId);
      setConversations(res.items);
      if (res.items.length > 0 && !res.items.some((c) => c.id === activeConvId)) {
        setActiveConvId(res.items[0].id);
      } else if (res.items.length === 0) {
        setActiveConvId(null);
        setMessages([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load conversations.');
    }
  };

  useEffect(() => {
    setActiveConvId(null);
    setMessages([]);
    setLastRouting(null);
    setLastVerification(null);
    void loadConversations();
  }, [selectedKbId]);

  const loadMessages = async (convId: string) => {
    try {
      const res = await chatApi.listConversationMessages(convId);
      setMessages(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load message history.');
    }
  };

  useEffect(() => {
    if (activeConvId) {
      void loadMessages(activeConvId);
    }
  }, [activeConvId]);

  const handleNewConversation = async () => {
    if (!selectedKbId) return;
    setError(null);
    try {
      const conv = await chatApi.createConversation(selectedKbId, 'Grounded Session');
      await loadConversations();
      setActiveConvId(conv.id);
      setMessages([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create conversation.');
    }
  };

  const handleDeleteConversation = async (convId: string) => {
    try {
      await chatApi.deleteConversation(convId);
      if (activeConvId === convId) {
        setActiveConvId(null);
        setMessages([]);
      }
      await loadConversations();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete conversation.');
    }
  };

  const handleSelectCitation = async (cit: CitationSummary) => {
    setDrawerCitation(cit);
    setDrawerDetail(null);
    setDrawerLoading(true);
    setDrawerError(null);
    try {
      const detail = await chatApi.getCitationDetail(cit.citation_id);
      setDrawerDetail(detail);
    } catch (err) {
      setDrawerError(
        err instanceof Error
          ? err.message
          : 'Citation provenance unavailable (source may have been deleted or replaced).'
      );
    } finally {
      setDrawerLoading(false);
    }
  };

  const handleCancelGeneration = async () => {
    abortRef.current?.abort();
    if (activeRequestIdRef.current) {
      try {
        await chatApi.cancelChatGeneration(activeRequestIdRef.current, activeConvId);
      } catch {
        // Best-effort server cancellation notice
      }
    }
    setStreaming(false);
    setStreamStage('CANCELLED');
  };

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || !selectedKbId || streaming) return;

    setError(null);
    setStreaming(true);
    setStreamStage('ROUTING');
    setStreamText('');
    setStreamCitations([]);
    setLastRouting(null);
    setLastVerification(null);

    const requestId = `ui-${Date.now()}`;
    activeRequestIdRef.current = requestId;
    const controller = new AbortController();
    abortRef.current = controller;

    // Optimistic user turn while streaming
    const optimisticUser: ChatMessage = {
      id: `pending-user-${requestId}`,
      conversation_id: activeConvId || '',
      role: 'user',
      content: trimmed,
      sequence_index: messages.length,
      status: 'PENDING',
      generation_mode: null,
      provider: null,
      model_identifier: null,
      request_id: requestId,
      citations: [],
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);
    setQuestion('');

    try {
      const routePromise = chatApi
        .analyzeRouting({
          query: trimmed,
          knowledge_base_id: selectedKbId,
          explicit_retrieval_mode: retrievalMode,
          top_k: 5,
        })
        .then((d) => setLastRouting(d))
        .catch(() => null);

      const verifyPromise = enableVerification
        ? chatApi
            .verifyCrossModalReasoning({
              query: trimmed,
              knowledge_base_id: selectedKbId,
              retrieval_mode: retrievalMode,
              include_graph: enableGraph,
            })
            .then((v) => setLastVerification(v.report))
            .catch(() => null)
        : Promise.resolve();

      let completedConvId = activeConvId;

      await chatApi.streamChatTurn(
        {
          knowledge_base_id: selectedKbId,
          conversation_id: activeConvId,
          request_id: requestId,
          question: trimmed,
          retrieval_mode: retrievalMode,
          include_graph_evidence: enableGraph,
          enable_multimodal_reasoning: enableVerification,
          provider: allowExternal ? 'gemini' : 'local',
          allow_external_generation: allowExternal,
          allow_external_visual_generation: allowExternal && allowExternalVisual,
          top_k: 5,
        },
        (ev) => {
          if (
            ev.event === 'start' ||
            ev.event === 'retrieval_started' ||
            ev.event === 'retrieval_completed' ||
            ev.event === 'context_ready' ||
            ev.event === 'generation_started' ||
            ev.event === 'validation_started'
          ) {
            setStreamStage(ev.event.replaceAll('_', ' ').toUpperCase());
          } else if (ev.event === 'text_delta') {
            const delta = String(ev.payload.delta ?? '');
            setStreamText((prev) => prev + delta);
          } else if (ev.event === 'citation') {
            const payload = ev.payload;
            setStreamCitations((prev) => [
              ...prev,
              {
                citation_id: String(payload.citation_id ?? ''),
                message_id: '',
                evidence_id: String(payload.evidence_id ?? ''),
                modality: 'text',
                source_id: String(payload.source_id ?? ''),
                chunk_id: null,
                visual_asset_id: null,
                structured_table_id: null,
                structured_query_run_id: null,
                cell_references: null,
                audio_asset_id: null,
                audio_transcript_id: null,
                audio_start_ms: null,
                audio_end_ms: null,
                video_asset_id: null,
                video_frame_id: null,
                video_timestamp_ms: null,
                video_end_ms: null,
                display_range: null,
                filename: String(payload.filename ?? 'source'),
                content_generation: 1,
                index_generation: 1,
                page_number: typeof payload.page_number === 'number' ? payload.page_number : null,
                location: {},
                content_unit_ids: [],
                excerpt: typeof payload.excerpt === 'string' ? payload.excerpt : null,
                similarity_score: 0,
                availability_status: 'AVAILABLE',
                extraction_method: null,
                coordinate_space: null,
                model_revision: null,
                created_at: new Date().toISOString(),
              },
            ]);
          } else if (ev.event === 'completed' || ev.event === 'abstained') {
            if (typeof ev.payload.conversation_id === 'string') {
              completedConvId = ev.payload.conversation_id;
            }
            setLastMeta({
              provider: String(ev.payload.provider ?? 'local'),
              generation_mode: String(ev.payload.generation_mode ?? ''),
              grounding_status: String(ev.payload.grounding_status ?? ''),
              external_data_transmitted: Boolean(ev.payload.external_data_transmitted),
              external_transmission_status: String(ev.payload.external_transmission_status ?? ''),
            });
            setStreamStage(ev.event.toUpperCase());
          } else if (ev.event === 'error') {
            setError(String(ev.payload.message ?? 'Streaming generation failed.'));
          }
        },
        controller.signal
      );

      await Promise.all([routePromise, verifyPromise]);
      await loadConversations();
      if (completedConvId) {
        setActiveConvId(completedConvId);
        await loadMessages(completedConvId);
      }
      setStreamText('');
      setStreamCitations([]);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        setError(err instanceof Error ? err.message : 'Grounded chat failed.');
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      activeRequestIdRef.current = null;
    }
  };

  return (
    <div className="flex h-[calc(100vh-3rem)] gap-4">
      <aside className="flex w-64 shrink-0 flex-col rounded-xl border border-nexus-border bg-nexus-surface">
        <div className="flex items-center justify-between border-b border-nexus-border px-3 py-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Conversations
          </h2>
          <button
            type="button"
            onClick={() => void handleNewConversation()}
            disabled={!selectedKbId}
            className="inline-flex items-center gap-1 rounded-md bg-sky-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
          >
            <MessageSquarePlus className="h-3.5 w-3.5" />
            New
          </button>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto p-2.5">
          {conversations.map((conv) => (
            <div
              key={conv.id}
              className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-xs ${
                conv.id === activeConvId
                  ? 'border-sky-500/45 bg-sky-500/15 text-white'
                  : 'border-transparent bg-nexus-bg/60 text-slate-300 hover:border-nexus-border'
              }`}
            >
              <button
                type="button"
                onClick={() => setActiveConvId(conv.id)}
                className="flex-1 truncate text-left"
              >
                <p className="font-medium truncate">{conv.title}</p>
                <p className="text-[10px] text-slate-400">{formatDateTime(conv.updated_at)}</p>
              </button>
              <button
                type="button"
                onClick={() => void handleDeleteConversation(conv.id)}
                className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                title="Delete conversation"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
          {conversations.length === 0 && (
            <p className="px-2 py-4 text-center text-xs text-slate-400">
              Send a message below or click New to start a persistent grounded conversation.
            </p>
          )}
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col rounded-xl border border-nexus-border bg-nexus-surface">
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-nexus-border px-4 py-3">
          <div>
            <h1 className="text-sm font-bold text-white">Grounded Multimodal RAG Chat</h1>
            <p className="text-[11px] text-slate-400">
              Evidence-backed answers with inline citations, ML query routing & cross-modal verification
            </p>
          </div>
          <PrivacyIndicator
            externalEnabled={allowExternal}
            externalVisualEnabled={allowExternal && allowExternalVisual}
          />
        </header>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <ErrorBanner message={error} onDismiss={() => setError(null)} />

          {messages.length === 0 && !streaming ? (
            <EmptyState
              icon={<Sparkles className="h-5 w-5 text-sky-400" />}
              title="Ready for Grounded Question Answering"
              description="Questions stay 100% inside local NEXUS storage by default. Responses stream only validated, cited evidence."
            />
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === 'user';
              return (
                <div
                  key={msg.id}
                  className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  <div
                    className={`max-w-3xl rounded-2xl border px-4 py-3 ${
                      isUser
                        ? 'border-sky-500/35 bg-sky-500/15 text-slate-100'
                        : 'border-nexus-border bg-nexus-panel text-slate-100'
                    }`}
                  >
                    <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[10px] text-slate-400">
                      <span className="font-semibold uppercase tracking-wider text-slate-300">
                        {isUser ? 'You' : 'NEXUS Assistant'}
                      </span>
                      {msg.provider && <StatusBadge label={msg.provider.toUpperCase()} tone="info" />}
                      {msg.generation_mode && (
                        <StatusBadge label={msg.generation_mode} tone="neutral" />
                      )}
                      {msg.citations.length > 0 && (
                        <StatusBadge label={`${msg.citations.length} citations`} tone="success" />
                      )}
                    </div>

                    {isUser ? (
                      <p className="whitespace-pre-wrap text-sm">{msg.content}</p>
                    ) : (
                      <CitationText
                        text={msg.content}
                        citations={msg.citations}
                        onSelectCitation={(cit) => void handleSelectCitation(cit)}
                      />
                    )}

                    {msg.citations.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1.5 border-t border-nexus-border/70 pt-2">
                        {msg.citations.map((cit) => (
                          <button
                            key={cit.citation_id}
                            type="button"
                            onClick={() => void handleSelectCitation(cit)}
                            className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-bg px-2 py-1 text-[11px] text-slate-300 hover:border-sky-500/50 hover:text-white"
                          >
                            <span className="font-semibold text-sky-400">{cit.evidence_id}</span>
                            <span className="truncate max-w-[140px]">{cit.filename}</span>
                            {cit.page_number !== null && <span>p.{cit.page_number}</span>}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {streaming && (
            <div className="max-w-3xl rounded-2xl border border-sky-500/40 bg-nexus-panel p-4">
              <div className="mb-2 flex items-center gap-2 text-xs text-sky-300">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span className="font-semibold">{streamStage || 'PROCESSING'}</span>
              </div>
              {streamText && (
                <CitationText
                  text={streamText}
                  citations={streamCitations}
                  onSelectCitation={(cit) => void handleSelectCitation(cit)}
                />
              )}
            </div>
          )}

          {(lastRouting || lastVerification || lastMeta) && (
            <div className="rounded-xl border border-nexus-border bg-nexus-bg/70 p-3 text-xs space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                {lastRouting && (
                  <>
                    <StatusBadge
                      label={`Intent: ${lastRouting.predicted_intent} (${(lastRouting.confidence * 100).toFixed(0)}%)`}
                      tone="info"
                    />
                    <StatusBadge label={`Strategy: ${lastRouting.chosen_strategy}`} tone="purple" />
                    {lastRouting.resource_degraded && (
                      <StatusBadge label="Resource Degraded" tone="warning" />
                    )}
                  </>
                )}
                {lastVerification && (
                  <StatusBadge
                    label={`Verification: ${lastVerification.status}`}
                    tone={
                      lastVerification.status === 'CORROBORATED'
                        ? 'success'
                        : lastVerification.status === 'CONFLICTING'
                          ? 'danger'
                          : 'warning'
                    }
                  />
                )}
                {lastMeta?.external_transmission_status && (
                  <StatusBadge
                    label={`Transmission: ${lastMeta.external_transmission_status}`}
                    tone={lastMeta.external_data_transmitted ? 'warning' : 'success'}
                  />
                )}
              </div>

              {lastVerification && lastVerification.conflicts.length > 0 && (
                <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 p-2.5 text-rose-200 space-y-1">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
                    Cross-Modal Conflict Detected ({lastVerification.conflicts.length})
                  </div>
                  {lastVerification.conflicts.map((conflict) => (
                    <p key={conflict.conflict_id} className="text-[11px]">
                      {conflict.side_a_modality} ({conflict.side_a_value}) vs{' '}
                      {conflict.side_b_modality} ({conflict.side_b_value}): {conflict.explanation}
                    </p>
                  ))}
                </div>
              )}

              {lastVerification && lastVerification.corroborated_claims.length > 0 && (
                <div className="flex items-center gap-1.5 text-[11px] text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {lastVerification.corroborated_claims.length} corroborated cross-modal claim(s) across{' '}
                  {lastVerification.modalities_covered.join(', ')}
                </div>
              )}
            </div>
          )}
        </div>

        <form onSubmit={handleSend} className="border-t border-nexus-border bg-nexus-bg/60 p-3 space-y-2.5">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-slate-300">
              <span>Mode:</span>
              <select
                aria-label="Retrieval Mode"
                value={retrievalMode}
                onChange={(e) =>
                  setRetrievalMode(e.target.value as 'auto' | 'hybrid' | 'dense' | 'lexical')
                }
                className="rounded-md border border-nexus-border bg-nexus-surface px-2 py-1 text-xs text-white"
              >
                <option value="auto">Auto (ML Routed)</option>
                <option value="hybrid">Hybrid (Dense + BM25)</option>
                <option value="dense">Dense Vector</option>
                <option value="lexical">Lexical BM25</option>
              </select>
            </label>

            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={enableGraph}
                onChange={(e) => setEnableGraph(e.target.checked)}
                className="rounded border-nexus-border bg-nexus-surface text-sky-500"
              />
              <GitBranch className="h-3.5 w-3.5 text-cyan-400" />
              Knowledge Graph
            </label>

            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={enableVerification}
                onChange={(e) => setEnableVerification(e.target.checked)}
                className="rounded border-nexus-border bg-nexus-surface text-sky-500"
              />
              Cross-Modal Verification
            </label>

            <label
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 cursor-pointer ${
                allowExternal
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                  : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
              }`}
            >
              <input
                type="checkbox"
                checked={allowExternal}
                onChange={(e) => {
                  const next = e.target.checked;
                  setAllowExternal(next);
                  if (!next) setAllowExternalVisual(false);
                }}
                className="rounded border-nexus-border bg-nexus-surface text-amber-500"
              />
              {allowExternal ? (
                <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              )}
              <span>External Gemini Opt-In</span>
            </label>

            {allowExternal && (
              <label className="inline-flex items-center gap-1.5 text-amber-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowExternalVisual}
                  onChange={(e) => setAllowExternalVisual(e.target.checked)}
                  className="rounded border-amber-500/40 bg-nexus-surface text-amber-500"
                />
                <span>Allow Image Upload</span>
              </label>
            )}
          </div>

          <div className="flex items-center gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={
                selectedKbId
                  ? 'Ask a grounded question across documents, tables, images, audio & video...'
                  : 'Select a Knowledge Base first'
              }
              disabled={!selectedKbId || streaming}
              className="flex-1 rounded-xl border border-nexus-border bg-nexus-surface px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none disabled:opacity-50"
            />
            {streaming ? (
              <button
                type="button"
                onClick={() => void handleCancelGeneration()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-rose-500"
              >
                <StopCircle className="h-4 w-4" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!selectedKbId || !question.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                Ask NEXUS
              </button>
            )}
          </div>
        </form>
      </div>

      <CitationDrawer
        citation={drawerCitation}
        detail={drawerDetail}
        loading={drawerLoading}
        error={drawerError}
        onClose={() => setDrawerCitation(null)}
      />
    </div>
  );
}
