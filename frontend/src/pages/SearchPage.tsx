import { Eye, Image as ImageIcon, Loader2, Search, Upload } from 'lucide-react';
import { useState } from 'react';
import { modalitiesApi, searchApi } from '../api';
import type {
  AudioSearchHit,
  HybridSearchResponse,
  SemanticSearchHit,
  TableSearchHit,
  VideoSearchHit,
  VisualSearchHit,
} from '../api/types';
import { EmptyState, ErrorBanner, Panel, StatusBadge } from '../components/ui';
import { formatTimestampMs } from '../utils/format';

type SearchMode = 'hybrid' | 'dense' | 'lexical' | 'visual' | 'table' | 'audio' | 'video';

export function SearchPage({
  selectedKbId,
  onJumpToMediaSource,
}: {
  selectedKbId: string;
  onJumpToMediaSource: (sourceId: string) => void;
}) {
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(8);
  const [visualFile, setVisualFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [hybridRes, setHybridRes] = useState<HybridSearchResponse | null>(null);
  const [visualHits, setVisualHits] = useState<VisualSearchHit[]>([]);
  const [tableHits, setTableHits] = useState<TableSearchHit[]>([]);
  const [audioHits, setAudioHits] = useState<AudioSearchHit[]>([]);
  const [videoHits, setVideoHits] = useState<VideoSearchHit[]>([]);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);

  const resetResults = () => {
    setHybridRes(null);
    setVisualHits([]);
    setTableHits([]);
    setAudioHits([]);
    setVideoHits([]);
    setElapsedMs(null);
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    resetResults();
    setLoading(true);
    try {
      const kb = selectedKbId || null;
      if (mode === 'hybrid' || mode === 'dense' || mode === 'lexical') {
        const res = await searchApi.searchHybrid({
          query,
          mode,
          top_k: topK,
          knowledge_base_id: kb,
        });
        setHybridRes(res);
        setElapsedMs(res.timings_ms?.total_ms ?? null);
      } else if (mode === 'visual') {
        const res = visualFile
          ? await searchApi.searchVisualByImage({
              file: visualFile,
              knowledge_base_id: kb,
              top_k: topK,
            })
          : await searchApi.searchVisualText({
              query,
              knowledge_base_id: kb,
              top_k: topK,
            });
        setVisualHits(res.results);
        setElapsedMs(res.elapsed_ms);
      } else if (mode === 'table') {
        const res = await searchApi.searchTables({ query, top_k: topK, knowledge_base_id: kb });
        setTableHits(res.results);
        setElapsedMs(res.elapsed_ms);
      } else if (mode === 'audio') {
        const res = await searchApi.searchAudio({ query, top_k: topK, knowledge_base_id: kb });
        setAudioHits(res.results);
        setElapsedMs(res.elapsed_ms);
      } else if (mode === 'video') {
        const res = await searchApi.searchVideo({ query, top_k: topK, knowledge_base_id: kb });
        setVideoHits(res.results);
        setElapsedMs(res.search_latency_ms);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Search request failed.');
    } finally {
      setLoading(false);
    }
  };

  const renderChunkHit = (hit: SemanticSearchHit) => (
    <div
      key={hit.chunk_id}
      className="rounded-xl border border-nexus-border bg-nexus-bg/80 p-3.5 text-xs space-y-2"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge label={`#${hit.rank}`} tone="info" />
          <span className="font-semibold text-white">{hit.source_filename}</span>
          <StatusBadge label={hit.modality} tone="purple" />
          {hit.page_number !== null && <StatusBadge label={`Page ${hit.page_number}`} tone="neutral" />}
          {hit.retrieval_channels.map((ch) => (
            <StatusBadge key={ch} label={ch.toUpperCase()} tone="success" />
          ))}
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px] text-slate-300">
          {hit.rrf_score !== null && <span>RRF {hit.rrf_score.toFixed(4)}</span>}
          {hit.rerank_score !== null && <span>Rerank {hit.rerank_score.toFixed(4)}</span>}
          <span>Score {hit.score.toFixed(4)}</span>
          <button
            type="button"
            onClick={() => onJumpToMediaSource(hit.source_id)}
            className="inline-flex items-center gap-1 rounded border border-nexus-border px-2 py-0.5 text-sky-300 hover:bg-slate-800"
          >
            <Eye className="h-3 w-3" />
            Open
          </button>
        </div>
      </div>
      <p className="text-slate-200 leading-relaxed whitespace-pre-wrap">{hit.text}</p>
    </div>
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white">Hybrid & Multimodal Search Explorer</h1>
        <p className="text-xs text-slate-400">
          Query across RRF fused text/BM25 channels, CLIP visual assets, structured tables, audio speech & video frames
        </p>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      <Panel>
        <form onSubmit={handleSearch} className="space-y-3">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['hybrid', 'Hybrid (RRF)'],
                ['dense', 'Dense MiniLM'],
                ['lexical', 'BM25 Lexical'],
                ['visual', 'Visual (CLIP)'],
                ['table', 'Tables'],
                ['audio', 'Audio Speech'],
                ['video', 'Video Multimodal'],
              ] as Array<[SearchMode, string]>
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setMode(m);
                  if (m !== 'visual') setVisualFile(null);
                }}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  mode === m
                    ? 'border-sky-500 bg-sky-500/20 text-sky-200'
                    : 'border-nexus-border bg-nexus-bg text-slate-300 hover:bg-slate-800'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                mode === 'visual' && visualFile
                  ? `Image search: ${visualFile.name}`
                  : 'Enter search query, exact identifier, or concept...'
              }
              required={!(mode === 'visual' && visualFile)}
              className="min-w-[260px] flex-1 rounded-lg border border-nexus-border bg-nexus-bg px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
            />
            {mode === 'visual' && (
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-2 text-xs text-slate-200 hover:bg-slate-800">
                <Upload className="h-3.5 w-3.5 text-violet-400" />
                <span>{visualFile ? 'Change Image' : 'Image Query'}</span>
                <input
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp"
                  className="hidden"
                  onChange={(e) => setVisualFile(e.target.files?.[0] ?? null)}
                />
              </label>
            )}
            <label className="flex items-center gap-1.5 text-xs text-slate-300">
              <span>Top-K</span>
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value) || 8)}
                className="w-16 rounded-lg border border-nexus-border bg-nexus-bg px-2 py-2 text-xs text-white"
              />
            </label>
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
              Run Search
            </button>
          </div>
        </form>
      </Panel>

      {elapsedMs !== null && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
          <StatusBadge label={`Mode: ${mode.toUpperCase()}`} tone="info" />
          <StatusBadge label={`Latency: ${elapsedMs.toFixed(1)} ms`} tone="neutral" />
          {hybridRes && (
            <>
              <StatusBadge
                label={`Dense ${hybridRes.dense_candidates} / BM25 ${hybridRes.lexical_candidates}`}
                tone="purple"
              />
              <StatusBadge
                label={`Deduplicated: ${hybridRes.deduplicated_count}`}
                tone="success"
              />
            </>
          )}
        </div>
      )}

      {hybridRes && (
        <div className="space-y-3">
          {hybridRes.results.length === 0 ? (
            <EmptyState title="No matching text/hybrid hits" description="Try another query or broaden the active KB." />
          ) : (
            hybridRes.results.map(renderChunkHit)
          )}
        </div>
      )}

      {visualHits.length > 0 && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {visualHits.map((hit) => (
            <div
              key={hit.visual_asset_id}
              className="overflow-hidden rounded-xl border border-nexus-border bg-nexus-surface p-3 text-xs space-y-2"
            >
              <img
                src={modalitiesApi.getVisualAssetImageUrl(hit.visual_asset_id, true)}
                alt={hit.source_filename}
                className="h-40 w-full rounded-lg bg-black/40 object-contain"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-white truncate">{hit.source_filename}</span>
                <StatusBadge label={`CLIP ${hit.score.toFixed(3)}`} tone="purple" />
              </div>
              {hit.ocr_text_preview && (
                <p className="text-[11px] text-slate-300 line-clamp-3">{hit.ocr_text_preview}</p>
              )}
              <button
                type="button"
                onClick={() => onJumpToMediaSource(hit.source_id)}
                className="inline-flex items-center gap-1 text-[11px] text-sky-400 hover:underline"
              >
                <ImageIcon className="h-3 w-3" /> Open in Media Inspector
              </button>
            </div>
          ))}
        </div>
      )}

      {tableHits.length > 0 && (
        <div className="space-y-3">
          {tableHits.map((t) => (
            <div key={t.table_id} className="rounded-xl border border-nexus-border bg-nexus-bg/80 p-3.5 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-white">
                  {t.table_name} ({t.source_filename})
                </span>
                <div className="flex items-center gap-2">
                  <StatusBadge label={`${t.row_count} rows × ${t.column_count} cols`} tone="success" />
                  <button
                    type="button"
                    onClick={() => onJumpToMediaSource(t.source_id)}
                    className="text-sky-400 hover:underline"
                  >
                    Query Table →
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {audioHits.length > 0 && (
        <div className="space-y-3">
          {audioHits.map((a) => (
            <div key={a.chunk_id} className="rounded-xl border border-nexus-border bg-nexus-bg/80 p-3.5 text-xs space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <StatusBadge label={a.display_range} tone="warning" />
                  <span className="font-semibold text-white">{a.source_filename}</span>
                </div>
                <button
                  type="button"
                  onClick={() => onJumpToMediaSource(a.source_id)}
                  className="text-sky-400 hover:underline"
                >
                  Open Player →
                </button>
              </div>
              <p className="text-slate-200">{a.text}</p>
            </div>
          ))}
        </div>
      )}

      {videoHits.length > 0 && (
        <div className="space-y-3">
          {videoHits.map((v, idx) => (
            <div key={idx} className="rounded-xl border border-nexus-border bg-nexus-bg/80 p-3.5 text-xs space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <StatusBadge label={String(v.modality || 'video')} tone="purple" />
                  {typeof v.timestamp_ms === 'number' && (
                    <StatusBadge label={formatTimestampMs(v.timestamp_ms)} tone="info" />
                  )}
                  <span className="font-semibold text-white">{String(v.source_filename || 'Video')}</span>
                </div>
                {typeof v.source_id === 'string' && (
                  <button
                    type="button"
                    onClick={() => onJumpToMediaSource(v.source_id!)}
                    className="text-sky-400 hover:underline"
                  >
                    Open Video Timeline →
                  </button>
                )}
              </div>
              {(v.text || v.ocr_text) && <p className="text-slate-200">{String(v.text || v.ocr_text)}</p>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
