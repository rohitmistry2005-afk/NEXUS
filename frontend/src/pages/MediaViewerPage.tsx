import { BookOpen, Film, Image as ImageIcon, Mic, Play, ScanText, Table2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { modalitiesApi, sourcesApi } from '../api';
import type {
  AudioAssetItem,
  AudioTranscriptItem,
  ChunkItem,
  OcrResultItem,
  SourceItem,
  StructuredRowItem,
  StructuredTableItem,
  VideoAssetItem,
  VideoFrameItem,
  VisualAssetItem,
} from '../api/types';
import { EmptyState, ErrorBanner, LoadingSkeleton, Panel, StatusBadge } from '../components/ui';
import { formatTimestampMs, inferSourceModality } from '../utils/format';

export function MediaViewerPage({
  selectedKbId,
  initialSourceId,
}: {
  selectedKbId: string;
  initialSourceId?: string | null;
}) {
  const [sources, setSources] = useState<SourceItem[]>([]);
  const [activeSourceId, setActiveSourceId] = useState<string>(initialSourceId || '');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [chunks, setChunks] = useState<ChunkItem[]>([]);
  const [ocrResults, setOcrResults] = useState<OcrResultItem[]>([]);
  const [visualAssets, setVisualAssets] = useState<VisualAssetItem[]>([]);
  const [tables, setTables] = useState<StructuredTableItem[]>([]);
  const [selectedTableId, setSelectedTableId] = useState<string>('');
  const [tableRows, setTableRows] = useState<StructuredRowItem[]>([]);
  const [tableQuestion, setTableQuestion] = useState('');
  const [tableAnswer, setTableAnswer] = useState<Record<string, unknown> | null>(null);

  const [audioAsset, setAudioAsset] = useState<AudioAssetItem | null>(null);
  const [audioTranscript, setAudioTranscript] = useState<AudioTranscriptItem | null>(null);
  const [videoAsset, setVideoAsset] = useState<VideoAssetItem | null>(null);
  const [videoFrames, setVideoFrames] = useState<VideoFrameItem[]>([]);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (initialSourceId) setActiveSourceId(initialSourceId);
  }, [initialSourceId]);

  useEffect(() => {
    const loadSources = async () => {
      if (!selectedKbId) {
        setSources([]);
        return;
      }
      try {
        const res = await sourcesApi.listSources({ knowledge_base_id: selectedKbId, limit: 100 });
        setSources(res.items);
        if (res.items.length > 0 && (!activeSourceId || !res.items.some((s) => s.id === activeSourceId))) {
          setActiveSourceId(initialSourceId && res.items.some((s) => s.id === initialSourceId) ? initialSourceId : res.items[0].id);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to list sources.');
      }
    };
    void loadSources();
  }, [selectedKbId]);

  const activeSource = sources.find((s) => s.id === activeSourceId) ?? null;

  useEffect(() => {
    if (!activeSource) return;
    const inspect = async () => {
      setLoading(true);
      setError(null);
      setChunks([]);
      setOcrResults([]);
      setVisualAssets([]);
      setTables([]);
      setTableRows([]);
      setTableAnswer(null);
      setAudioAsset(null);
      setAudioTranscript(null);
      setVideoAsset(null);
      setVideoFrames([]);

      try {
        const mod = inferSourceModality(activeSource.media_type, activeSource.file_extension);
        const [chunkRes, ocrRes, visRes, tblRes] = await Promise.allSettled([
          sourcesApi.listSourceChunks(activeSource.id, 100),
          modalitiesApi.listSourceOcr(activeSource.id),
          modalitiesApi.listSourceVisualAssets(activeSource.id, 50),
          modalitiesApi.listSourceTables(activeSource.id, 20),
        ]);

        if (chunkRes.status === 'fulfilled') setChunks(chunkRes.value.items);
        if (ocrRes.status === 'fulfilled') setOcrResults(ocrRes.value);
        if (visRes.status === 'fulfilled') setVisualAssets(visRes.value.items);
        if (tblRes.status === 'fulfilled') {
          setTables(tblRes.value.items);
          if (tblRes.value.items.length > 0) {
            setSelectedTableId(tblRes.value.items[0].id);
          }
        }

        if (mod === 'audio') {
          const [aRes, tRes] = await Promise.allSettled([
            modalitiesApi.getSourceAudio(activeSource.id),
            modalitiesApi.getSourceTranscript(activeSource.id),
          ]);
          if (aRes.status === 'fulfilled') setAudioAsset(aRes.value);
          if (tRes.status === 'fulfilled') setAudioTranscript(tRes.value);
        }

        if (mod === 'video') {
          const [vRes, fRes, tRes] = await Promise.allSettled([
            modalitiesApi.getSourceVideo(activeSource.id),
            modalitiesApi.listSourceVideoFrames(activeSource.id),
            modalitiesApi.getSourceTranscript(activeSource.id),
          ]);
          if (vRes.status === 'fulfilled') setVideoAsset(vRes.value);
          if (fRes.status === 'fulfilled') setVideoFrames(fRes.value.items);
          if (tRes.status === 'fulfilled') setAudioTranscript(tRes.value);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load modality details.');
      } finally {
        setLoading(false);
      }
    };
    void inspect();
  }, [activeSource?.id]);

  useEffect(() => {
    if (!selectedTableId) return;
    modalitiesApi
      .getStructuredTableRows(selectedTableId, 100, 0)
      .then((res) => setTableRows(res.items))
      .catch(() => setTableRows([]));
  }, [selectedTableId]);

  const handleRunTableQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedTableId || !tableQuestion.trim()) return;
    setError(null);
    try {
      const run = await modalitiesApi.queryStructuredTable(selectedTableId, tableQuestion.trim());
      setTableAnswer({
        status: run.execution_status,
        summary: run.result_summary,
        rows: run.result_rows,
        execution_ms: run.execution_ms,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analytical query failed.');
    }
  };

  const seekAudio = (ms: number) => {
    if (!audioRef.current) return;
    audioRef.current.currentTime = ms / 1000;
    void audioRef.current.play().catch(() => undefined);
  };

  const seekVideo = (ms: number) => {
    if (!videoRef.current) return;
    videoRef.current.currentTime = ms / 1000;
    void videoRef.current.play().catch(() => undefined);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Modality & Data Viewers</h1>
          <p className="text-xs text-slate-400">
            Inspect document chunks, OCR text, structured tables, audio waveforms/transcripts & video keyframes
          </p>
        </div>

        <select
          aria-label="Select Source to Inspect"
          value={activeSourceId}
          onChange={(e) => setActiveSourceId(e.target.value)}
          className="min-w-[260px] rounded-lg border border-nexus-border bg-nexus-surface px-3 py-2 text-xs text-white focus:border-sky-500 focus:outline-none"
        >
          {sources.length === 0 ? (
            <option value="">No sources in active KB</option>
          ) : (
            sources.map((s) => (
              <option key={s.id} value={s.id}>
                {s.original_filename} ({s.status})
              </option>
            ))
          )}
        </select>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {!activeSource ? (
        <EmptyState
          icon={<BookOpen className="h-5 w-5" />}
          title="No source selected"
          description="Select a Knowledge Base with uploaded files to inspect extracted chunks, tables, images, or media timelines."
        />
      ) : loading ? (
        <LoadingSkeleton rows={5} />
      ) : (
        <div className="space-y-6">
          {(audioAsset || inferSourceModality(activeSource.media_type, activeSource.file_extension) === 'audio') && (
            <Panel
              title="Audio Player & Timestamped Transcript"
              subtitle={
                audioAsset
                  ? `${audioAsset.container_format.toUpperCase()} · ${audioAsset.codec} · ${formatTimestampMs(audioAsset.duration_ms)}`
                  : activeSource.original_filename
              }
              action={<Mic className="h-4 w-4 text-amber-400" />}
            >
              <div className="space-y-4">
                <audio
                  ref={audioRef}
                  controls
                  className="w-full"
                  src={sourcesApi.getSourceMediaUrl(activeSource.id)}
                />
                {audioTranscript && audioTranscript.segments.length > 0 ? (
                  <div className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
                    {audioTranscript.segments.map((seg) => (
                      <button
                        key={seg.id}
                        type="button"
                        onClick={() => seekAudio(seg.start_ms)}
                        className="flex w-full items-start gap-3 rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-left text-xs hover:border-sky-500/50 hover:bg-slate-800/50"
                      >
                        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[11px] text-amber-300">
                          <Play className="h-2.5 w-2.5" />
                          {seg.display_range}
                        </span>
                        <span className="text-slate-200">{seg.original_text}</span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-400">No transcript segments available yet.</p>
                )}
              </div>
            </Panel>
          )}

          {(videoAsset || inferSourceModality(activeSource.media_type, activeSource.file_extension) === 'video') && (
            <Panel
              title="Video Player, Transcript & Keyframe OCR Timeline"
              subtitle={
                videoAsset
                  ? `${videoAsset.width}×${videoAsset.height} · ${videoAsset.fps.toFixed(1)} fps · ${videoFrames.length} keyframes`
                  : activeSource.original_filename
              }
              action={<Film className="h-4 w-4 text-pink-400" />}
            >
              <div className="space-y-4">
                <video
                  ref={videoRef}
                  controls
                  className="max-h-96 w-full rounded-lg bg-black"
                  src={sourcesApi.getSourceMediaUrl(activeSource.id)}
                />
                {videoFrames.length > 0 && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {videoFrames.map((frame) => (
                      <button
                        key={frame.id}
                        type="button"
                        onClick={() => seekVideo(frame.timestamp_ms)}
                        className="overflow-hidden rounded-lg border border-nexus-border bg-nexus-bg p-2 text-left text-xs hover:border-sky-500/50"
                      >
                        {frame.visual_asset_id && (
                          <img
                            src={modalitiesApi.getVisualAssetImageUrl(frame.visual_asset_id, true)}
                            alt={`Frame at ${frame.display_timestamp}`}
                            className="mb-2 h-28 w-full rounded object-cover"
                          />
                        )}
                        <div className="flex items-center justify-between">
                          <StatusBadge label={frame.display_timestamp} tone="info" />
                          <span className="text-[10px] text-slate-400">{frame.extraction_reason}</span>
                        </div>
                        {frame.ocr_text_preview && (
                          <p className="mt-1 line-clamp-2 text-[11px] text-slate-300">
                            {frame.ocr_text_preview}
                          </p>
                        )}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </Panel>
          )}

          {tables.length > 0 && (
            <Panel
              title="Structured Tables & Deterministic Analytics"
              subtitle={`${tables.length} extracted table(s)`}
              action={<Table2 className="h-4 w-4 text-emerald-400" />}
            >
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  {tables.map((tbl) => (
                    <button
                      key={tbl.id}
                      type="button"
                      onClick={() => setSelectedTableId(tbl.id)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                        selectedTableId === tbl.id
                          ? 'border-emerald-500 bg-emerald-500/15 text-emerald-200'
                          : 'border-nexus-border bg-nexus-bg text-slate-300'
                      }`}
                    >
                      {tbl.table_name} ({tbl.row_count}×{tbl.column_count})
                    </button>
                  ))}
                </div>

                <form onSubmit={handleRunTableQuery} className="flex gap-2">
                  <input
                    type="text"
                    value={tableQuestion}
                    onChange={(e) => setTableQuestion(e.target.value)}
                    placeholder="Ask deterministic SQL/Decimal question (e.g. sum revenue by region)"
                    className="flex-1 rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Run Query
                  </button>
                </form>

                {tableAnswer && (
                  <div className="rounded-lg border border-emerald-500/35 bg-emerald-950/30 p-3 text-xs">
                    <pre className="whitespace-pre-wrap font-mono text-[11px] text-emerald-100">
                      {JSON.stringify(tableAnswer, null, 2)}
                    </pre>
                  </div>
                )}

                {tableRows.length > 0 && (
                  <div className="max-h-72 overflow-auto rounded-lg border border-nexus-border">
                    <table className="min-w-full divide-y divide-nexus-border text-left text-xs">
                      <thead className="bg-nexus-bg text-slate-300">
                        <tr>
                          <th className="px-3 py-2">#</th>
                          {Object.keys(tableRows[0].raw_cells).map((col) => (
                            <th key={col} className="px-3 py-2 font-semibold">
                              {col}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-nexus-border/60 bg-nexus-surface">
                        {tableRows.slice(0, 50).map((row) => (
                          <tr key={row.row_index}>
                            <td className="px-3 py-1.5 font-mono text-slate-400">{row.row_index}</td>
                            {Object.entries(row.raw_cells).map(([col, val]) => (
                              <td key={col} className="px-3 py-1.5 text-slate-200">
                                {val ?? '—'}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </Panel>
          )}

          {visualAssets.length > 0 && (
            <Panel
              title="Visual Assets & Extracted Derivatives"
              subtitle={`${visualAssets.length} EXIF-stripped asset(s)`}
              action={<ImageIcon className="h-4 w-4 text-violet-400" />}
            >
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {visualAssets.map((asset) => (
                  <div
                    key={asset.id}
                    className="rounded-xl border border-nexus-border bg-nexus-bg p-3 text-xs space-y-2"
                  >
                    <img
                      src={modalitiesApi.getVisualAssetImageUrl(asset.id, true)}
                      alt={asset.asset_type}
                      className="h-40 w-full rounded bg-black/40 object-contain"
                    />
                    <div className="flex items-center justify-between">
                      <StatusBadge label={asset.asset_type} tone="purple" />
                      <span className="font-mono text-[11px] text-slate-400">
                        {asset.width}×{asset.height}
                      </span>
                    </div>
                    {asset.ocr_result?.extracted_text && (
                      <p className="line-clamp-3 text-[11px] text-slate-300">
                        {asset.ocr_result.extracted_text}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {ocrResults.length > 0 && (
            <Panel
              title="Tesseract OCR Results"
              subtitle={`${ocrResults.length} OCR extraction(s)`}
              action={<ScanText className="h-4 w-4 text-amber-400" />}
            >
              <div className="space-y-2.5">
                {ocrResults.map((ocr) => (
                  <div key={ocr.id} className="rounded-lg border border-nexus-border bg-nexus-bg p-3 text-xs space-y-1">
                    <div className="flex items-center gap-2">
                      {ocr.page_number !== null && <StatusBadge label={`Page ${ocr.page_number}`} tone="info" />}
                      {ocr.mean_confidence !== null && (
                        <StatusBadge label={`Conf ${ocr.mean_confidence.toFixed(1)}%`} tone="success" />
                      )}
                      <span className="font-mono text-[11px] text-slate-400">{ocr.ocr_engine}</span>
                    </div>
                    <p className="whitespace-pre-wrap text-slate-200">{ocr.extracted_text}</p>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          <Panel
            title="Extracted Chunks"
            subtitle={`${chunks.length} committed token-aware chunk(s)`}
            action={<BookOpen className="h-4 w-4 text-sky-400" />}
          >
            {chunks.length === 0 ? (
              <p className="text-xs text-slate-400">No text chunks committed yet for this source.</p>
            ) : (
              <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
                {chunks.map((chunk) => (
                  <div
                    key={chunk.id}
                    className="rounded-lg border border-nexus-border bg-nexus-bg p-3 text-xs space-y-1.5"
                  >
                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                      <StatusBadge label={`#${chunk.sequence_index}`} tone="info" />
                      <span>{chunk.token_count} tokens</span>
                      {chunk.page_number !== null && <span>Page {chunk.page_number}</span>}
                      <span>gen {chunk.content_generation}</span>
                    </div>
                    <p className="whitespace-pre-wrap text-slate-200">{chunk.text}</p>
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
