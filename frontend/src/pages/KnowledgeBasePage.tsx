import {
  Cpu,
  Eye,
  FileUp,
  FolderPlus,
  Loader2,
  Mic,
  Play,
  RefreshCw,
  ScanText,
  Trash2,
} from 'lucide-react';
import { type DragEvent, useEffect, useRef, useState } from 'react';
import { jobsApi, knowledgeApi, sourcesApi } from '../api';
import type { IngestionJob, KnowledgeBase, SourceItem } from '../api/types';
import { EmptyState, ErrorBanner, LoadingSkeleton, Panel, StatusBadge } from '../components/ui';
import { formatBytes, formatDateTime, inferSourceModality } from '../utils/format';

export function KnowledgeBasePage({
  knowledgeBases,
  selectedKbId,
  onSelectKb,
  onRefreshKbs,
  onInspectSource,
}: {
  knowledgeBases: KnowledgeBase[];
  selectedKbId: string;
  onSelectKb: (kbId: string) => void;
  onRefreshKbs: () => Promise<void>;
  onInspectSource: (source: SourceItem) => void;
}) {
  const [newKbName, setNewKbName] = useState('');
  const [newKbDesc, setNewKbDesc] = useState('');
  const [creatingKb, setCreatingKb] = useState(false);

  const [sources, setSources] = useState<SourceItem[]>([]);
  const [jobs, setJobs] = useState<IngestionJob[]>([]);
  const [autoIngest, setAutoIngest] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [busySourceId, setBusySourceId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadKbData = async (silent = false) => {
    if (!selectedKbId) {
      setSources([]);
      setJobs([]);
      return;
    }
    if (!silent) setLoading(true);
    try {
      const [srcRes, jobRes] = await Promise.all([
        sourcesApi.listSources({ knowledge_base_id: selectedKbId, limit: 100 }),
        jobsApi.listJobs({ knowledge_base_id: selectedKbId, limit: 25 }),
      ]);
      setSources(srcRes.items);
      setJobs(jobRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load sources/jobs.');
    } finally {
      if (!silent) setLoading(false);
    }
  };

  useEffect(() => {
    void loadKbData();
  }, [selectedKbId]);

  const hasActiveJobs = jobs.some((j) => ['PENDING', 'QUEUED', 'RUNNING'].includes(j.status));
  useEffect(() => {
    if (!hasActiveJobs || !selectedKbId) return;
    const timer = window.setInterval(() => {
      void loadKbData(true);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, selectedKbId]);

  const handleCreateKb = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKbName.trim()) return;
    setCreatingKb(true);
    setError(null);
    try {
      const created = await knowledgeApi.createKnowledgeBase({
        name: newKbName.trim(),
        description: newKbDesc.trim(),
      });
      setNewKbName('');
      setNewKbDesc('');
      await onRefreshKbs();
      onSelectKb(created.id);
      setNotice(`Created Knowledge Base "${created.name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create Knowledge Base.');
    } finally {
      setCreatingKb(false);
    }
  };

  const handleDeleteKb = async (kb: KnowledgeBase) => {
    setError(null);
    try {
      await knowledgeApi.deleteKnowledgeBase(kb.id);
      await onRefreshKbs();
      setNotice(`Deleted Knowledge Base "${kb.name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete Knowledge Base.');
    }
  };

  const handleFilesUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (!selectedKbId) {
      setError('Select or create a Knowledge Base before uploading files.');
      return;
    }
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      let uploadedCount = 0;
      for (const file of Array.from(fileList)) {
        await sourcesApi.uploadSource({
          knowledgeBaseId: selectedKbId,
          file,
          autoIngest,
        });
        uploadedCount += 1;
      }
      setNotice(`Uploaded ${uploadedCount} file(s) successfully${autoIngest ? ' and queued ingestion' : ''}.`);
      await loadKbData(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'File upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    void handleFilesUpload(e.dataTransfer.files);
  };

  const runSourceAction = async (sourceId: string, actionLabel: string, fn: () => Promise<unknown>) => {
    setBusySourceId(sourceId);
    setError(null);
    try {
      await fn();
      setNotice(`${actionLabel} triggered cleanly.`);
      await loadKbData(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : `${actionLabel} failed.`);
    } finally {
      setBusySourceId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Knowledge Bases & Multimodal Ingestion</h1>
          <p className="text-xs text-slate-400">
            Ingest documents, scanned PDFs, images, spreadsheets, audio & video with KB isolation
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadKbData()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />
      {notice && (
        <div className="rounded-lg border border-emerald-500/35 bg-emerald-950/40 px-4 py-2.5 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Panel title="Knowledge Bases" subtitle="Create or switch KB collections">
          <form onSubmit={handleCreateKb} className="space-y-2.5 border-b border-nexus-border pb-4 mb-4">
            <input
              type="text"
              placeholder="New KB name (e.g. Architecture Docs)"
              value={newKbName}
              onChange={(e) => setNewKbName(e.target.value)}
              className="w-full rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
              required
            />
            <input
              type="text"
              placeholder="Optional description"
              value={newKbDesc}
              onChange={(e) => setNewKbDesc(e.target.value)}
              className="w-full rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={creatingKb || !newKbName.trim()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-sky-600 px-3 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <FolderPlus className="h-3.5 w-3.5" />
              {creatingKb ? 'Creating...' : 'Create Knowledge Base'}
            </button>
          </form>

          <div className="space-y-2 max-h-72 overflow-y-auto">
            {knowledgeBases.map((kb) => {
              const selected = kb.id === selectedKbId;
              return (
                <div
                  key={kb.id}
                  className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs transition ${
                    selected
                      ? 'border-sky-500/50 bg-sky-500/10 text-white'
                      : 'border-nexus-border bg-nexus-bg/70 text-slate-300 hover:bg-slate-800/60'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectKb(kb.id)}
                    className="flex-1 text-left min-w-0"
                  >
                    <p className="font-semibold truncate">{kb.name}</p>
                    <p className="text-[11px] text-slate-400 truncate">
                      {kb.description || kb.status}
                    </p>
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeleteKb(kb)}
                    className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                    title={`Delete ${kb.name}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
            {knowledgeBases.length === 0 && (
              <p className="text-xs text-slate-400">No Knowledge Bases created yet.</p>
            )}
          </div>
        </Panel>

        <div className="lg:col-span-2 space-y-6">
          <Panel
            title="Multimodal File Upload"
            subtitle="Supports PDF, DOCX, TXT, MD, PNG/JPEG/WebP, CSV/TSV/XLSX, Audio (MP3/WAV/FLAC), & Video (MP4/MOV/WEBM)"
            action={
              <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoIngest}
                  onChange={(e) => setAutoIngest(e.target.checked)}
                  className="rounded border-nexus-border bg-nexus-bg text-sky-500 focus:ring-sky-500"
                />
                Auto-Ingest on Upload
              </label>
            }
          >
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
                dragActive
                  ? 'border-sky-400 bg-sky-500/10'
                  : 'border-nexus-border bg-nexus-bg/60 hover:border-slate-500'
              }`}
            >
              <FileUp className="mb-3 h-7 w-7 text-sky-400" />
              <p className="text-sm font-semibold text-slate-100">
                {uploading ? 'Uploading files to verified KB storage...' : 'Drag and drop multimodal files here'}
              </p>
              <p className="mt-1 text-xs text-slate-400">
                SHA-256 deduplicated & stored cleanly inside project storage
              </p>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                className="hidden"
                onChange={(e) => void handleFilesUpload(e.target.files)}
              />
              <button
                type="button"
                disabled={uploading || !selectedKbId}
                onClick={() => fileInputRef.current?.click()}
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-semibold text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
              >
                {uploading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileUp className="h-3.5 w-3.5" />}
                Browse Files
              </button>
            </div>
          </Panel>

          <Panel
            title="Sources in Knowledge Base"
            subtitle={`${sources.length} source(s) · Trigger ingestion, embeddings, OCR, visual indexing, or audio transcription`}
          >
            {loading ? (
              <LoadingSkeleton rows={4} />
            ) : sources.length === 0 ? (
              <EmptyState
                title="No sources uploaded yet"
                description="Upload a PDF, image, CSV/XLSX spreadsheet, audio recording, or video clip above to begin."
              />
            ) : (
              <div className="space-y-2.5">
                {sources.map((src) => {
                  const modality = inferSourceModality(src.media_type, src.file_extension);
                  const busy = busySourceId === src.id;
                  return (
                    <div
                      key={src.id}
                      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-nexus-border bg-nexus-bg/80 p-3 text-xs"
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-white truncate max-w-xs">
                            {src.original_filename}
                          </span>
                          <StatusBadge label={modality.toUpperCase()} tone="purple" />
                          <StatusBadge
                            label={src.status}
                            tone={
                              src.status === 'READY' || src.status === 'PROCESSED' || src.status === 'INDEXED'
                                ? 'success'
                                : src.status === 'FAILED'
                                  ? 'danger'
                                  : 'info'
                            }
                          />
                          <StatusBadge label={`gen ${src.content_generation}`} tone="neutral" />
                        </div>
                        <p className="text-[11px] text-slate-400">
                          {formatBytes(src.file_size_bytes)} · {src.chunk_count} chunks · {src.content_unit_count} units · {formatDateTime(src.created_at)}
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onInspectSource(src)}
                          className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800"
                        >
                          <Eye className="h-3 w-3 text-sky-400" />
                          Inspect
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void runSourceAction(src.id, 'Ingestion', () => sourcesApi.ingestSource(src.id))
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                        >
                          <Play className="h-3 w-3 text-emerald-400" />
                          Ingest
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void runSourceAction(src.id, 'Text Embedding', () => sourcesApi.embedSource(src.id))
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                        >
                          <Cpu className="h-3 w-3 text-sky-400" />
                          Embed
                        </button>
                        {(modality === 'image' || src.file_extension === '.pdf') && (
                          <>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() =>
                                void runSourceAction(src.id, 'OCR', () => sourcesApi.triggerSourceOcr(src.id))
                              }
                              className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                            >
                              <ScanText className="h-3 w-3 text-amber-400" />
                              OCR
                            </button>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() =>
                                void runSourceAction(src.id, 'CLIP Visual Index', () =>
                                  sourcesApi.visualIndexSource(src.id)
                                )
                              }
                              className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                            >
                              CLIP
                            </button>
                          </>
                        )}
                        {modality === 'audio' && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() =>
                              void runSourceAction(src.id, 'Whisper Transcription', () =>
                                sourcesApi.transcribeAudioSource(src.id)
                              )
                            }
                            className="inline-flex items-center gap-1 rounded-md border border-nexus-border bg-nexus-panel px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                          >
                            <Mic className="h-3 w-3 text-amber-400" />
                            Transcribe
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void runSourceAction(src.id, 'Source Deletion', () => sourcesApi.deleteSource(src.id))
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </Panel>

          {jobs.length > 0 && (
            <Panel title="KB Job Queue" subtitle="Auto-polls while jobs are active">
              <div className="space-y-2">
                {jobs.slice(0, 8).map((job) => (
                  <div
                    key={job.id}
                    className="flex items-center justify-between gap-2 rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-slate-200">{job.job_type}</span>
                      <span className="text-[11px] text-slate-400">{job.progress}%</span>
                      {job.error_message && (
                        <span className="text-[11px] text-rose-400 truncate max-w-sm">
                          {job.error_message}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      <StatusBadge
                        label={job.status}
                        tone={
                          job.status === 'COMPLETED' || job.status === 'SUCCEEDED'
                            ? 'success'
                            : job.status === 'FAILED'
                              ? 'danger'
                              : 'info'
                        }
                      />
                      {['PENDING', 'QUEUED', 'RUNNING'].includes(job.status) && (
                        <button
                          type="button"
                          onClick={() => void jobsApi.cancelJob(job.id).then(() => loadKbData(true))}
                          className="text-[11px] text-rose-300 hover:underline"
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
