import {
  Activity,
  Cpu,
  Database,
  FolderPlus,
  HardDrive,
  MessageSquare,
  RefreshCw,
  Search,
  Server,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { jobsApi, sourcesApi, systemApi } from '../api';
import type {
  HealthResponse,
  IngestionJob,
  KnowledgeBase,
  ModelsResponse,
  ReadinessResponse,
  ResourceResponse,
  StorageResponse,
  WorkersResponse,
} from '../api/types';
import { ErrorBanner, LoadingSkeleton, Panel, StatusBadge } from '../components/ui';
import type { NavTab } from '../components/Sidebar';
import { formatBytes, formatDateTime } from '../utils/format';

export function DashboardPage({
  knowledgeBases,
  selectedKbId,
  onNavigate,
  onRefreshShell,
}: {
  knowledgeBases: KnowledgeBase[];
  selectedKbId: string;
  onNavigate: (tab: NavTab) => void;
  onRefreshShell: () => void;
}) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [resources, setResources] = useState<ResourceResponse | null>(null);
  const [storage, setStorage] = useState<StorageResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [workers, setWorkers] = useState<WorkersResponse | null>(null);
  const [recentJobs, setRecentJobs] = useState<IngestionJob[]>([]);
  const [sourceTotal, setSourceTotal] = useState<number>(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, r, res, st, mod, wk, jb, src] = await Promise.all([
        systemApi.getHealth(),
        systemApi.getReadiness(),
        systemApi.getSystemResources(),
        systemApi.getSystemStorage(),
        systemApi.getSystemModels(),
        systemApi.getSystemWorkers(),
        jobsApi.listJobs({ limit: 8 }),
        sourcesApi.listSources({
          knowledge_base_id: selectedKbId || undefined,
          limit: 1,
        }),
      ]);
      setHealth(h);
      setReadiness(r);
      setResources(res);
      setStorage(st);
      setModels(mod);
      setWorkers(wk);
      setRecentJobs(jb.items);
      setSourceTotal(src.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dashboard telemetry.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDashboard();
  }, [selectedKbId]);

  const ramPct =
    typeof resources?.reading?.ram_used_percent === 'number'
      ? `${resources.reading.ram_used_percent.toFixed(1)}%`
      : '—';
  const ramFree =
    typeof resources?.reading?.ram_available_bytes === 'number'
      ? formatBytes(resources.reading.ram_available_bytes)
      : '—';
  const projectTotal =
    typeof storage?.snapshot?.project_total_bytes === 'number'
      ? formatBytes(storage.snapshot.project_total_bytes)
      : '—';
  const cDriveFree =
    typeof storage?.snapshot?.c_drive_free_bytes === 'number'
      ? formatBytes(storage.snapshot.c_drive_free_bytes)
      : '—';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">System Dashboard</h1>
          <p className="text-xs text-slate-400">
            Live local-first resource telemetry, KB inventory, model lifecycle & background jobs
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              onRefreshShell();
              void loadDashboard();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh Telemetry
          </button>
          <button
            type="button"
            onClick={() => onNavigate('knowledge')}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
          >
            <FolderPlus className="h-3.5 w-3.5" />
            Ingest Data
          </button>
          <button
            type="button"
            onClick={() => onNavigate('chat')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/25"
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Ask NEXUS
          </button>
          <button
            type="button"
            onClick={() => onNavigate('search')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <Search className="h-3.5 w-3.5" />
            Search
          </button>
        </div>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {loading && !health ? (
        <LoadingSkeleton rows={4} />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-xl border border-nexus-border bg-nexus-surface p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Backend Health</span>
                <Activity className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span className="text-lg font-bold text-white">
                  {health?.status?.toUpperCase() || 'UNKNOWN'}
                </span>
                <StatusBadge
                  label={readiness?.ready ? 'READY' : 'DEGRADED'}
                  tone={readiness?.ready ? 'success' : 'warning'}
                />
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                v{health?.app_version || '—'} · {health?.env || 'local'}
              </p>
            </div>

            <div className="rounded-xl border border-nexus-border bg-nexus-surface p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Physical RAM Usage</span>
                <Cpu className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span className="text-lg font-bold text-white">{ramPct}</span>
                <StatusBadge
                  label={resources?.state || 'UNKNOWN'}
                  tone={resources?.allowed ? 'success' : 'danger'}
                />
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                Free RAM: {ramFree} · Heavy workers: {workers?.active_count ?? 0}/{workers?.max_heavy_workers ?? 1}
              </p>
            </div>

            <div className="rounded-xl border border-nexus-border bg-nexus-surface p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Project & Disk Footprint</span>
                <HardDrive className="h-4 w-4 text-violet-400" />
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span className="text-lg font-bold text-white">{projectTotal}</span>
                <StatusBadge
                  label={resources?.phase_budget_exceeded ? 'OVER BUDGET' : 'WITHIN BUDGET'}
                  tone={resources?.phase_budget_exceeded ? 'danger' : 'info'}
                />
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                C:\ Free: {cDriveFree} · Stale candidates: {storage?.stale_candidates_count ?? 0}
              </p>
            </div>

            <div className="rounded-xl border border-nexus-border bg-nexus-surface p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Knowledge Scope</span>
                <Database className="h-4 w-4 text-amber-400" />
              </div>
              <div className="mt-2 text-lg font-bold text-white">
                {knowledgeBases.length} KBs · {sourceTotal} Sources
              </div>
              <p className="mt-1 text-[11px] text-slate-400 truncate">
                {selectedKbId
                  ? `Active KB: ${knowledgeBases.find((k) => k.id === selectedKbId)?.name || selectedKbId}`
                  : 'All Knowledge Bases'}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Panel
              title="Registered Local AI Models"
              subtitle="CPU-only execution policy with single active heavy model guard"
              action={<Server className="h-4 w-4 text-slate-400" />}
            >
              {models?.models?.length ? (
                <div className="space-y-2.5">
                  {models.models.map((m) => (
                    <div
                      key={m.model_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-nexus-border bg-nexus-bg/80 px-3 py-2.5 text-xs"
                    >
                      <div>
                        <p className="font-semibold text-slate-100">{m.model_id}</p>
                        <p className="text-[11px] text-slate-400 font-mono">
                          rev {String(m.revision || 'pinned').slice(0, 12)} · device {String(m.device || 'cpu')}
                        </p>
                      </div>
                      <StatusBadge
                        label={String(m.status || 'UNLOADED')}
                        tone={m.status === 'READY' ? 'success' : 'neutral'}
                      />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-400">No model records reported.</p>
              )}
            </Panel>

            <Panel
              title="Recent Background Jobs"
              subtitle="Persistent SQLite queue across ingestion, OCR, embedding, & ASR"
              action={
                <button
                  type="button"
                  onClick={() => onNavigate('knowledge')}
                  className="text-xs font-medium text-sky-400 hover:text-sky-300"
                >
                  Manage Queue →
                </button>
              }
            >
              {recentJobs.length === 0 ? (
                <p className="text-xs text-slate-400">No jobs recorded yet.</p>
              ) : (
                <div className="space-y-2">
                  {recentJobs.map((job) => (
                    <div
                      key={job.id}
                      className="flex items-center justify-between gap-2 rounded-lg border border-nexus-border bg-nexus-bg/80 px-3 py-2 text-xs"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-slate-200">{job.job_type}</span>
                          <span className="text-[11px] text-slate-400">{job.progress}%</span>
                        </div>
                        <p className="truncate text-[11px] text-slate-400">
                          {formatDateTime(job.created_at)}
                        </p>
                      </div>
                      <StatusBadge
                        label={job.status}
                        tone={
                          job.status === 'COMPLETED' || job.status === 'SUCCEEDED'
                            ? 'success'
                            : job.status === 'FAILED'
                              ? 'danger'
                              : job.status === 'RUNNING'
                                ? 'info'
                                : 'warning'
                        }
                      />
                    </div>
                  ))}
                </div>
              )}
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}
