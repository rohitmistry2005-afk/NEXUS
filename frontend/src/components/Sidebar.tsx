import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  FolderKanban,
  HardDrive,
  Layers,
  MessageSquare,
  Search,
  Settings,
  ShieldCheck,
} from 'lucide-react';
import type { ReactNode } from 'react';
import type { KnowledgeBase, ResourceResponse, StorageResponse } from '../api/types';
import { formatBytes } from '../utils/format';

export type NavTab =
  | 'dashboard'
  | 'knowledge'
  | 'chat'
  | 'search'
  | 'media'
  | 'graph'
  | 'evaluation'
  | 'settings';

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: ReactNode }> = [
  { id: 'dashboard', label: 'Dashboard', icon: <Activity className="h-4 w-4" /> },
  { id: 'knowledge', label: 'Knowledge & Ingest', icon: <FolderKanban className="h-4 w-4" /> },
  { id: 'chat', label: 'Grounded Chat', icon: <MessageSquare className="h-4 w-4" /> },
  { id: 'search', label: 'Hybrid Search', icon: <Search className="h-4 w-4" /> },
  { id: 'media', label: 'Media & Data Viewers', icon: <BookOpen className="h-4 w-4" /> },
  { id: 'graph', label: 'Knowledge Graph', icon: <Layers className="h-4 w-4" /> },
  { id: 'evaluation', label: 'Benchmarks & Eval', icon: <BarChart3 className="h-4 w-4" /> },
  { id: 'settings', label: 'System & Privacy', icon: <Settings className="h-4 w-4" /> },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  knowledgeBases,
  selectedKbId,
  onSelectKb,
  backendHealthy,
  resources,
  storage,
}: {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  knowledgeBases: KnowledgeBase[];
  selectedKbId: string;
  onSelectKb: (kbId: string) => void;
  backendHealthy: boolean | null;
  resources: ResourceResponse | null;
  storage: StorageResponse | null;
}) {
  const ramPct =
    typeof resources?.reading?.ram_used_percent === 'number'
      ? `${resources.reading.ram_used_percent.toFixed(1)}%`
      : '—';
  const diskFree =
    typeof storage?.snapshot?.c_drive_free_bytes === 'number'
      ? formatBytes(storage.snapshot.c_drive_free_bytes)
      : '—';
  const projectFootprint =
    typeof storage?.snapshot?.project_total_bytes === 'number'
      ? formatBytes(storage.snapshot.project_total_bytes)
      : '—';

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-nexus-border bg-nexus-surface">
      <div className="flex items-center justify-between border-b border-nexus-border px-4 py-4">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-sky-500/20 text-sky-400 font-bold text-sm border border-sky-500/40">
              N
            </div>
            <span className="text-base font-bold tracking-tight text-white">NEXUS</span>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">Local Multimodal Intelligence</p>
        </div>
        <span
          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
            backendHealthy === true
              ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
              : backendHealthy === false
                ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                : 'bg-slate-800 text-slate-400 border border-slate-700'
          }`}
          title="Backend health status"
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              backendHealthy === true
                ? 'bg-emerald-400'
                : backendHealthy === false
                  ? 'bg-rose-400'
                  : 'bg-slate-500'
            }`}
          />
          {backendHealthy === true ? 'ONLINE' : backendHealthy === false ? 'OFFLINE' : 'CHECKING'}
        </span>
      </div>

      <div className="border-b border-nexus-border px-4 py-3">
        <label
          htmlFor="active-kb-select"
          className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400"
        >
          Active Knowledge Base
        </label>
        <select
          id="active-kb-select"
          value={selectedKbId}
          onChange={(e) => onSelectKb(e.target.value)}
          className="w-full rounded-lg border border-nexus-border bg-nexus-bg px-2.5 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
        >
          {knowledgeBases.length === 0 ? (
            <option value="">No Knowledge Bases</option>
          ) : (
            knowledgeBases.map((kb) => (
              <option key={kb.id} value={kb.id}>
                {kb.name}
              </option>
            ))
          )}
        </select>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-3" aria-label="Primary Navigation">
        {NAV_ITEMS.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
                active
                  ? 'bg-sky-500/15 text-sky-300 border border-sky-500/35'
                  : 'text-slate-300 hover:bg-slate-800/70 hover:text-white border border-transparent'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-nexus-border bg-nexus-bg/70 p-3 text-[11px] text-slate-400 space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5">
            <Cpu className="h-3.5 w-3.5 text-sky-400" />
            RAM ({resources?.state || '—'})
          </span>
          <span className="font-mono text-slate-200">{ramPct}</span>
        </div>
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5">
            <HardDrive className="h-3.5 w-3.5 text-emerald-400" />
            Disk / Project
          </span>
          <span className="font-mono text-slate-200">
            {diskFree} / {projectFootprint}
          </span>
        </div>
        <div className="flex items-center justify-between pt-0.5 text-[10px] text-emerald-300">
          <span className="flex items-center gap-1">
            <ShieldCheck className="h-3 w-3" />
            Local-First Privacy
          </span>
          <span>Opt-In External</span>
        </div>
      </div>
    </aside>
  );
}
