import { Fragment, type ReactNode } from 'react';
import {
  AlertTriangle,
  Database,
  FileText,
  Film,
  Image as ImageIcon,
  Layers,
  Mic,
  Table2,
  X,
} from 'lucide-react';
import { getVisualAssetImageUrl } from '../api/modalities';
import type { CitationDetail, CitationSummary } from '../api/types';
import { formatTimestampMs } from '../utils/format';
import { StatusBadge } from './ui';

const CITATION_TOKEN_RE = /(\[[A-Za-z]?\d+(?:,\s*[A-Za-z]?\d+)*\])/g;

export function CitationText({
  text,
  citations,
  onSelectCitation,
}: {
  text: string;
  citations: CitationSummary[];
  onSelectCitation: (cit: CitationSummary) => void;
}) {
  if (!text) return null;
  const parts = text.split(CITATION_TOKEN_RE);

  return (
    <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
      {parts.map((part, idx) => {
        if (part.startsWith('[') && part.endsWith(']')) {
          const inner = part.slice(1, -1);
          const keys = inner.split(',').map((k) => k.trim());
          return (
            <Fragment key={idx}>
              {keys.map((token, kIdx) => {
                const numericMatch = token.match(/\d+$/);
                const idxFromNum = numericMatch ? Number(numericMatch[0]) - 1 : -1;
                const matched =
                  citations.find((c) => c.evidence_id === `[${token}]` || c.evidence_id === token) ||
                  (idxFromNum >= 0 && idxFromNum < citations.length ? citations[idxFromNum] : undefined);
                if (!matched) {
                  return (
                    <span
                      key={`${idx}-${kIdx}`}
                      className="mx-0.5 inline-flex items-center rounded bg-slate-800 px-1.5 py-0.5 text-[11px] font-medium text-slate-300"
                    >
                      [{token}]
                    </span>
                  );
                }
                return (
                  <button
                    key={`${idx}-${kIdx}`}
                    type="button"
                    onClick={() => onSelectCitation(matched)}
                    className="mx-0.5 inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/15 px-1.5 py-0.5 text-[11px] font-semibold text-sky-300 transition hover:bg-sky-500/30 hover:text-white"
                    title={`${matched.filename} (${matched.modality})`}
                  >
                    [{token}]
                  </button>
                );
              })}
            </Fragment>
          );
        }
        return <Fragment key={idx}>{part}</Fragment>;
      })}
    </div>
  );
}

export function ModalityIcon({ modality }: { modality: string }) {
  const m = modality.toLowerCase();
  if (m.includes('visual') || m.includes('frame') || m.includes('image')) {
    return <ImageIcon className="h-3.5 w-3.5 text-violet-400" />;
  }
  if (m.includes('structured') || m.includes('table')) {
    return <Table2 className="h-3.5 w-3.5 text-emerald-400" />;
  }
  if (m.includes('audio')) {
    return <Mic className="h-3.5 w-3.5 text-amber-400" />;
  }
  if (m.includes('video')) {
    return <Film className="h-3.5 w-3.5 text-pink-400" />;
  }
  if (m.includes('graph')) {
    return <Layers className="h-3.5 w-3.5 text-cyan-400" />;
  }
  return <FileText className="h-3.5 w-3.5 text-sky-400" />;
}

export function CitationDrawer({
  citation,
  detail,
  loading,
  error,
  onClose,
}: {
  citation: CitationSummary | null;
  detail: CitationDetail | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
}) {
  if (!citation) return null;
  const active = detail || citation;

  let provenanceLine: ReactNode = null;
  if (active.page_number !== null && active.page_number !== undefined) {
    provenanceLine = `Page ${active.page_number}`;
  } else if (active.display_range) {
    provenanceLine = active.display_range;
  } else if (active.audio_start_ms !== null && active.audio_start_ms !== undefined) {
    provenanceLine = `${formatTimestampMs(active.audio_start_ms)} – ${formatTimestampMs(active.audio_end_ms)}`;
  } else if (active.video_timestamp_ms !== null && active.video_timestamp_ms !== undefined) {
    provenanceLine = `@ ${formatTimestampMs(active.video_timestamp_ms)}`;
  }

  return (
    <aside
      aria-label="Citation Evidence Drawer"
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-nexus-border bg-nexus-surface shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-nexus-border px-4 py-3">
        <div className="flex items-center gap-2">
          <ModalityIcon modality={active.modality} />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Evidence {active.evidence_id}
            </h3>
            <p className="text-xs text-slate-400">{active.filename}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          aria-label="Close citation drawer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4 text-sm">
        {loading && (
          <div className="rounded-lg border border-nexus-border bg-nexus-panel p-3 text-xs text-slate-300">
            Fetching authoritative SQLite citation provenance...
          </div>
        )}
        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/50 p-3 text-xs text-rose-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex flex-wrap gap-2">
          <StatusBadge label={active.modality.toUpperCase()} tone="info" />
          <StatusBadge
            label={active.availability_status}
            tone={active.availability_status === 'AVAILABLE' ? 'success' : 'warning'}
          />
          {provenanceLine && <StatusBadge label={String(provenanceLine)} tone="purple" />}
          <StatusBadge label={`Score ${active.similarity_score.toFixed(3)}`} tone="neutral" />
        </div>

        {active.visual_asset_id && (
          <div className="overflow-hidden rounded-lg border border-nexus-border bg-black/40 p-2">
            <img
              src={getVisualAssetImageUrl(active.visual_asset_id, false)}
              alt={`Visual evidence for ${active.filename}`}
              className="max-h-64 w-full rounded object-contain"
            />
          </div>
        )}

        <div>
          <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Excerpt / Grounded Evidence
          </h4>
          <div className="rounded-lg border border-nexus-border bg-nexus-bg p-3 text-xs leading-relaxed text-slate-200 whitespace-pre-wrap">
            {active.excerpt || 'No raw text excerpt available (non-text/redacted provenance).'}
          </div>
        </div>

        {active.cell_references && active.cell_references.length > 0 && (
          <div>
            <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Database className="h-3.5 w-3.5 text-emerald-400" />
              Structured Cell Citations
            </h4>
            <div className="max-h-48 overflow-y-auto rounded-lg border border-nexus-border bg-nexus-bg p-2 text-xs text-slate-300">
              <pre className="whitespace-pre-wrap font-mono text-[11px]">
                {JSON.stringify(active.cell_references, null, 2)}
              </pre>
            </div>
          </div>
        )}

        <div className="rounded-lg border border-nexus-border bg-nexus-panel/60 p-3 text-xs text-slate-300 space-y-1.5">
          <div className="flex justify-between gap-2">
            <span className="text-slate-400">Generation</span>
            <span className="font-mono">c{active.content_generation} / i{active.index_generation}</span>
          </div>
          {active.extraction_method && (
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">Extractor</span>
              <span className="font-mono">{active.extraction_method}</span>
            </div>
          )}
          {active.model_revision && (
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">Model Revision</span>
              <span className="font-mono truncate max-w-[180px]">{active.model_revision}</span>
            </div>
          )}
          {detail?.content_hash && (
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">Content Hash</span>
              <span className="font-mono truncate max-w-[180px]">{detail.content_hash}</span>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
