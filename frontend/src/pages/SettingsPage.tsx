import { CheckCircle2, RefreshCw, ShieldCheck } from 'lucide-react';
import { useEffect, useState } from 'react';
import { systemApi } from '../api';
import type { VectorHealthResponse, VectorReconcileResponse } from '../api/types';
import { ErrorBanner, LoadingSkeleton, Panel, StatusBadge } from '../components/ui';

export function SettingsPage() {
  const [vectorHealth, setVectorHealth] = useState<VectorHealthResponse | null>(null);
  const [reconcileRes, setReconcileRes] = useState<VectorReconcileResponse | null>(null);
  const [routingStatus, setRoutingStatus] = useState<Record<string, unknown> | null>(null);
  const [genHealth, setGenHealth] = useState<Record<string, unknown> | null>(null);
  const [providers, setProviders] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [reconciling, setReconciling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSettings = async () => {
    setLoading(true);
    setError(null);
    try {
      const [vh, rs, gh, gp, rec] = await Promise.all([
        systemApi.getVectorHealth(),
        systemApi.getRoutingStatus(),
        systemApi.getGenerationHealth(),
        systemApi.getGenerationProviders(),
        systemApi.reconcileVectors(true),
      ]);
      setVectorHealth(vh);
      setRoutingStatus(rs);
      setGenHealth(gh);
      setProviders(gp);
      setReconcileRes(rec);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load system policy diagnostics.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadSettings();
  }, []);

  const handleRunReconcile = async (dryRun: boolean) => {
    setReconciling(true);
    setError(null);
    try {
      const res = await systemApi.reconcileVectors(dryRun);
      setReconcileRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Reconciliation check failed.');
    } finally {
      setReconciling(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">System Policies, Privacy & 4-Store Consistency</h1>
          <p className="text-xs text-slate-400">
            Verify local privacy gates, offline ML classifier checksums, and Qdrant/SQLite/FTS5/KG parity
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadSettings()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Checks
        </button>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {loading ? (
        <LoadingSkeleton rows={4} />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Panel
            title="Privacy & External Provider Defaults"
            subtitle="Local execution enforced unless explicit UI + backend opt-in"
            action={<ShieldCheck className="h-4 w-4 text-emerald-400" />}
          >
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-3">
                <span className="font-medium text-emerald-200">Default Generation Policy</span>
                <StatusBadge label="LOCAL EXTRACTIVE DEFAULT" tone="success" />
              </div>
              {genHealth && (
                <pre className="max-h-48 overflow-auto rounded-lg border border-nexus-border bg-nexus-bg p-3 font-mono text-[11px] text-slate-300">
                  {JSON.stringify({ generation_health: genHealth, providers }, null, 2)}
                </pre>
              )}
            </div>
          </Panel>

          <Panel
            title="ML Routing & Artifact Verification"
            subtitle="Offline CPU classifier with zero external telemetry"
            action={<CheckCircle2 className="h-4 w-4 text-sky-400" />}
          >
            {routingStatus && (
              <pre className="max-h-56 overflow-auto rounded-lg border border-nexus-border bg-nexus-bg p-3 font-mono text-[11px] text-slate-300">
                {JSON.stringify(routingStatus, null, 2)}
              </pre>
            )}
          </Panel>

          <Panel
            title="4-Store Consistency & Vector Health"
            subtitle="SQLite · Qdrant nexus_text_v1 · Qdrant nexus_visual_v1 · SQLite FTS5 chunk_fts_v1 · Knowledge Graph"
            action={
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={reconciling}
                  onClick={() => void handleRunReconcile(true)}
                  className="rounded-lg border border-nexus-border bg-nexus-panel px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                >
                  Dry-Run Check
                </button>
                <button
                  type="button"
                  disabled={reconciling}
                  onClick={() => void handleRunReconcile(false)}
                  className="rounded-lg bg-sky-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  Repair Drift
                </button>
              </div>
            }
            className="lg:col-span-2"
          >
            {reconcileRes && (
              <div className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  <StatusBadge
                    label={reconcileRes.healthy ? 'ALL STORES HEALTHY' : 'DRIFT DETECTED'}
                    tone={reconcileRes.healthy ? 'success' : 'danger'}
                  />
                  <StatusBadge label={`Text Points: ${reconcileRes.qdrant_points_scanned}`} tone="info" />
                  <StatusBadge
                    label={`Visual Points: ${vectorHealth?.visual_qdrant_points_count ?? 0}`}
                    tone="purple"
                  />
                  <StatusBadge
                    label={`Orphans: ${reconcileRes.orphan_qdrant_points_detected + reconcileRes.orphan_sqlite_refs_detected}`}
                    tone="neutral"
                  />
                </div>
                <pre className="max-h-64 overflow-auto rounded-lg border border-nexus-border bg-nexus-bg p-3 font-mono text-[11px] text-slate-300">
                  {JSON.stringify(reconcileRes, null, 2)}
                </pre>
              </div>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
