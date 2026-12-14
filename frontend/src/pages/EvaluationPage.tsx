import { BarChart3, GitCompare, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';
import { evaluationApi } from '../api';
import type {
  ExperimentRunDetail,
  ExperimentRunSummary,
  RegressionComparisonResponse,
} from '../api/types';
import { EmptyState, ErrorBanner, LoadingSkeleton, Panel, StatusBadge } from '../components/ui';
import { formatBytes, formatDateTime, formatMs } from '../utils/format';

export function EvaluationPage() {
  const [runs, setRuns] = useState<ExperimentRunSummary[]>([]);
  const [baseline, setBaseline] = useState<ExperimentRunDetail | null>(null);
  const [selectedRun, setSelectedRun] = useState<ExperimentRunDetail | null>(null);
  const [candidateId, setCandidateId] = useState<string>('');
  const [comparison, setComparison] = useState<RegressionComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [runsRes, baseRes] = await Promise.allSettled([
        evaluationApi.listEvaluationRuns(30, 0),
        evaluationApi.getEvaluationBaseline(),
      ]);
      if (runsRes.status === 'fulfilled') {
        setRuns(runsRes.value.runs);
        if (runsRes.value.runs.length > 0) {
          const first = runsRes.value.runs[0];
          setCandidateId(first.id);
          const detail = await evaluationApi.getEvaluationRun(first.id);
          setSelectedRun(detail);
        }
      } else {
        setError('Failed to fetch persisted experiment runs.');
      }
      if (baseRes.status === 'fulfilled') {
        setBaseline(baseRes.value);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, []);

  const handleSelectRun = async (runId: string) => {
    try {
      const detail = await evaluationApi.getEvaluationRun(runId);
      setSelectedRun(detail);
      setCandidateId(runId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load run details.');
    }
  };

  const handleCompare = async () => {
    if (!candidateId) return;
    setError(null);
    try {
      const res = await evaluationApi.compareEvaluationRuns({
        baseline_run_id: baseline?.id ?? null,
        candidate_run_id: candidateId,
      });
      setComparison(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Run comparison failed.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Experiments & Benchmarks (Phase 14)</h1>
          <p className="text-xs text-slate-400">
            Seed-locked 12-suite benchmark history, baseline tracking & regression comparison
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadData()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-nexus-border bg-nexus-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Runs
        </button>
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {loading ? (
        <LoadingSkeleton rows={5} />
      ) : runs.length === 0 ? (
        <EmptyState
          icon={<BarChart3 className="h-5 w-5" />}
          title="No persisted experiment runs"
          description="Run scripts/run_experiments.py --mode fast --seed 42 --save-baseline to populate baseline metrics."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <Panel title="Persisted Runs" subtitle={`${runs.length} recorded run(s)`}>
            <div className="space-y-2 max-h-[520px] overflow-y-auto">
              {runs.map((run) => (
                <button
                  key={run.id}
                  type="button"
                  onClick={() => void handleSelectRun(run.id)}
                  className={`w-full rounded-lg border p-3 text-left text-xs transition ${
                    selectedRun?.id === run.id
                      ? 'border-sky-500/50 bg-sky-500/10 text-white'
                      : 'border-nexus-border bg-nexus-bg/80 text-slate-300 hover:bg-slate-800/50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold truncate">{run.run_name}</span>
                    <div className="flex items-center gap-1">
                      {run.is_baseline && <StatusBadge label="BASELINE" tone="purple" />}
                      <StatusBadge
                        label={run.overall_passed ? 'PASSED' : 'FAILED'}
                        tone={run.overall_passed ? 'success' : 'danger'}
                      />
                    </div>
                  </div>
                  <p className="mt-1 font-mono text-[10px] text-slate-400">
                    seed {run.seed} · {formatMs(run.total_duration_ms)} · {run.peak_rss_mb.toFixed(1)} MB RSS
                  </p>
                  <p className="text-[10px] text-slate-500">{formatDateTime(run.created_at)}</p>
                </button>
              ))}
            </div>
          </Panel>

          <div className="lg:col-span-2 space-y-6">
            <Panel
              title="Baseline vs Candidate Comparison"
              subtitle={
                baseline
                  ? `Active Baseline: ${baseline.run_name} (${baseline.id.slice(0, 8)})`
                  : 'No marked baseline run found'
              }
              action={
                <button
                  type="button"
                  disabled={!baseline || !candidateId}
                  onClick={() => void handleCompare()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  <GitCompare className="h-3.5 w-3.5" />
                  Compare Against Baseline
                </button>
              }
            >
              {comparison ? (
                <div className="space-y-3 text-xs">
                  <div className="flex flex-wrap gap-2">
                    <StatusBadge
                      label={comparison.overall_passed ? 'NO REGRESSIONS' : 'REGRESSION DETECTED'}
                      tone={comparison.overall_passed ? 'success' : 'danger'}
                    />
                    <StatusBadge label={`Improved: ${comparison.improved_metrics.length}`} tone="info" />
                    <StatusBadge label={`Regressed: ${comparison.regressed_metrics.length}`} tone="warning" />
                    <StatusBadge label={`Unchanged: ${comparison.unchanged_count}`} tone="neutral" />
                  </div>
                  {comparison.regressed_metrics.map((d) => (
                    <div
                      key={`${d.suite}-${d.metric_name}`}
                      className="rounded-lg border border-rose-500/40 bg-rose-950/40 p-2.5 text-rose-200"
                    >
                      {d.suite}.{d.metric_name}: {d.baseline_value} → {d.candidate_value} ({d.reason})
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-400">
                  Select any run and click Compare Against Baseline to verify tolerances.
                </p>
              )}
            </Panel>

            {selectedRun && (
              <Panel
                title={`Run Metrics: ${selectedRun.run_name}`}
                subtitle={`Config ${selectedRun.config_hash.slice(0, 16)} · Storage ${formatBytes(selectedRun.storage_bytes)}`}
              >
                <div className="max-h-96 overflow-auto rounded-lg border border-nexus-border">
                  <table className="min-w-full divide-y divide-nexus-border text-left text-xs">
                    <thead className="bg-nexus-bg text-slate-300">
                      <tr>
                        <th className="px-3 py-2">Suite</th>
                        <th className="px-3 py-2">Metric</th>
                        <th className="px-3 py-2">Value</th>
                        <th className="px-3 py-2">Threshold</th>
                        <th className="px-3 py-2">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-nexus-border/60 bg-nexus-surface">
                      {selectedRun.metrics.map((m) => (
                        <tr key={m.id}>
                          <td className="px-3 py-2 font-mono text-[11px] text-sky-300">{m.suite_name}</td>
                          <td className="px-3 py-2 text-slate-200">{m.metric_name}</td>
                          <td className="px-3 py-2 font-mono text-white">
                            {m.metric_value.toFixed(4)} {m.unit}
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-400">
                            {m.threshold !== null ? m.threshold : '—'}
                          </td>
                          <td className="px-3 py-2">
                            <StatusBadge
                              label={m.passed ? 'PASS' : 'FAIL'}
                              tone={m.passed ? 'success' : 'danger'}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
