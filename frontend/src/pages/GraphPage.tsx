import { Layers, Loader2, Network, Search } from 'lucide-react';
import { useEffect, useState } from 'react';
import { graphApi } from '../api';
import type {
  GraphEdgeItem,
  GraphEntityItem,
  GraphNodeItem,
  GraphPathItem,
  GraphStatsResponse,
} from '../api/types';
import { EmptyState, ErrorBanner, Panel, StatusBadge } from '../components/ui';

function SimpleGraphSvg({
  nodes,
  edges,
  onSelectNode,
}: {
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
  onSelectNode: (entityId: string) => void;
}) {
  if (nodes.length === 0) return null;
  const visibleNodes = nodes.slice(0, 18);
  const cx = 320;
  const cy = 180;
  const positions = new Map<string, { x: number; y: number }>();

  visibleNodes.forEach((node, idx) => {
    if (idx === 0 && node.is_seed) {
      positions.set(node.entity_id, { x: cx, y: cy });
      return;
    }
    const angle = (2 * Math.PI * idx) / Math.max(visibleNodes.length, 1);
    const radius = node.hop_distance <= 1 ? 110 : 155;
    positions.set(node.entity_id, {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
    });
  });

  return (
    <svg
      viewBox="0 0 640 360"
      className="h-80 w-full rounded-xl border border-nexus-border bg-nexus-bg"
      role="img"
      aria-label="Knowledge Graph Visualization"
    >
      {edges.map((edge) => {
        const src = positions.get(edge.source_entity_id);
        const dst = positions.get(edge.target_entity_id);
        if (!src || !dst) return null;
        const mx = (src.x + dst.x) / 2;
        const my = (src.y + dst.y) / 2;
        return (
          <g key={edge.relation_id}>
            <line
              x1={src.x}
              y1={src.y}
              x2={dst.x}
              y2={dst.y}
              stroke="#334155"
              strokeWidth={1.5}
            />
            <text
              x={mx}
              y={my - 4}
              fill="#94a3b8"
              fontSize="9"
              textAnchor="middle"
            >
              {edge.relation_type}
            </text>
          </g>
        );
      })}
      {visibleNodes.map((node) => {
        const pos = positions.get(node.entity_id);
        if (!pos) return null;
        return (
          <g
            key={node.entity_id}
            className="cursor-pointer"
            onClick={() => onSelectNode(node.entity_id)}
          >
            <circle
              cx={pos.x}
              cy={pos.y}
              r={node.is_seed ? 18 : 13}
              fill={node.is_seed ? '#0284c7' : '#1e293b'}
              stroke={node.is_seed ? '#38bdf8' : '#475569'}
              strokeWidth={2}
            />
            <text
              x={pos.x}
              y={pos.y + 24}
              fill="#e2e8f0"
              fontSize="10"
              fontWeight="600"
              textAnchor="middle"
            >
              {node.canonical_name.slice(0, 20)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function GraphPage({ selectedKbId }: { selectedKbId: string }) {
  const [stats, setStats] = useState<GraphStatsResponse | null>(null);
  const [entities, setEntities] = useState<GraphEntityItem[]>([]);
  const [filterText, setFilterText] = useState('');
  const [entityType, setEntityType] = useState('');
  const [queryText, setQueryText] = useState('');
  const [maxHops, setMaxHops] = useState(2);

  const [graphNodes, setGraphNodes] = useState<GraphNodeItem[]>([]);
  const [graphEdges, setGraphEdges] = useState<GraphEdgeItem[]>([]);
  const [graphPaths, setGraphPaths] = useState<GraphPathItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadGraphOverview = async () => {
    if (!selectedKbId) {
      setStats(null);
      setEntities([]);
      return;
    }
    setError(null);
    try {
      const [st, ent] = await Promise.all([
        graphApi.getGraphStats(selectedKbId),
        graphApi.listGraphEntities({
          knowledge_base_id: selectedKbId,
          q: filterText || undefined,
          entity_type: entityType || undefined,
          limit: 50,
        }),
      ]);
      setStats(st);
      setEntities(ent.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Knowledge Graph.');
    }
  };

  useEffect(() => {
    setGraphNodes([]);
    setGraphEdges([]);
    setGraphPaths([]);
    void loadGraphOverview();
  }, [selectedKbId, entityType]);

  const handleInspectEntity = async (entityId: string) => {
    if (!selectedKbId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await graphApi.getEntityNeighbors({
        entityId,
        knowledge_base_id: selectedKbId,
        max_hops: maxHops,
      });
      setGraphNodes(res.nodes);
      setGraphEdges(res.edges);
      setGraphPaths(res.paths);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to expand entity neighborhood.');
    } finally {
      setLoading(false);
    }
  };

  const handleGraphQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedKbId || !queryText.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await graphApi.queryGraph({
        query: queryText.trim(),
        knowledge_base_id: selectedKbId,
        max_hops: maxHops,
      });
      setGraphNodes(res.nodes);
      setGraphEdges(res.edges);
      setGraphPaths(res.paths);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Graph traversal query failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Knowledge Graph Explorer</h1>
          <p className="text-xs text-slate-400">
            KB-scoped SQLite entity extraction, typed relationships & bounded multi-hop BFS traversal
          </p>
        </div>
        {stats && (
          <div className="flex flex-wrap gap-2">
            <StatusBadge label={`${stats.entities_count} Entities`} tone="info" />
            <StatusBadge label={`${stats.relations_count} Relations`} tone="purple" />
            <StatusBadge label={`${stats.mentions_count} Mentions`} tone="success" />
            <StatusBadge label={`Neural Loads: ${stats.loaded_neural_models}`} tone="neutral" />
          </div>
        )}
      </div>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {!selectedKbId ? (
        <EmptyState
          icon={<Layers className="h-5 w-5" />}
          title="No Knowledge Base selected"
          description="Select an active Knowledge Base in the sidebar to explore extracted entities and paths."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <Panel
            title="Entities"
            subtitle="Click any entity to explore its neighborhood"
          >
            <div className="space-y-2 mb-3">
              <div className="flex gap-1.5">
                <input
                  type="text"
                  placeholder="Filter entities..."
                  value={filterText}
                  onChange={(e) => setFilterText(e.target.value)}
                  className="flex-1 rounded-lg border border-nexus-border bg-nexus-bg px-2.5 py-1.5 text-xs text-white"
                />
                <button
                  type="button"
                  onClick={() => void loadGraphOverview()}
                  className="rounded-lg border border-nexus-border bg-nexus-panel px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
                >
                  Filter
                </button>
              </div>
              <select
                aria-label="Filter Entity Type"
                value={entityType}
                onChange={(e) => setEntityType(e.target.value)}
                className="w-full rounded-lg border border-nexus-border bg-nexus-bg px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="">All Entity Types</option>
                {Object.keys(stats?.entities_by_type ?? {}).map((t) => (
                  <option key={t} value={t}>
                    {t} ({stats?.entities_by_type[t]})
                  </option>
                ))}
              </select>
            </div>

            <div className="max-h-96 space-y-1.5 overflow-y-auto">
              {entities.map((ent) => (
                <button
                  key={ent.id}
                  type="button"
                  onClick={() => void handleInspectEntity(ent.id)}
                  className="flex w-full items-center justify-between gap-2 rounded-lg border border-nexus-border bg-nexus-bg/80 px-3 py-2 text-left text-xs hover:border-sky-500/40"
                >
                  <span className="font-semibold text-slate-100 truncate">{ent.canonical_name}</span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <StatusBadge label={ent.entity_type} tone="purple" />
                    <span className="font-mono text-[10px] text-slate-400">×{ent.mention_count}</span>
                  </div>
                </button>
              ))}
              {entities.length === 0 && (
                <p className="text-xs text-slate-400">No graph entities found in this KB.</p>
              )}
            </div>
          </Panel>

          <div className="lg:col-span-2 space-y-6">
            <Panel
              title="Multi-Hop Traversal & Subgraph"
              action={<Network className="h-4 w-4 text-cyan-400" />}
            >
              <form onSubmit={handleGraphQuery} className="mb-4 flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={queryText}
                  onChange={(e) => setQueryText(e.target.value)}
                  placeholder="Query relationships (e.g. What depends on Qdrant?)"
                  className="flex-1 min-w-[220px] rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs text-white"
                />
                <label className="flex items-center gap-1.5 text-xs text-slate-300">
                  <span>Hops</span>
                  <select
                    value={maxHops}
                    onChange={(e) => setMaxHops(Number(e.target.value))}
                    className="rounded-lg border border-nexus-border bg-nexus-bg px-2 py-2 text-xs text-white"
                  >
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                  </select>
                </label>
                <button
                  type="submit"
                  disabled={loading || !queryText.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                  Traverse
                </button>
              </form>

              {graphNodes.length === 0 ? (
                <EmptyState
                  title="Select an entity or run a traversal query"
                  description="NEXUS will plot connected entities, typed predicates, and evidence snippets."
                />
              ) : (
                <div className="space-y-4">
                  <SimpleGraphSvg
                    nodes={graphNodes}
                    edges={graphEdges}
                    onSelectNode={(id) => void handleInspectEntity(id)}
                  />

                  {graphPaths.length > 0 && (
                    <div className="space-y-1.5">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Extracted Paths
                      </h3>
                      {graphPaths.slice(0, 6).map((p, idx) => (
                        <div
                          key={idx}
                          className="rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs text-slate-200"
                        >
                          {p.nodes.join(' → ')} ({p.hops} hop{p.hops > 1 ? 's' : ''})
                        </div>
                      ))}
                    </div>
                  )}

                  {graphEdges.length > 0 && (
                    <div className="space-y-1.5">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Evidence Snippets
                      </h3>
                      {graphEdges.slice(0, 6).map((edge) => (
                        <div
                          key={edge.relation_id}
                          className="rounded-lg border border-nexus-border bg-nexus-bg px-3 py-2 text-xs"
                        >
                          <div className="font-semibold text-sky-300">
                            {edge.source_name} —[{edge.relation_type}]→ {edge.target_name}
                          </div>
                          {edge.evidence_snippets[0] && (
                            <p className="mt-1 text-[11px] text-slate-300">
                              {edge.evidence_snippets[0]}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </Panel>
          </div>
        </div>
      )}
    </div>
  );
}
