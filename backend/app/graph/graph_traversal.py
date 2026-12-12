"""Bounded deterministic multi-hop BFS Knowledge Graph traversal engine."""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.database.models.knowledge_graph import KGEntity
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.graph.contracts import GraphEdge, GraphNode, GraphPath


@dataclass(frozen=True)
class TraversalOutput:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    paths: list[GraphPath]
    chunk_scores: dict[str, tuple[float, int, list[str], list[str]]]
    hops_executed: int
    truncated_by_budget: bool
    traversal_ms: float


class GraphTraversalEngine:
    """Executes cycle-safe, budget-capped multi-hop BFS over KB-scoped KG tables."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        graph_repo: GraphRepository | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._repo = graph_repo or GraphRepository()

    def traverse(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        seed_entities: list[KGEntity],
        max_hops: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        deadline_seconds: float = 2.0,
    ) -> TraversalOutput:
        """Run deterministic multi-hop BFS keeping strict KB scope, cycle checks, & budgets."""
        started = time.perf_counter()
        if not seed_entities:
            return TraversalOutput(
                nodes=[],
                edges=[],
                paths=[],
                chunk_scores={},
                hops_executed=0,
                truncated_by_budget=False,
                traversal_ms=0.0,
            )

        raw_hops = max_hops if max_hops is not None else self._settings.kg_max_hops
        hop_cap = max(1, min(3, int(raw_hops)))
        node_cap = max(
            1,
            int(max_nodes if max_nodes is not None else self._settings.kg_max_nodes_per_query),
        )
        edge_cap = max(
            1,
            int(max_edges if max_edges is not None else self._settings.kg_max_edges_per_query),
        )
        deadline = started + max(0.05, float(deadline_seconds))

        node_map: dict[str, KGEntity] = {e.id: e for e in seed_entities[:node_cap]}
        node_hop: dict[str, int] = {e.id: 0 for e in seed_entities[:node_cap]}
        seed_ids = set(node_map.keys())
        truncated = len(seed_entities) > node_cap

        collected_edges: dict[str, GraphEdge] = {}
        collected_paths: list[GraphPath] = []
        # chunk_id -> (best_score, min_hops, best_path_nodes, matched_entity_names)
        chunk_scores: dict[str, tuple[float, int, list[str], list[str]]] = {}
        hops_executed = 0

        # Record 0-hop seed mention chunks first
        for ent in seed_entities[:node_cap]:
            s_chunks = self._repo.get_active_mention_chunks_for_entity(
                session, knowledge_base_id=knowledge_base_id, entity_id=ent.id
            )
            for cid in s_chunks:
                self._update_chunk_score(
                    chunk_scores,
                    chunk_id=cid,
                    score=1.0,
                    hops=0,
                    path_nodes=[ent.canonical_name],
                    matched_entity=ent.canonical_name,
                )

        # Level-by-level BFS so incident edges for each depth are fetched in batched SQL queries
        visited_for_expansion: set[str] = set()
        current_frontier = list(node_map.keys())
        frontier_states: dict[
            str, list[tuple[list[str], list[str], list[str], float, list[str]]]
        ] = {
            eid: [( [node_map[eid].canonical_name], [eid], [], 1.0, [] )]
            for eid in current_frontier
        }

        for depth in range(1, hop_cap + 1):
            if not current_frontier or len(collected_edges) >= edge_cap:
                break
            if time.perf_counter() >= deadline:
                truncated = True
                break

            to_expand = [eid for eid in current_frontier if eid not in visited_for_expansion]
            if not to_expand:
                break
            visited_for_expansion.update(to_expand)

            incident_rels = self._repo.get_incident_relations(
                session, knowledge_base_id=knowledge_base_id, entity_ids=to_expand
            )
            if not incident_rels:
                break

            # Preload neighbor KGEntity rows cleanly in one batch
            neighbor_ids_needed = {
                rid
                for rel in incident_rels
                for rid in (rel.source_entity_id, rel.target_entity_id)
                if rid not in node_map
            }
            if neighbor_ids_needed:
                fetched = list(
                    session.scalars(
                        select(KGEntity).where(
                            KGEntity.id.in_(list(neighbor_ids_needed)),
                            KGEntity.knowledge_base_id == knowledge_base_id,
                        )
                    ).all()
                )
                for nent in fetched:
                    node_map[nent.id] = nent

            next_frontier: list[str] = []
            next_states: dict[
                str, list[tuple[list[str], list[str], list[str], float, list[str]]]
            ] = {}

            for rel in incident_rels:
                if len(collected_edges) >= edge_cap or time.perf_counter() >= deadline:
                    truncated = True
                    break

                # Fetch active (ready, current-generation) evidence for this edge
                ev_rows = self._repo.get_active_evidence_for_relation(
                    session, knowledge_base_id=knowledge_base_id, relation_id=rel.id
                )
                if not ev_rows:
                    continue

                src_ent = node_map.get(rel.source_entity_id)
                tgt_ent = node_map.get(rel.target_entity_id)
                if src_ent is None or tgt_ent is None:
                    continue

                # Determine which endpoint(s) are on the frontier and traverse to neighbor(s)
                directions: list[tuple[str, str, str]] = []
                if rel.source_entity_id in frontier_states:
                    directions.append(
                        (rel.source_entity_id, rel.target_entity_id, rel.relation_type)
                    )
                if rel.target_entity_id in frontier_states:
                    directions.append(
                        (rel.target_entity_id, rel.source_entity_id, f"INV:{rel.relation_type}")
                    )

                edge_chunk_ids = list(dict.fromkeys(ev.chunk_id for ev in ev_rows))
                edge_snippets = [ev.evidence_snippet for ev in ev_rows[:3]]

                for cur_id, nbr_id, edge_label in directions:
                    if nbr_id not in node_map:
                        continue
                    nbr_ent = node_map[nbr_id]
                    # Check node budget before admitting new neighbor
                    if nbr_id not in node_hop:
                        if len(node_hop) >= node_cap:
                            truncated = True
                            continue
                        node_hop[nbr_id] = depth
                        next_frontier.append(nbr_id)

                    if rel.id not in collected_edges:
                        if len(collected_edges) >= edge_cap:
                            truncated = True
                            break
                        collected_edges[rel.id] = GraphEdge(
                            relation_id=rel.id,
                            source_entity_id=src_ent.id,
                            source_name=src_ent.canonical_name,
                            target_entity_id=tgt_ent.id,
                            target_name=tgt_ent.canonical_name,
                            relation_type=rel.relation_type,
                            confidence=round(float(rel.confidence), 4),
                            evidence_count=len(ev_rows),
                            hop_depth=depth,
                            supporting_chunk_ids=edge_chunk_ids,
                            evidence_snippets=edge_snippets,
                        )
                        hops_executed = max(hops_executed, depth)

                    # Extend top frontier path without cycles
                    cur_states = frontier_states.get(cur_id, [])[:2]
                    for p_names, p_ids, p_edges, p_conf, p_chunks in cur_states:
                        if nbr_id in p_ids:
                            continue
                        new_names = [*p_names, nbr_ent.canonical_name]
                        new_ids = [*p_ids, nbr_id]
                        new_edges = [*p_edges, edge_label]
                        new_conf = round(float(p_conf) * float(rel.confidence), 4)
                        new_chunks = list(dict.fromkeys([*p_chunks, *edge_chunk_ids]))
                        collected_paths.append(
                            GraphPath(
                                nodes=new_names,
                                node_ids=new_ids,
                                edges=new_edges,
                                hops=depth,
                                confidence=new_conf,
                                supporting_chunk_ids=new_chunks,
                            )
                        )
                        hops_executed = max(hops_executed, depth)
                        next_states.setdefault(nbr_id, []).append(
                            (new_names, new_ids, new_edges, new_conf, new_chunks)
                        )
                        for cid in new_chunks:
                            hop_score = round(new_conf / (1.0 + 0.35 * depth), 4)
                            self._update_chunk_score(
                                chunk_scores,
                                chunk_id=cid,
                                score=hop_score,
                                hops=depth,
                                path_nodes=new_names,
                                matched_entity=p_names[0],
                            )
                        # Also attach chunks directly mentioning the reached node
                        nbr_mention_chunks = self._repo.get_active_mention_chunks_for_entity(
                            session, knowledge_base_id=knowledge_base_id, entity_id=nbr_id
                        )
                        for cid in nbr_mention_chunks:
                            hop_score = round((new_conf * 0.9) / (1.0 + 0.35 * depth), 4)
                            self._update_chunk_score(
                                chunk_scores,
                                chunk_id=cid,
                                score=hop_score,
                                hops=depth,
                                path_nodes=new_names,
                                matched_entity=nbr_ent.canonical_name,
                            )

            current_frontier = next_frontier
            frontier_states = next_states

        # Sort paths cleanly: prioritize multi-hop bridging or highest confidence / shortest hop
        collected_paths.sort(key=lambda p: (-p.confidence, p.hops, p.nodes))

        nodes_out = [
            GraphNode(
                entity_id=node_map[eid].id,
                canonical_name=node_map[eid].canonical_name,
                normalized_key=node_map[eid].normalized_key,
                entity_type=node_map[eid].entity_type,
                aliases=list(node_map[eid].aliases_json or []),
                mention_count=int(node_map[eid].mention_count),
                hop_distance=hop_d,
                is_seed=(eid in seed_ids),
            )
            for eid, hop_d in sorted(
                node_hop.items(),
                key=lambda item: (
                    item[1],
                    -node_map[item[0]].mention_count,
                    node_map[item[0]].canonical_name,
                ),
            )
        ]

        edges_out = sorted(
            collected_edges.values(),
            key=lambda e: (e.hop_depth, -e.confidence, e.source_name, e.target_name),
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return TraversalOutput(
            nodes=nodes_out,
            edges=edges_out,
            paths=collected_paths[:50],
            chunk_scores=chunk_scores,
            hops_executed=hops_executed,
            truncated_by_budget=truncated,
            traversal_ms=elapsed_ms,
        )

    @staticmethod
    def _update_chunk_score(
        store: dict[str, tuple[float, int, list[str], list[str]]],
        *,
        chunk_id: str,
        score: float,
        hops: int,
        path_nodes: list[str],
        matched_entity: str,
    ) -> None:
        existing = store.get(chunk_id)
        if existing is None:
            store[chunk_id] = (score, hops, list(path_nodes), [matched_entity])
            return
        prev_score, prev_hops, prev_path, prev_matched = existing
        merged_matched = list(dict.fromkeys([*prev_matched, matched_entity]))
        if hops > prev_hops and len(path_nodes) > len(prev_path) and score >= prev_score * 0.7:
            # Prefer informative multi-hop path if score is comparable
            store[chunk_id] = (max(score, prev_score), hops, list(path_nodes), merged_matched)
        elif score > prev_score:
            store[chunk_id] = (score, hops, list(path_nodes), merged_matched)
        else:
            store[chunk_id] = (prev_score, prev_hops, prev_path, merged_matched)
