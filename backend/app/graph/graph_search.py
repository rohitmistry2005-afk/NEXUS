"""Zero-neural Knowledge Graph multi-hop search & ResultHydrator evidence hydration."""

from __future__ import annotations

import time
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationError
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.contracts import GraphNode, GraphQueryResult
from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.graph.graph_traversal import GraphTraversalEngine
from backend.app.retrieval.evidence_contracts import RetrievedEvidence
from backend.app.retrieval.lexical_search import validate_retrieval_scope
from backend.app.retrieval.result_hydrator import ResultHydrator


class GraphSearchService:
    """Executes KB-scoped multi-hop graph search and hydrates verified SQLite chunk evidence."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        *,
        graph_repo: GraphRepository | None = None,
        entity_extractor: EntityExtractor | None = None,
        traversal_engine: GraphTraversalEngine | None = None,
        hydrator: ResultHydrator | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._repo = graph_repo or GraphRepository()
        self._entity_extractor = entity_extractor or EntityExtractor()
        self._traversal = traversal_engine or GraphTraversalEngine(
            settings, graph_repo=self._repo
        )
        self._hydrator = hydrator or ResultHydrator(settings=settings, db=db)

    def query(
        self,
        *,
        query: str,
        knowledge_base_id: str,
        source_ids: list[str] | None = None,
        top_k: int = 8,
        max_hops: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        seed_entity_ids: list[str] | None = None,
    ) -> GraphQueryResult:
        """Traverse the KB Knowledge Graph and hydrate supporting chunk evidences cleanly."""
        started = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query and not seed_entity_ids:
            raise ValidationError("Graph query must be non-empty when seed_entity_ids is omitted.")

        kb_id = knowledge_base_id
        allowed_source_ids = validate_retrieval_scope(
            self._db,
            knowledge_base_id=kb_id,
            source_ids=source_ids,
            require_kb_scope=True,
            scope_label="knowledge graph query",
        )

        if not self._settings.knowledge_graph_enabled:
            return GraphQueryResult(
                query=cleaned_query,
                knowledge_base_id=kb_id,
                seed_entities=[],
                nodes=[],
                edges=[],
                paths=[],
                evidences=[],
                hops_executed=0,
                truncated_by_budget=False,
                traversal_ms=0.0,
                loaded_neural_models=0,
            )

        with self._db.session_scope() as session:
            seeds = []
            if seed_entity_ids:
                for eid in seed_entity_ids:
                    from backend.app.database.models.knowledge_graph import KGEntity

                    ent = session.get(KGEntity, eid)
                    if ent is not None and ent.knowledge_base_id == kb_id:
                        seeds.append(ent)
            if not seeds and cleaned_query:
                cands = self._entity_extractor.extract_query_candidates(cleaned_query)
                seeds = self._repo.find_seed_entities(
                    session,
                    knowledge_base_id=kb_id,
                    candidate_keys=cands,
                    limit=10,
                )

            trav = self._traversal.traverse(
                session,
                knowledge_base_id=kb_id,
                seed_entities=seeds,
                max_hops=max_hops,
                max_nodes=max_nodes,
                max_edges=max_edges,
            )

        # Rank candidate chunks by (graph score desc, hop count) cleanly before hydrating
        ranked_cids = sorted(
            trav.chunk_scores.keys(),
            key=lambda cid: (-trav.chunk_scores[cid][0], trav.chunk_scores[cid][1], cid),
        )[: max(1, int(top_k)) * 2]

        bm25_placeholder = {cid: float(trav.chunk_scores[cid][0]) for cid in ranked_cids}
        hydrated = self._hydrator.hydrate_chunks_by_ids(
            ranked_cids,
            bm25_scores_by_chunk=bm25_placeholder,
            required_kb_id=kb_id,
            allowed_source_ids=allowed_source_ids,
        )

        evidences_out: list[dict[str, Any]] = []
        for idx, cand in enumerate(hydrated.candidates[: max(1, int(top_k))], start=1):
            cid = cand["chunk_id"]
            g_score, g_hops, g_path, matched_ents = trav.chunk_scores[cid]
            ev_obj = RetrievedEvidence(
                rank=idx,
                score=round(float(g_score), 6),
                chunk_id=cand["chunk_id"],
                source_id=cand["source_id"],
                knowledge_base_id=cand["knowledge_base_id"],
                source_filename=cand["source_filename"],
                media_type=cand["media_type"],
                file_extension=cand["file_extension"],
                text=cand["text"],
                token_count=cand["token_count"],
                sequence_index=cand["sequence_index"],
                content_generation=cand["content_generation"],
                active_index_generation=cand["active_index_generation"],
                model_version="kg-bfs-v1",
                model_revision="sqlite-kg",
                chunk_content_hash=cand["chunk_content_hash"],
                contributing_content_unit_ids=cand["contributing_content_unit_ids"],
                page_number=cand.get("page_number"),
                paragraph_index=cand.get("paragraph_index"),
                heading_path=cand.get("heading_path", []),
                line_start=cand.get("line_start"),
                line_end=cand.get("line_end"),
                bounding_box=cand.get("bounding_box"),
                audio_asset_id=cand.get("audio_asset_id"),
                audio_transcript_id=cand.get("audio_transcript_id"),
                audio_start_ms=cand.get("audio_start_ms"),
                audio_end_ms=cand.get("audio_end_ms"),
                video_asset_id=cand.get("video_asset_id"),
                video_frame_id=cand.get("video_frame_id"),
                video_timestamp_ms=cand.get("video_timestamp_ms"),
                normalized_start_offset=cand["normalized_start_offset"],
                normalized_end_offset=cand["normalized_end_offset"],
                extraction_completeness=cand["extraction_completeness"],
                ocr_required=cand["ocr_required"],
                processing_warnings=cand.get("processing_warnings", []),
                qdrant_point_id="",
                modality=cand.get("modality", "document"),
                retrieval_mode="graph",
                retrieval_channels=["graph"],
                bm25_score=None,
                dense_score=None,
                rrf_score=None,
                rerank_score=None,
                graph_hops=g_hops,
                graph_path=g_path,
                matched_entities=matched_ents,
                metadata=cand.get("metadata", {}),
            )
            evidences_out.append(ev_obj.to_dict())

        seed_nodes = [n for n in trav.nodes if n.is_seed]
        if not seed_nodes and seeds:
            seed_nodes = [
                GraphNode(
                    entity_id=s.id,
                    canonical_name=s.canonical_name,
                    normalized_key=s.normalized_key,
                    entity_type=s.entity_type,
                    aliases=list(s.aliases_json or []),
                    mention_count=int(s.mention_count),
                    hop_distance=0,
                    is_seed=True,
                )
                for s in seeds
            ]

        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return GraphQueryResult(
            query=cleaned_query,
            knowledge_base_id=kb_id,
            seed_entities=seed_nodes,
            nodes=trav.nodes,
            edges=trav.edges,
            paths=trav.paths,
            evidences=evidences_out,
            hops_executed=trav.hops_executed,
            truncated_by_budget=trav.truncated_by_budget,
            traversal_ms=total_ms,
            loaded_neural_models=0,
        )
