"""Orchestrates deterministic per-source Knowledge Graph extraction and lifecycle cleanup."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.database.models.chunk import Chunk
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.lexical_repository import infer_chunk_modality
from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.graph.relation_extractor import RelationExtractor


class GraphBuilder:
    """Extracts and persists KB-scoped Knowledge Graph facts across committed chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        entity_extractor: EntityExtractor | None = None,
        relation_extractor: RelationExtractor | None = None,
        graph_repo: GraphRepository | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._entity_extractor = entity_extractor or EntityExtractor()
        self._relation_extractor = relation_extractor or RelationExtractor()
        self._repo = graph_repo or GraphRepository()

    def index_source_chunks(
        self,
        session: Session,
        *,
        source_id: str,
        knowledge_base_id: str,
        content_generation: int,
        chunks: Iterable[Chunk],
    ) -> dict[str, int]:
        """Extract & persist entities/relations for active source chunks, pruning stale gens."""
        if not self._settings.knowledge_graph_enabled:
            return {"chunks_indexed": 0, "mentions_created": 0, "relations_created": 0}

        # Prune prior generations for this source cleanly before indexing the new generation
        self._repo.prune_below_generation(
            session,
            source_id=source_id,
            keep_generation=int(content_generation),
        )

        chunks_indexed = 0
        mentions_total = 0
        relations_total = 0
        max_rels = int(self._settings.kg_max_relations_per_chunk)

        for chunk in chunks:
            text = (chunk.text or "").strip()
            if not text:
                continue
            modality = infer_chunk_modality(chunk)
            chunk_meta: dict[str, Any] = {}
            if chunk.page_number is not None:
                chunk_meta["page_number"] = int(chunk.page_number)
            if chunk.audio_start_ms is not None:
                chunk_meta["audio_start_ms"] = int(chunk.audio_start_ms)
            if chunk.audio_end_ms is not None:
                chunk_meta["audio_end_ms"] = int(chunk.audio_end_ms)
            if chunk.video_timestamp_ms is not None:
                chunk_meta["video_timestamp_ms"] = int(chunk.video_timestamp_ms)
            if chunk.video_frame_id is not None:
                chunk_meta["video_frame_id"] = str(chunk.video_frame_id)

            entities = self._entity_extractor.extract(text)
            relations = self._relation_extractor.extract(
                text, entities, max_relations=max_rels
            )
            m_cnt, r_cnt = self._repo.upsert_chunk_graph(
                session,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                chunk_id=chunk.id,
                content_generation=int(content_generation),
                modality=modality,
                chunk_metadata=chunk_meta,
                entities=entities,
                relations=relations,
            )
            chunks_indexed += 1
            mentions_total += m_cnt
            relations_total += r_cnt

        return {
            "chunks_indexed": chunks_indexed,
            "mentions_created": mentions_total,
            "relations_created": relations_total,
        }
