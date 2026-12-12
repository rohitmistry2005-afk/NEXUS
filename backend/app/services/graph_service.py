"""Application service for KB-scoped Knowledge Graph inspection and multi-hop queries."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import EntityNotFoundError
from backend.app.database.models.knowledge_graph import KGEntity
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_search import GraphSearchService
from backend.app.graph.graph_traversal import GraphTraversalEngine


class GraphService:
    """Provides KB-isolated entity listing, neighborhood traversal, stats, and graph search."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        *,
        graph_repo: GraphRepository | None = None,
        graph_search: GraphSearchService | None = None,
        traversal_engine: GraphTraversalEngine | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._kb_repo = KnowledgeRepository()
        self._repo = graph_repo or GraphRepository()
        self._traversal = traversal_engine or GraphTraversalEngine(settings, graph_repo=self._repo)
        self._search = graph_search or GraphSearchService(
            settings, db, graph_repo=self._repo, traversal_engine=self._traversal
        )

    @property
    def search_service(self) -> GraphSearchService:
        return self._search

    def _assert_kb_exists(self, session, knowledge_base_id: str | None) -> None:
        if (
            knowledge_base_id is not None
            and self._kb_repo.get_by_id(session, knowledge_base_id) is None
        ):
            raise EntityNotFoundError(
                f"Knowledge base '{knowledge_base_id}' not found.",
                details={"knowledge_base_id": knowledge_base_id},
            )

    @staticmethod
    def _entity_to_dict(ent: KGEntity) -> dict[str, Any]:
        return {
            "id": ent.id,
            "knowledge_base_id": ent.knowledge_base_id,
            "canonical_name": ent.canonical_name,
            "normalized_key": ent.normalized_key,
            "entity_type": ent.entity_type,
            "aliases": list(ent.aliases_json or []),
            "mention_count": int(ent.mention_count),
            "first_seen_at": ent.first_seen_at,
            "updated_at": ent.updated_at,
        }

    def get_stats(self, *, knowledge_base_id: str | None = None) -> dict[str, Any]:
        with self._db.session_scope() as session:
            self._assert_kb_exists(session, knowledge_base_id)
            stats = self._repo.get_stats(session, knowledge_base_id=knowledge_base_id)
            stats["loaded_neural_models"] = 0
            return stats

    def list_entities(
        self,
        *,
        knowledge_base_id: str,
        entity_type: str | None = None,
        q: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            self._assert_kb_exists(session, knowledge_base_id)
            rows, total = self._repo.list_entities(
                session,
                knowledge_base_id=knowledge_base_id,
                entity_type=entity_type,
                q=q,
                offset=offset,
                limit=limit,
            )
            return {
                "knowledge_base_id": knowledge_base_id,
                "total": total,
                "offset": offset,
                "limit": limit,
                "items": [self._entity_to_dict(r) for r in rows],
            }

    def get_neighbors(
        self,
        *,
        entity_id: str,
        knowledge_base_id: str | None = None,
        max_hops: int = 1,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            self._assert_kb_exists(session, knowledge_base_id)
            ent = session.get(KGEntity, entity_id)
            if ent is None or (
                knowledge_base_id is not None and ent.knowledge_base_id != knowledge_base_id
            ):
                raise EntityNotFoundError(
                    f"Knowledge graph entity '{entity_id}' not found.",
                    details={"entity_id": entity_id},
                )
            hop_limit = max(1, min(3, int(max_hops)))
            trav = self._traversal.traverse(
                session,
                knowledge_base_id=ent.knowledge_base_id,
                seed_entities=[ent],
                max_hops=hop_limit,
                max_nodes=max_nodes,
                max_edges=max_edges,
            )
            return {
                "entity": self._entity_to_dict(ent),
                "knowledge_base_id": ent.knowledge_base_id,
                "max_hops": hop_limit,
                "hops_executed": trav.hops_executed,
                "truncated_by_budget": trav.truncated_by_budget,
                "traversal_ms": trav.traversal_ms,
                "nodes": [n.to_dict() for n in trav.nodes],
                "edges": [e.to_dict() for e in trav.edges],
                "paths": [p.to_dict() for p in trav.paths],
                "loaded_neural_models": 0,
            }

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
    ) -> dict[str, Any]:
        res = self._search.query(
            query=query,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            top_k=top_k,
            max_hops=max_hops,
            max_nodes=max_nodes,
            max_edges=max_edges,
            seed_entity_ids=seed_entity_ids,
        )
        out = res.to_dict()
        out["metadata"] = {
            "max_hops_configured": self._settings.kg_max_hops,
            "knowledge_graph_enabled": self._settings.knowledge_graph_enabled,
        }
        return out
