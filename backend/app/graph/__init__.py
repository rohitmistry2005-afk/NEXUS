"""Phase 12 SQLite-backed Knowledge Graph package."""

from backend.app.graph.contracts import (
    EntityType,
    ExtractedEntity,
    ExtractedRelation,
    GraphEdge,
    GraphNode,
    GraphPath,
    GraphQueryResult,
    RelationType,
)
from backend.app.graph.entity_extractor import EntityExtractor, normalize_entity_key
from backend.app.graph.graph_builder import GraphBuilder
from backend.app.graph.graph_search import GraphSearchService
from backend.app.graph.graph_traversal import GraphTraversalEngine
from backend.app.graph.relation_extractor import RelationExtractor

__all__ = [
    "EntityExtractor",
    "EntityType",
    "ExtractedEntity",
    "ExtractedRelation",
    "GraphBuilder",
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "GraphQueryResult",
    "GraphSearchService",
    "GraphTraversalEngine",
    "RelationExtractor",
    "RelationType",
    "normalize_entity_key",
]
