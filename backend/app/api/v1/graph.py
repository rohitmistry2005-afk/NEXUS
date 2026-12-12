"""Phase 12 Knowledge Graph API v1 endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_graph_service
from backend.app.schemas.graph import (
    GraphEntityListResponse,
    GraphNeighborsResponse,
    GraphQueryRequest,
    GraphQueryResponse,
    GraphStatsResponse,
)
from backend.app.services.graph_service import GraphService

router = APIRouter(prefix="/graph", tags=["Knowledge Graph"])


@router.get("/stats", response_model=GraphStatsResponse)
def get_graph_stats(
    knowledge_base_id: UUID | None = None,
    graph_service: GraphService = Depends(get_graph_service),
) -> GraphStatsResponse:
    res = graph_service.get_stats(
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None
    )
    return GraphStatsResponse.model_validate(res)


@router.get("/entities", response_model=GraphEntityListResponse)
def list_graph_entities(
    knowledge_base_id: UUID,
    entity_type: str | None = None,
    q: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    graph_service: GraphService = Depends(get_graph_service),
) -> GraphEntityListResponse:
    res = graph_service.list_entities(
        knowledge_base_id=str(knowledge_base_id),
        entity_type=entity_type,
        q=q,
        offset=offset,
        limit=limit,
    )
    return GraphEntityListResponse.model_validate(res)


@router.get("/entities/{entity_id}/neighbors", response_model=GraphNeighborsResponse)
def get_entity_neighbors(
    entity_id: UUID,
    knowledge_base_id: UUID | None = None,
    max_hops: int = Query(default=1, ge=1, le=3),
    max_nodes: int | None = Query(default=None, ge=1, le=250),
    max_edges: int | None = Query(default=None, ge=1, le=500),
    graph_service: GraphService = Depends(get_graph_service),
) -> GraphNeighborsResponse:
    res = graph_service.get_neighbors(
        entity_id=str(entity_id),
        knowledge_base_id=str(knowledge_base_id) if knowledge_base_id else None,
        max_hops=max_hops,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )
    return GraphNeighborsResponse.model_validate(res)


@router.post("/query", response_model=GraphQueryResponse)
def query_knowledge_graph(
    payload: GraphQueryRequest,
    graph_service: GraphService = Depends(get_graph_service),
) -> GraphQueryResponse:
    res = graph_service.query(
        query=payload.query,
        knowledge_base_id=str(payload.knowledge_base_id),
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        top_k=payload.top_k,
        max_hops=payload.max_hops,
        max_nodes=payload.max_nodes,
        max_edges=payload.max_edges,
        seed_entity_ids=(
            [str(eid) for eid in payload.seed_entity_ids] if payload.seed_entity_ids else None
        ),
    )
    return GraphQueryResponse.model_validate(res)
