"""Semantic vector search endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_search_service
from backend.app.schemas.vector import SemanticSearchRequest, SemanticSearchResponse
from backend.app.services.search_service import SearchService

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/semantic", response_model=SemanticSearchResponse)
def semantic_search(
    payload: SemanticSearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> SemanticSearchResponse:
    res = search_service.semantic_search(
        query=payload.query,
        top_k=payload.top_k,
        knowledge_base_id=str(payload.knowledge_base_id) if payload.knowledge_base_id else None,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        file_types=payload.file_types,
        min_score=payload.min_score,
        require_kb_scope=payload.require_kb_scope,
    )
    return SemanticSearchResponse(**res)
