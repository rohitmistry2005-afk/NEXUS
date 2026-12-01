"""Citation evidence inspection REST API endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_generation_manager
from backend.app.schemas.rag import CitationDetailResponse
from backend.app.services.generation_manager import GenerationManager

router = APIRouter(prefix="/citations", tags=["Citations"])


@router.get("/{citation_id}", response_model=CitationDetailResponse)
def get_citation_detail(
    citation_id: UUID,
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> CitationDetailResponse:
    res = generation_manager.get_citation(str(citation_id))
    return CitationDetailResponse.model_validate(res)
