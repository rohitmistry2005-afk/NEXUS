"""Phase 13 Cross-Modal Reasoning & Evidence Verification REST API v1 endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_reasoning_service
from backend.app.schemas.reasoning import ReasoningVerifyRequest, ReasoningVerifyResponse
from backend.app.services.reasoning_service import ReasoningService

router = APIRouter(prefix="/reasoning", tags=["Multimodal Reasoning"])


@router.post("/verify", response_model=ReasoningVerifyResponse)
def verify_cross_modal_claim(
    payload: ReasoningVerifyRequest,
    reasoning_service: ReasoningService = Depends(get_reasoning_service),
) -> ReasoningVerifyResponse:
    """Decompose, cross-correlate, & deterministically verify claims across KB modalities."""
    res = reasoning_service.verify_claim(
        query=payload.query,
        knowledge_base_id=str(payload.knowledge_base_id),
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        retrieval_mode=payload.retrieval_mode,
        top_k=payload.top_k,
        include_visual=payload.include_visual,
        include_structured=payload.include_structured,
        include_audio=payload.include_audio,
        include_video=payload.include_video,
        include_graph=payload.include_graph,
    )
    return ReasoningVerifyResponse.model_validate(res)
