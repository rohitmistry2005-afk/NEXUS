"""Phase 11 ML query classification, routing analysis, and classifier status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.api.dependencies import get_query_router
from backend.app.core.exceptions import EntityNotFoundError
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.schemas.routing import RoutingAnalyzeRequest, RoutingDecisionResponse

router = APIRouter(prefix="/routing", tags=["Routing"])


@router.post("/analyze", response_model=RoutingDecisionResponse)
def analyze_query_route(
    payload: RoutingAnalyzeRequest,
    request: Request,
    query_router: IntelligentQueryRouter = Depends(get_query_router),
) -> RoutingDecisionResponse:
    """Classify query intent, complexity, and resource-aware retrieval strategy cleanly."""
    kb_id = str(payload.knowledge_base_id) if payload.knowledge_base_id else None
    if kb_id is not None:
        kb_service = request.app.state.container.knowledge_service
        if not kb_service.get(kb_id):
            raise EntityNotFoundError(
                f"Knowledge base '{kb_id}' not found.",
                details={"knowledge_base_id": kb_id},
            )
    decision = query_router.route(
        query=payload.query,
        knowledge_base_id=kb_id,
        explicit_retrieval_mode=payload.explicit_retrieval_mode,
        requested_top_k=payload.top_k,
        include_visual_requested=payload.include_visual,
        include_structured_requested=payload.include_structured,
        include_audio_requested=payload.include_audio,
        include_video_requested=payload.include_video,
    )
    return RoutingDecisionResponse.model_validate(decision.to_dict())


@router.get("/status")
def get_routing_status(
    request: Request,
    query_router: IntelligentQueryRouter = Depends(get_query_router),
) -> dict[str, object]:
    """Return Phase 11 ML classifier artifact verification and policy configuration."""
    settings = request.app.state.container.settings
    query_router.classifier.ensure_loaded()
    return {
        "enabled": settings.intelligent_routing_enabled,
        "confidence_threshold": settings.routing_confidence_threshold,
        "resource_fallback_enabled": settings.routing_resource_fallback_enabled,
        "classifier_version": "nexus-intent-clf-v1",
        "artifact_sha256": query_router.classifier.artifact_sha256,
        "artifact_bytes": query_router.classifier.artifact_path.stat().st_size,
        "zero_external_transmission": True,
        "zero_heavy_neural_loads": True,
    }
