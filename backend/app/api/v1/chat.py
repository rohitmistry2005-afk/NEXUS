"""Grounded RAG chat, SSE streaming, and cancellation endpoints."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from backend.app.api.dependencies import get_generation_manager
from backend.app.core.logging import get_correlation_id
from backend.app.reasoning.streaming import stream_rag_events
from backend.app.schemas.rag import ChatCancelRequest, ChatRequest, ChatResponse
from backend.app.services.generation_manager import GenerationManager

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
def chat_turn(
    payload: ChatRequest,
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> ChatResponse:
    res = generation_manager.execute_chat(
        knowledge_base_id=str(payload.knowledge_base_id),
        question=payload.question,
        conversation_id=str(payload.conversation_id) if payload.conversation_id else None,
        request_id=payload.request_id,
        source_ids=[str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        provider=payload.provider,
        allow_external_generation=payload.allow_external_generation,
        include_visual_evidence=payload.include_visual_evidence,
        allow_external_visual_generation=payload.allow_external_visual_generation,
        include_structured_evidence=payload.include_structured_evidence,
        allow_external_structured_generation=payload.allow_external_structured_generation,
        include_audio_evidence=payload.include_audio_evidence,
        allow_external_audio_transcript_generation=(
            payload.allow_external_audio_transcript_generation
        ),
        include_video_evidence=payload.include_video_evidence,
        allow_external_video_generation=payload.allow_external_video_generation,
        include_graph_evidence=payload.include_graph_evidence,
        enable_multimodal_reasoning=payload.enable_multimodal_reasoning,
        retrieval_mode=payload.retrieval_mode,
        top_k=payload.top_k,
        correlation_id=get_correlation_id(),
    )
    return ChatResponse.model_validate(res)


@router.post("/stream")
async def stream_chat_turn(
    payload: ChatRequest,
    request: Request,
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> StreamingResponse:
    req_id = (payload.request_id or str(uuid.uuid4())).strip()
    chat_kwargs: dict[str, Any] = {
        "knowledge_base_id": str(payload.knowledge_base_id),
        "question": payload.question,
        "conversation_id": str(payload.conversation_id) if payload.conversation_id else None,
        "request_id": req_id,
        "source_ids": [str(sid) for sid in payload.source_ids] if payload.source_ids else None,
        "provider": payload.provider,
        "allow_external_generation": payload.allow_external_generation,
        "include_visual_evidence": payload.include_visual_evidence,
        "allow_external_visual_generation": payload.allow_external_visual_generation,
        "include_structured_evidence": payload.include_structured_evidence,
        "allow_external_structured_generation": payload.allow_external_structured_generation,
        "include_audio_evidence": payload.include_audio_evidence,
        "allow_external_audio_transcript_generation": (
            payload.allow_external_audio_transcript_generation
        ),
        "include_video_evidence": payload.include_video_evidence,
        "allow_external_video_generation": payload.allow_external_video_generation,
        "include_graph_evidence": payload.include_graph_evidence,
        "enable_multimodal_reasoning": payload.enable_multimodal_reasoning,
        "retrieval_mode": payload.retrieval_mode,
        "top_k": payload.top_k,
        "correlation_id": get_correlation_id(),
    }
    return StreamingResponse(
        stream_rag_events(
            request=request,
            generation_manager=generation_manager,
            chat_kwargs=chat_kwargs,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/cancel")
def cancel_chat_generation(
    payload: ChatCancelRequest,
    generation_manager: GenerationManager = Depends(get_generation_manager),
) -> dict[str, Any]:
    return generation_manager.cancel_generation(
        request_id=payload.request_id,
        conversation_id=str(payload.conversation_id) if payload.conversation_id else None,
    )
