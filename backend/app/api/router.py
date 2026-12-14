"""Versioned API v1 router aggregation."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import (
    audio,
    chat,
    chunks,
    citations,
    content,
    conversations,
    evaluation,
    generation,
    graph,
    health,
    jobs,
    knowledge,
    reasoning,
    routing,
    search,
    sources,
    system,
    tables,
    vectors,
    video,
    visual_assets,
)

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(system.router)
api_v1_router.include_router(knowledge.router)
api_v1_router.include_router(sources.router)
api_v1_router.include_router(content.router)
api_v1_router.include_router(chunks.router)
api_v1_router.include_router(jobs.router)
api_v1_router.include_router(search.router)
api_v1_router.include_router(vectors.router)
api_v1_router.include_router(conversations.router)
api_v1_router.include_router(chat.router)
api_v1_router.include_router(citations.router)
api_v1_router.include_router(generation.router)
api_v1_router.include_router(visual_assets.router)
api_v1_router.include_router(tables.router)
api_v1_router.include_router(tables.analytics_router)
api_v1_router.include_router(audio.router)
api_v1_router.include_router(video.router)
api_v1_router.include_router(routing.router)
api_v1_router.include_router(graph.router)
api_v1_router.include_router(reasoning.router)
api_v1_router.include_router(evaluation.router)
