"""Versioned API v1 router aggregation."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import (
    chunks,
    content,
    health,
    jobs,
    knowledge,
    search,
    sources,
    system,
    vectors,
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
