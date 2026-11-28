"""Dependency injection providers reading services from FastAPI app.state."""

from __future__ import annotations

from fastapi import Request

from backend.app.services.content_service import ContentService
from backend.app.services.ingestion_service import IngestionService
from backend.app.services.job_service import JobService
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.source_service import SourceService
from backend.app.services.system_service import SystemService


def get_system_service(request: Request) -> SystemService:
    return request.app.state.container.system_service


def get_knowledge_service(request: Request) -> KnowledgeService:
    return request.app.state.container.knowledge_service


def get_source_service(request: Request) -> SourceService:
    return request.app.state.container.source_service


def get_job_service(request: Request) -> JobService:
    return request.app.state.container.job_service


def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.container.ingestion_service


def get_content_service(request: Request) -> ContentService:
    return request.app.state.container.content_service
