"""Dependency injection providers reading services from FastAPI app.state."""

from __future__ import annotations

from fastapi import Request

from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.table_search import TableSearchService
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.services.audio_service import AudioService
from backend.app.services.content_service import ContentService
from backend.app.services.conversation_service import ConversationService
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.generation_manager import GenerationManager
from backend.app.services.graph_service import GraphService
from backend.app.services.index_service import IndexService
from backend.app.services.ingestion_service import IngestionService
from backend.app.services.job_service import JobService
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.ocr_service import OcrService
from backend.app.services.reasoning_service import ReasoningService
from backend.app.services.search_service import SearchService
from backend.app.services.source_service import SourceService
from backend.app.services.structured_service import StructuredService
from backend.app.services.system_service import SystemService
from backend.app.services.video_service import VideoService
from backend.app.services.visual_service import VisualService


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


def get_index_service(request: Request) -> IndexService:
    return request.app.state.container.index_service


def get_search_service(request: Request) -> SearchService:
    return request.app.state.container.search_service


def get_conversation_service(request: Request) -> ConversationService:
    return request.app.state.container.conversation_service


def get_generation_manager(request: Request) -> GenerationManager:
    return request.app.state.container.generation_manager


def get_ocr_service(request: Request) -> OcrService:
    return request.app.state.container.ocr_service


def get_visual_service(request: Request) -> VisualService:
    return request.app.state.container.visual_service


def get_structured_service(request: Request) -> StructuredService:
    return request.app.state.container.structured_service


def get_table_search_service(request: Request) -> TableSearchService:
    return request.app.state.container.table_search_service


def get_audio_service(request: Request) -> AudioService:
    return request.app.state.container.audio_service


def get_audio_search_service(request: Request) -> AudioSearchService:
    return request.app.state.container.audio_search_service


def get_video_service(request: Request) -> VideoService:
    return request.app.state.container.video_service


def get_video_search_service(request: Request) -> VideoSearchService:
    return request.app.state.container.video_search_service


def get_query_router(request: Request) -> IntelligentQueryRouter:
    return request.app.state.container.query_router


def get_graph_service(request: Request) -> GraphService:
    return request.app.state.container.graph_service


def get_reasoning_service(request: Request) -> ReasoningService:
    return request.app.state.container.reasoning_service


def get_evaluation_service(request: Request) -> EvaluationService:
    return request.app.state.container.evaluation_service
