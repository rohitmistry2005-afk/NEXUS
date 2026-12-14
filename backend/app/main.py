"""NEXUS FastAPI application factory, lifespan wiring, and centralized error handling."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api.router import api_v1_router
from backend.app.core.auth import (
    ApiKeyVerifier,
    determine_required_scope,
    extract_bearer_or_api_key,
    is_scope_sufficient,
)
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import (
    DocumentTooLargeError,
    ExternalAudioNotAuthorizedError,
    ExternalGenerationNotAuthorizedError,
    ExternalStructuredNotAuthorizedError,
    ExternalVideoNotAuthorizedError,
    ExternalVisualNotAuthorizedError,
    InvalidDocumentFormatError,
    NexusError,
    UnsafeDocumentArchiveError,
    UnsafeStoragePathError,
    UnsupportedDocumentTypeError,
)
from backend.app.core.logging import (
    configure_logging,
    get_correlation_id,
    get_logger,
    reset_correlation_id,
    set_correlation_id,
    shutdown_logging,
)
from backend.app.core.model_manager import ModelManager
from backend.app.core.rate_limiter import SlidingWindowRateLimiter
from backend.app.core.resource_guard import ResourceGuard, ResourceProbe
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerManager
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.upload_manager import UploadManager
from backend.app.jobs.dispatcher import JobDispatcher, JobHandlerRegistry, create_default_registry
from backend.app.jobs.queue import PersistentJobQueue
from backend.app.jobs.recovery import recover_interrupted_jobs
from backend.app.ml.model_registry import register_default_models
from backend.app.ml.text_encoder import TextEncoder
from backend.app.providers.registry import GenerationProviderRegistry
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.table_search import TableSearchService
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.schemas.common import ErrorResponse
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
from backend.app.services.security_audit_service import SecurityAuditService
from backend.app.services.source_service import SourceService
from backend.app.services.structured_service import StructuredService
from backend.app.services.system_service import SystemService
from backend.app.services.video_service import VideoService
from backend.app.services.visual_service import VisualService
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.clip_encoder import ClipEncoder

logger = get_logger("main")


@dataclass
class AppContainer:
    """Explicit service container attached to app.state."""

    settings: Settings
    storage_manager: StorageManager
    resource_guard: ResourceGuard
    model_manager: ModelManager
    worker_manager: WorkerManager
    db: DatabaseManager
    text_encoder: TextEncoder
    clip_encoder: ClipEncoder
    vector_store: QdrantLocalVectorStore
    job_queue: PersistentJobQueue
    job_registry: JobHandlerRegistry
    job_dispatcher: JobDispatcher
    upload_manager: UploadManager
    knowledge_service: KnowledgeService
    source_service: SourceService
    ingestion_service: IngestionService
    content_service: ContentService
    index_service: IndexService
    search_service: SearchService
    query_router: IntelligentQueryRouter
    graph_service: GraphService
    reasoning_service: ReasoningService
    evaluation_service: EvaluationService
    job_service: JobService
    system_service: SystemService
    ocr_service: OcrService
    visual_service: VisualService
    structured_service: StructuredService
    table_search_service: TableSearchService
    audio_service: AudioService
    audio_search_service: AudioSearchService
    video_service: VideoService
    video_search_service: VideoSearchService
    provider_registry: GenerationProviderRegistry
    conversation_service: ConversationService
    generation_manager: GenerationManager
    security_audit_service: SecurityAuditService
    api_key_verifier: ApiKeyVerifier
    rate_limiter: SlidingWindowRateLimiter


def build_container(
    settings: Settings,
    *,
    probe: ResourceProbe | None = None,
    database_url: str | None = None,
) -> AppContainer:
    storage_manager = StorageManager(settings)
    resource_guard = ResourceGuard(settings, storage_manager, probe=probe)
    model_manager = ModelManager(settings, resource_guard, storage_manager)
    register_default_models(model_manager, settings)
    worker_manager = WorkerManager(settings, resource_guard)
    db = DatabaseManager(settings, database_url=database_url)
    text_encoder = TextEncoder(settings, model_manager)
    clip_encoder = ClipEncoder(settings, model_manager)
    vector_store = QdrantLocalVectorStore(settings)
    job_queue = PersistentJobQueue(db)
    job_registry = create_default_registry(
        db=db,
        settings=settings,
        worker_manager=worker_manager,
        text_encoder=text_encoder,
        clip_encoder=clip_encoder,
        vector_store=vector_store,
        model_manager=model_manager,
    )
    job_dispatcher = JobDispatcher(
        queue=job_queue,
        registry=job_registry,
        resource_guard=resource_guard,
        storage_manager=storage_manager,
        worker_manager=worker_manager,
    )
    upload_manager = UploadManager(
        settings=settings,
        db=db,
        storage_manager=storage_manager,
        resource_guard=resource_guard,
    )
    knowledge_service = KnowledgeService(
        db, storage_manager=storage_manager, vector_store=vector_store
    )
    source_service = SourceService(db, storage_manager, vector_store=vector_store)
    ingestion_service = IngestionService(
        settings=settings,
        db=db,
        upload_manager=upload_manager,
        queue=job_queue,
        dispatcher=job_dispatcher,
        resource_guard=resource_guard,
    )
    content_service = ContentService(db=db)
    index_service = IndexService(
        settings=settings,
        db=db,
        queue=job_queue,
        dispatcher=job_dispatcher,
        resource_guard=resource_guard,
        model_manager=model_manager,
        vector_store=vector_store,
    )
    table_search_service = TableSearchService(
        settings=settings,
        db=db,
        text_encoder=text_encoder,
        vector_store=vector_store,
    )
    query_router = IntelligentQueryRouter(
        settings=settings,
        db=db,
        resource_guard=resource_guard,
    )
    query_router.warmup()
    graph_service = GraphService(settings=settings, db=db)
    search_service = SearchService(
        settings=settings,
        db=db,
        text_encoder=text_encoder,
        vector_store=vector_store,
        clip_encoder=clip_encoder,
        resource_guard=resource_guard,
        table_search_service=table_search_service,
        query_router=query_router,
    )
    ocr_service = OcrService(
        settings=settings,
        db=db,
        queue=job_queue,
        dispatcher=job_dispatcher,
        resource_guard=resource_guard,
    )
    visual_service = VisualService(settings=settings, db=db)
    structured_service = StructuredService(
        settings=settings, db=db, resource_guard=resource_guard
    )
    audio_service = AudioService(
        settings=settings,
        db=db,
        queue=job_queue,
        dispatcher=job_dispatcher,
        resource_guard=resource_guard,
    )
    audio_search_service = AudioSearchService(
        settings=settings,
        db=db,
        text_encoder=text_encoder,
        vector_store=vector_store,
    )
    video_service = VideoService(settings=settings, db=db)
    video_search_service = VideoSearchService(
        settings=settings,
        db=db,
        text_encoder=text_encoder,
        vector_store=vector_store,
        clip_encoder=clip_encoder,
    )
    reasoning_service = ReasoningService(
        settings=settings,
        db=db,
        search_service=search_service,
        query_router=query_router,
        audio_search_service=audio_search_service,
        video_search_service=video_search_service,
        graph_search_service=graph_service.search_service,
    )
    job_service = JobService(
        db=db,
        queue=job_queue,
        registry=job_registry,
        dispatcher=job_dispatcher,
        resource_guard=resource_guard,
        worker_manager=worker_manager,
    )
    system_service = SystemService(
        settings=settings,
        db=db,
        resource_guard=resource_guard,
        storage_manager=storage_manager,
        model_manager=model_manager,
        worker_manager=worker_manager,
        job_registry=job_registry,
    )
    provider_registry = GenerationProviderRegistry(settings)
    conversation_service = ConversationService(db)
    evaluation_service = EvaluationService(settings=settings, db=db)
    security_audit_service = SecurityAuditService(db)
    api_key_verifier = ApiKeyVerifier(settings.auth_api_keys)
    rate_limiter = SlidingWindowRateLimiter(
        read_limit=settings.rate_limit_read_per_minute,
        heavy_limit=settings.rate_limit_heavy_per_minute,
        window_seconds=settings.rate_limit_window_seconds,
    )
    generation_manager = GenerationManager(
        settings=settings,
        db=db,
        search_service=search_service,
        text_encoder=text_encoder,
        provider_registry=provider_registry,
        audio_search_service=audio_search_service,
        video_search_service=video_search_service,
        query_router=query_router,
        graph_search_service=graph_service.search_service,
    )
    return AppContainer(
        settings=settings,
        storage_manager=storage_manager,
        resource_guard=resource_guard,
        model_manager=model_manager,
        worker_manager=worker_manager,
        db=db,
        text_encoder=text_encoder,
        clip_encoder=clip_encoder,
        vector_store=vector_store,
        job_queue=job_queue,
        job_registry=job_registry,
        job_dispatcher=job_dispatcher,
        upload_manager=upload_manager,
        knowledge_service=knowledge_service,
        source_service=source_service,
        ingestion_service=ingestion_service,
        content_service=content_service,
        index_service=index_service,
        search_service=search_service,
        query_router=query_router,
        graph_service=graph_service,
        reasoning_service=reasoning_service,
        evaluation_service=evaluation_service,
        job_service=job_service,
        system_service=system_service,
        ocr_service=ocr_service,
        visual_service=visual_service,
        structured_service=structured_service,
        table_search_service=table_search_service,
        audio_service=audio_service,
        audio_search_service=audio_search_service,
        video_service=video_service,
        video_search_service=video_search_service,
        provider_registry=provider_registry,
        conversation_service=conversation_service,
        generation_manager=generation_manager,
        security_audit_service=security_audit_service,
        api_key_verifier=api_key_verifier,
        rate_limiter=rate_limiter,
    )


class BoundedUploadMiddleware:
    """ASGI middleware enforcing hard upload body size limits before Starlette spools forms."""

    def __init__(self, app, *, upload_path: str, max_request_bytes: int) -> None:
        self.app = app
        self.upload_path = upload_path
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope["type"] == "http"
            and scope.get("method") == "POST"
            and scope.get("path") == self.upload_path
        ):
            headers = {k.lower(): v for k, v in scope.get("headers", [])}
            raw_cl = headers.get(b"content-length")
            if raw_cl is not None:
                try:
                    if int(raw_cl) > self.max_request_bytes:
                        await self._send_413(send)
                        return
                except ValueError:
                    pass

            seen_bytes = 0

            async def _bounded_receive():
                nonlocal seen_bytes
                message = await receive()
                if message["type"] == "http.request":
                    seen_bytes += len(message.get("body", b""))
                    if seen_bytes > self.max_request_bytes:
                        raise DocumentTooLargeError(
                            "Multipart request body exceeds maximum upload limit.",
                            details={"max_request_bytes": self.max_request_bytes},
                        )
                return message

            try:
                await self.app(scope, _bounded_receive, send)
            except DocumentTooLargeError:
                await self._send_413(send)
            return

        await self.app(scope, receive, send)

    async def _send_413(self, send) -> None:
        payload = ErrorResponse(
            error_code="DOCUMENT_TOO_LARGE",
            message="Multipart upload request exceeds maximum permitted size.",
            details={"max_request_bytes": self.max_request_bytes},
            correlation_id=get_correlation_id(),
        ).model_dump_json()
        body = payload.encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def create_app(
    settings: Settings | None = None,
    *,
    probe: ResourceProbe | None = None,
    database_url: str | None = None,
    start_dispatcher: bool = True,
) -> FastAPI:
    """Create and configure the NEXUS FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_storage_directories()
        cfg.configure_process_ml_caches()
        configure_logging(
            log_dir=cfg.resolved_log_dir,
            log_level=cfg.log_level,
            max_log_storage_mb=cfg.max_log_storage_mb,
        )
        container = build_container(cfg, probe=probe, database_url=database_url)
        app.state.container = container

        db_health = container.db.check_health()
        if db_health.get("schema_ready"):
            recover_interrupted_jobs(
                container.job_queue,
                db=container.db,
                storage_manager=container.storage_manager,
                settings=cfg,
                vector_store=container.vector_store,
                generation_manager=container.generation_manager,
            )
        else:
            logger.warning(
                "Database schema not yet migrated; run alembic upgrade head.",
                extra={"extra_fields": {"missing_tables": db_health.get("missing_tables", [])}},
            )

        if start_dispatcher and db_health.get("schema_ready"):
            container.job_dispatcher.start()

        logger.info(
            "NEXUS backend started",
            extra={
                "extra_fields": {
                    "host": cfg.host,
                    "port": cfg.port,
                    "env": cfg.env,
                    "schema_ready": db_health.get("schema_ready"),
                }
            },
        )
        try:
            yield
        finally:
            logger.info("NEXUS backend shutting down")
            container.generation_manager.shutdown()
            container.job_dispatcher.stop(timeout_seconds=5.0)
            container.model_manager.shutdown()
            container.vector_store.close()
            container.db.dispose()
            shutdown_logging()
            logging.shutdown()

    app = FastAPI(
        title=f"{cfg.app_name} — Multimodal RAG Knowledge Intelligence Engine",
        version=cfg.app_version,
        description="Foundational backend, resource protection, job queue, and ingestion API.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    max_upload_mb = max(cfg.max_pdf_size_mb, cfg.max_video_upload_mb)
    max_upload_request_bytes = (max_upload_mb + 2) * 1024 * 1024
    app.add_middleware(
        BoundedUploadMiddleware,
        upload_path=f"{cfg.api_v1_prefix}/sources/upload",
        max_request_bytes=max_upload_request_bytes,
    )

    def _apply_security_headers(response, *, is_api_path: bool) -> None:
        if not cfg.security_headers_enabled:
            return
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if is_api_path and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"

    @app.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next):
        path = request.url.path
        is_api = path.startswith("/api/")
        container = getattr(request.app.state, "container", None)

        if request.method == "OPTIONS" or not path.startswith(cfg.api_v1_prefix):
            response = await call_next(request)
            _apply_security_headers(response, is_api_path=is_api)
            return response

        is_health_endpoint = path.rstrip("/") == f"{cfg.api_v1_prefix}/health"
        principal = None
        req_scope = determine_required_scope(request.method, path)

        if cfg.auth_enabled and container is not None and not is_health_endpoint:
            raw_token = extract_bearer_or_api_key(
                authorization_header=request.headers.get("Authorization"),
                x_api_key_header=request.headers.get("X-API-Key"),
            )
            principal = container.api_key_verifier.verify_token(raw_token)
            if principal is None:
                container.security_audit_service.record(
                    event_type="AUTH_FAILED",
                    severity="WARNING",
                    http_method=request.method,
                    endpoint_path=path,
                    client_ip=request.client.host if request.client else None,
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail_summary="Missing or invalid API credentials.",
                    correlation_id=get_correlation_id(),
                )
                err_payload = ErrorResponse(
                    error_code="AUTHENTICATION_FAILED",
                    message="Valid authentication credentials are required.",
                    details={},
                    correlation_id=get_correlation_id(),
                )
                resp = JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content=err_payload.model_dump(),
                    headers={"WWW-Authenticate": "Bearer"},
                )
                _apply_security_headers(resp, is_api_path=True)
                return resp

            if not is_scope_sufficient(actor_role=principal.role, required_scope=req_scope):
                container.security_audit_service.record(
                    event_type="AUTH_FORBIDDEN",
                    severity="HIGH",
                    actor_role=principal.role,
                    actor_key_fingerprint=principal.key_fingerprint,
                    http_method=request.method,
                    endpoint_path=path,
                    client_ip=request.client.host if request.client else None,
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail_summary=f"Role '{principal.role}' lacks '{req_scope}' scope.",
                    correlation_id=get_correlation_id(),
                )
                err_payload = ErrorResponse(
                    error_code="INSUFFICIENT_SCOPE",
                    message=f"Credentials do not satisfy required '{req_scope}' permission.",
                    details={"required_scope": req_scope, "actor_role": principal.role},
                    correlation_id=get_correlation_id(),
                )
                resp = JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content=err_payload.model_dump(),
                )
                _apply_security_headers(resp, is_api_path=True)
                return resp

            request.state.auth_principal = principal

        rl_decision = None
        if cfg.rate_limit_enabled and container is not None and not is_health_endpoint:
            client_key = (
                f"key:{principal.key_fingerprint}"
                if principal is not None
                else f"ip:{request.client.host if request.client else 'unknown'}"
            )
            rl_decision = container.rate_limiter.check(
                client_key, method=request.method, path=path
            )
            if not rl_decision.allowed:
                container.security_audit_service.record(
                    event_type="RATE_LIMIT_EXCEEDED",
                    severity="WARNING",
                    actor_role=principal.role if principal else None,
                    actor_key_fingerprint=principal.key_fingerprint if principal else None,
                    http_method=request.method,
                    endpoint_path=path,
                    client_ip=request.client.host if request.client else None,
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail_summary=f"Sliding-window {rl_decision.tier} rate limit exceeded.",
                    correlation_id=get_correlation_id(),
                )
                err_payload = ErrorResponse(
                    error_code="API_RATE_LIMIT_EXCEEDED",
                    message="Rate limit exceeded. Retry after cooldown.",
                    details={
                        "tier": rl_decision.tier,
                        "limit": rl_decision.limit,
                        "retry_after_seconds": rl_decision.retry_after_seconds,
                    },
                    correlation_id=get_correlation_id(),
                )
                resp = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content=err_payload.model_dump(),
                    headers={
                        "Retry-After": str(rl_decision.retry_after_seconds),
                        "X-RateLimit-Limit": str(rl_decision.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )
                _apply_security_headers(resp, is_api_path=True)
                return resp

        response = await call_next(request)
        if rl_decision is not None:
            response.headers["X-RateLimit-Limit"] = str(rl_decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(rl_decision.remaining)
        if (
            principal is not None
            and req_scope == "admin"
            and container is not None
            and response.status_code < 400
        ):
            container.security_audit_service.record(
                event_type="ADMIN_MUTATION",
                severity="INFO",
                actor_role=principal.role,
                actor_key_fingerprint=principal.key_fingerprint,
                http_method=request.method,
                endpoint_path=path,
                client_ip=request.client.host if request.client else None,
                status_code=response.status_code,
                detail_summary=f"Authorized admin action {request.method} {path}",
                correlation_id=get_correlation_id(),
            )
        _apply_security_headers(response, is_api_path=is_api)
        return response

    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next):
        corr_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
        token = set_correlation_id(corr_id)
        try:
            response = await call_next(request)
            response.headers["X-Correlation-ID"] = corr_id
            return response
        finally:
            reset_correlation_id(token)

    # Conservative localhost-only CORS policy (outermost so preflight & errors carry CORS headers)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.resolved_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-Correlation-ID",
            "Accept",
            "Cache-Control",
            "Authorization",
            "X-API-Key",
        ],
    )

    @app.exception_handler(NexusError)
    async def nexus_error_handler(request: Request, exc: NexusError) -> JSONResponse:
        corr_id = get_correlation_id()
        container = getattr(request.app.state, "container", None)
        if container is not None:
            principal = getattr(request.state, "auth_principal", None)
            if isinstance(
                exc,
                (
                    ExternalGenerationNotAuthorizedError,
                    ExternalVisualNotAuthorizedError,
                    ExternalStructuredNotAuthorizedError,
                    ExternalAudioNotAuthorizedError,
                    ExternalVideoNotAuthorizedError,
                ),
            ):
                container.security_audit_service.record(
                    event_type="EXTERNAL_GENERATION_DENIED",
                    severity="HIGH",
                    actor_role=principal.role if principal else None,
                    actor_key_fingerprint=principal.key_fingerprint if principal else None,
                    http_method=request.method,
                    endpoint_path=request.url.path,
                    client_ip=request.client.host if request.client else None,
                    status_code=exc.http_status,
                    detail_summary=exc.message,
                    correlation_id=corr_id,
                )
            elif isinstance(
                exc,
                (
                    UnsafeStoragePathError,
                    InvalidDocumentFormatError,
                    UnsupportedDocumentTypeError,
                    DocumentTooLargeError,
                    UnsafeDocumentArchiveError,
                ),
            ):
                container.security_audit_service.record(
                    event_type="UNSAFE_UPLOAD_BLOCKED",
                    severity="WARNING",
                    actor_role=principal.role if principal else None,
                    actor_key_fingerprint=principal.key_fingerprint if principal else None,
                    http_method=request.method,
                    endpoint_path=request.url.path,
                    client_ip=request.client.host if request.client else None,
                    status_code=exc.http_status,
                    detail_summary=f"{exc.error_code}: {exc.message}",
                    correlation_id=corr_id,
                )
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
            correlation_id=corr_id,
        )
        return JSONResponse(status_code=exc.http_status, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        corr_id = get_correlation_id()
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid input"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            details={"errors": safe_errors},
            correlation_id=corr_id,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        corr_id = get_correlation_id()
        payload = ErrorResponse(
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            details={},
            correlation_id=corr_id,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        corr_id = get_correlation_id()
        logger.exception(
            "Unhandled internal server error",
            extra={"extra_fields": {"exception_type": exc.__class__.__name__}},
        )
        payload = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An internal error occurred. Check local logs with correlation_id.",
            details={},
            correlation_id=corr_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(api_v1_router, prefix=cfg.api_v1_prefix)
    return app


app = create_app()
