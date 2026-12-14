"""Centralized exception hierarchy for NEXUS."""

from __future__ import annotations

from typing import Any


class NexusError(Exception):
    """Base application exception supporting structured API error responses."""

    error_code: str = "NEXUS_ERROR"
    http_status: int = 500
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        http_status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if http_status is not None:
            self.http_status = http_status
        self.details = details or {}

    def to_dict(self, correlation_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }
        if correlation_id is not None:
            payload["correlation_id"] = correlation_id
        return payload


class ConfigurationError(NexusError):
    error_code = "CONFIGURATION_ERROR"
    http_status = 500


class ResourceLimitError(NexusError):
    error_code = "RESOURCE_LIMIT_EXCEEDED"
    http_status = 503


class ConcurrencyLimitError(ResourceLimitError):
    error_code = "CONCURRENCY_LIMIT_EXCEEDED"
    http_status = 429


class StorageQuotaError(ResourceLimitError):
    error_code = "STORAGE_QUOTA_EXCEEDED"
    http_status = 507


class UnsafeStoragePathError(NexusError):
    error_code = "UNSAFE_STORAGE_PATH"
    http_status = 400


class WorkerExecutionError(NexusError):
    error_code = "WORKER_EXECUTION_ERROR"
    http_status = 500


class JobCancellationError(NexusError):
    error_code = "JOB_CANCELLED"
    http_status = 409


class JobTimeoutError(NexusError):
    error_code = "JOB_TIMEOUT"
    http_status = 504


class DatabaseError(NexusError):
    error_code = "DATABASE_ERROR"
    http_status = 500


class EntityNotFoundError(NexusError):
    error_code = "ENTITY_NOT_FOUND"
    http_status = 404


class ValidationError(NexusError):
    error_code = "VALIDATION_ERROR"
    http_status = 422


class ServiceConflictError(NexusError):
    error_code = "SERVICE_CONFLICT"
    http_status = 409


class UnsupportedDocumentTypeError(NexusError):
    error_code = "UNSUPPORTED_DOCUMENT_TYPE"
    http_status = 415


class InvalidDocumentFormatError(NexusError):
    error_code = "INVALID_DOCUMENT_FORMAT"
    http_status = 400


class DocumentTooLargeError(NexusError):
    error_code = "DOCUMENT_TOO_LARGE"
    http_status = 413


class DocumentPageLimitExceededError(NexusError):
    error_code = "DOCUMENT_PAGE_LIMIT_EXCEEDED"
    http_status = 422


class EmptyDocumentError(NexusError):
    error_code = "EMPTY_DOCUMENT"
    http_status = 400


class UnsupportedEncodingError(NexusError):
    error_code = "UNSUPPORTED_ENCODING"
    http_status = 400


class EncryptedDocumentError(NexusError):
    error_code = "ENCRYPTED_DOCUMENT"
    http_status = 400


class UnsafeDocumentArchiveError(NexusError):
    error_code = "UNSAFE_DOCUMENT_ARCHIVE"
    http_status = 400


class DuplicateDocumentError(NexusError):
    error_code = "DUPLICATE_DOCUMENT"
    http_status = 409


class ExtractionLimitExceededError(NexusError):
    error_code = "EXTRACTION_LIMIT_EXCEEDED"
    http_status = 422


class DocumentProcessingError(NexusError):
    error_code = "DOCUMENT_PROCESSING_ERROR"
    http_status = 422

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.retryable = retryable


class SourceFileMissingError(NexusError):
    error_code = "SOURCE_FILE_MISSING"
    http_status = 404


class SourceIntegrityError(NexusError):
    error_code = "SOURCE_INTEGRITY_ERROR"
    http_status = 409


class TokenizerUnavailableError(NexusError):
    error_code = "TOKENIZER_UNAVAILABLE"
    http_status = 503


class ActiveIngestionConflictError(NexusError):
    error_code = "ACTIVE_INGESTION_CONFLICT"
    http_status = 409


class EmbeddingModelUnavailableError(NexusError):
    error_code = "EMBEDDING_MODEL_UNAVAILABLE"
    http_status = 503


class EmbeddingGenerationError(NexusError):
    error_code = "EMBEDDING_GENERATION_ERROR"
    http_status = 422

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.retryable = retryable


class VectorStoreError(NexusError):
    error_code = "VECTOR_STORE_ERROR"
    http_status = 503


class VectorConsistencyError(NexusError):
    error_code = "VECTOR_CONSISTENCY_ERROR"
    http_status = 409


class TokenLimitExceededError(NexusError):
    error_code = "TOKEN_LIMIT_EXCEEDED"
    http_status = 422


class RetrievalScopeError(NexusError):
    error_code = "RETRIEVAL_SCOPE_ERROR"
    http_status = 422


class InvalidChatRequestError(NexusError):
    error_code = "INVALID_CHAT_REQUEST"
    http_status = 400


class ConversationNotFoundError(NexusError):
    error_code = "CONVERSATION_NOT_FOUND"
    http_status = 404


class ConversationScopeMismatchError(NexusError):
    error_code = "CONVERSATION_SCOPE_MISMATCH"
    http_status = 409


class EvidenceUnavailableError(NexusError):
    error_code = "EVIDENCE_UNAVAILABLE"
    http_status = 404


class InvalidEvidenceReferenceError(NexusError):
    error_code = "INVALID_EVIDENCE_REFERENCE"
    http_status = 422


class CitationUnavailableError(NexusError):
    error_code = "CITATION_UNAVAILABLE"
    http_status = 404


class CitationValidationError(NexusError):
    error_code = "CITATION_VALIDATION_ERROR"
    http_status = 422


class ContextBudgetExceededError(NexusError):
    error_code = "CONTEXT_BUDGET_EXCEEDED"
    http_status = 422


class GenerationProviderUnavailableError(NexusError):
    error_code = "GENERATION_PROVIDER_UNAVAILABLE"
    http_status = 503


class ExternalGenerationNotAuthorizedError(NexusError):
    error_code = "EXTERNAL_GENERATION_NOT_AUTHORIZED"
    http_status = 403


class GenerationAuthenticationError(NexusError):
    error_code = "GENERATION_AUTHENTICATION_ERROR"
    http_status = 401


class GenerationRateLimitExceededError(NexusError):
    error_code = "GENERATION_RATE_LIMIT_EXCEEDED"
    http_status = 429


class GenerationTimeoutError(NexusError):
    error_code = "GENERATION_TIMEOUT"
    http_status = 504


class GenerationCancelledError(NexusError):
    error_code = "GENERATION_CANCELLED"
    http_status = 409


class InvalidProviderResponseError(NexusError):
    error_code = "INVALID_PROVIDER_RESPONSE"
    http_status = 502


class GenerationBudgetExceededError(NexusError):
    error_code = "GENERATION_BUDGET_EXCEEDED"
    http_status = 429


class GenerationConflictError(NexusError):
    error_code = "GENERATION_CONFLICT"
    http_status = 409


class VisualModelUnavailableError(NexusError):
    error_code = "VISUAL_MODEL_UNAVAILABLE"
    http_status = 503


class OcrUnavailableError(NexusError):
    error_code = "OCR_UNAVAILABLE"
    http_status = 503


class OcrProcessingError(NexusError):
    error_code = "OCR_PROCESSING_ERROR"
    http_status = 422


class ImageValidationError(NexusError):
    error_code = "IMAGE_VALIDATION_ERROR"
    http_status = 400


class VisualAssetNotFoundError(NexusError):
    error_code = "VISUAL_ASSET_NOT_FOUND"
    http_status = 404


class ExternalVisualNotAuthorizedError(NexusError):
    error_code = "EXTERNAL_VISUAL_NOT_AUTHORIZED"
    http_status = 403


class StructuredDataError(NexusError):
    error_code = "STRUCTURED_DATA_ERROR"
    http_status = 400


class StructuredTableNotFoundError(NexusError):
    error_code = "STRUCTURED_TABLE_NOT_FOUND"
    http_status = 404


class AnalyticalQueryValidationError(NexusError):
    error_code = "ANALYTICAL_QUERY_VALIDATION_ERROR"
    http_status = 422


class ExternalStructuredNotAuthorizedError(NexusError):
    error_code = "EXTERNAL_STRUCTURED_NOT_AUTHORIZED"
    http_status = 403


class AnalyticalQueryTimeoutError(NexusError):
    error_code = "ANALYTICAL_QUERY_TIMEOUT"
    http_status = 504
    retryable = True


class AnalyticalQueryCancelledError(NexusError):
    error_code = "ANALYTICAL_QUERY_CANCELLED"
    http_status = 409


class AudioModelUnavailableError(NexusError):
    error_code = "AUDIO_MODEL_UNAVAILABLE"
    http_status = 503


class AudioValidationError(NexusError):
    error_code = "AUDIO_VALIDATION_ERROR"
    http_status = 400


class AudioDecodingError(NexusError):
    error_code = "AUDIO_DECODING_ERROR"
    http_status = 422


class AudioAssetNotFoundError(NexusError):
    error_code = "AUDIO_ASSET_NOT_FOUND"
    http_status = 404


class ExternalAudioNotAuthorizedError(NexusError):
    error_code = "EXTERNAL_AUDIO_NOT_AUTHORIZED"
    http_status = 403


class VideoProcessingDisabledError(NexusError):
    error_code = "VIDEO_PROCESSING_DISABLED"
    http_status = 503


class VideoValidationError(NexusError):
    error_code = "VIDEO_VALIDATION_ERROR"
    http_status = 400


class VideoDecodingError(NexusError):
    error_code = "VIDEO_DECODING_ERROR"
    http_status = 422


class VideoAssetNotFoundError(NexusError):
    error_code = "VIDEO_ASSET_NOT_FOUND"
    http_status = 404


class ExternalVideoNotAuthorizedError(NexusError):
    error_code = "EXTERNAL_VIDEO_NOT_AUTHORIZED"
    http_status = 403


class AuthenticationError(NexusError):
    error_code = "AUTHENTICATION_FAILED"
    http_status = 401


class AuthorizationScopeError(NexusError):
    error_code = "INSUFFICIENT_SCOPE"
    http_status = 403


class ApiRateLimitExceededError(NexusError):
    error_code = "API_RATE_LIMIT_EXCEEDED"
    http_status = 429
    retryable = True
