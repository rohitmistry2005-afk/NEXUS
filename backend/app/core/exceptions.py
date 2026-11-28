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
