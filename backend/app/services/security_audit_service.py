"""Service for recording and reporting privacy-safe NEXUS security telemetry."""

from __future__ import annotations

import threading
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.privacy import sanitize_secret_text
from backend.app.database.repositories.security_audit_repository import SecurityAuditRepository
from backend.app.database.session import DatabaseManager


class SecurityAuditService:
    """Persists and summarizes security-relevant events without exposing secrets."""

    def __init__(self, db: DatabaseManager, repo: SecurityAuditRepository | None = None) -> None:
        self._db = db
        self._repo = repo or SecurityAuditRepository()
        self._lock = threading.Lock()

    def record(
        self,
        *,
        event_type: str,
        severity: str = "WARNING",
        actor_role: str | None = None,
        actor_key_fingerprint: str | None = None,
        http_method: str | None = None,
        endpoint_path: str | None = None,
        client_ip: str | None = None,
        status_code: int | None = None,
        detail_summary: str = "",
        correlation_id: str | None = None,
    ) -> None:
        """Persist a sanitized security audit row (best-effort, never raises on missing table)."""
        safe_summary = sanitize_secret_text(detail_summary)
        safe_path = (endpoint_path or "").split("?", 1)[0][:256] or None
        try:
            with self._lock, self._db.session_scope() as session:
                self._repo.create_event(
                    session,
                    event_type=event_type,
                    severity=severity,
                    actor_role=actor_role,
                    actor_key_fingerprint=actor_key_fingerprint,
                    http_method=http_method,
                    endpoint_path=safe_path,
                    client_ip=client_ip,
                    status_code=status_code,
                    detail_summary=safe_summary,
                    correlation_id=correlation_id,
                )
        except Exception:
            # Never fail application flow if audit table hasn't been migrated in an isolated probe
            return

    def get_security_status(self, settings: Settings, *, key_count: int) -> dict[str, Any]:
        """Return non-sensitive security posture telemetry and 24h audit event counts."""
        counts_24h: dict[str, int] = {}
        recent_items: list[dict[str, Any]] = []
        try:
            with self._db.session_scope() as session:
                counts_24h = self._repo.count_by_type_since(session, hours=24)
                recent = self._repo.list_recent(session, limit=15)
                recent_items = [
                    {
                        "id": row.id,
                        "event_type": row.event_type,
                        "severity": row.severity,
                        "actor_role": row.actor_role,
                        "actor_key_fingerprint": row.actor_key_fingerprint,
                        "http_method": row.http_method,
                        "endpoint_path": row.endpoint_path,
                        "status_code": row.status_code,
                        "detail_summary": row.detail_summary,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                    }
                    for row in recent
                ]
        except Exception:
            pass

        return {
            "auth_enabled": settings.auth_enabled,
            "configured_key_count": key_count,
            "rate_limit_enabled": settings.rate_limit_enabled,
            "rate_limit_read_per_minute": settings.rate_limit_read_per_minute,
            "rate_limit_heavy_per_minute": settings.rate_limit_heavy_per_minute,
            "rate_limit_window_seconds": settings.rate_limit_window_seconds,
            "security_headers_enabled": settings.security_headers_enabled,
            "allow_external_generation_default": settings.allow_external_generation,
            "allow_local_frontend_dev_origins": settings.allow_local_frontend_dev_origins,
            "cors_origins_count": len(settings.resolved_cors_origins),
            "event_counts_24h": counts_24h,
            "recent_events": recent_items,
        }
