"""Local-first API key authentication & role-scope authorization for NEXUS."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass

ROLE_ORDER: dict[str, int] = {
    "reader": 1,
    "writer": 2,
    "admin": 3,
}

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class HashedApiKey:
    """In-memory API key record storing only SHA-256 digest and non-sensitive fingerprint."""

    role: str
    sha256_digest: str
    fingerprint: str


@dataclass(frozen=True)
class AuthPrincipal:
    """Verified caller identity attached to request.state."""

    role: str
    key_fingerprint: str


def hash_api_token(raw_token: str) -> str:
    """Compute canonical lowercase SHA-256 hex digest of an API token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest().lower()


def parse_configured_api_keys(raw_specs: list[str]) -> list[HashedApiKey]:
    """Parse API key specs cleanly without retaining plaintext secrets in memory.

    Supported formats per entry:
    - `<role>:sha256:<64-hex-digest>` (recommended pre-hashed spec)
    - `<role>:<plaintext-token>` (immediately SHA-256 hashed on load)
    - `<plaintext-token>` (defaults to `admin` role and immediately SHA-256 hashed)
    """
    parsed: list[HashedApiKey] = []
    for raw in raw_specs:
        entry = (raw or "").strip()
        if not entry:
            continue
        role = "admin"
        digest = ""

        parts = entry.split(":", 2)
        if len(parts) == 3 and parts[1].lower() == "sha256" and _SHA256_HEX_RE.match(parts[2]):
            role_candidate = parts[0].strip().lower()
            role = role_candidate if role_candidate in ROLE_ORDER else "admin"
            digest = parts[2].lower()
        elif ":" in entry:
            role_candidate, secret = entry.split(":", 1)
            role_norm = role_candidate.strip().lower()
            if role_norm in ROLE_ORDER:
                role = role_norm
                digest = hash_api_token(secret)
            else:
                digest = hash_api_token(entry)
        else:
            digest = hash_api_token(entry)

        if digest:
            parsed.append(
                HashedApiKey(
                    role=role,
                    sha256_digest=digest,
                    fingerprint=digest[:12],
                )
            )
    return parsed


class ApiKeyVerifier:
    """Constant-time API key verifier supporting Bearer & X-API-Key headers."""

    def __init__(self, key_specs: list[str]) -> None:
        self._keys = parse_configured_api_keys(key_specs)

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def verify_token(self, raw_token: str | None) -> AuthPrincipal | None:
        token = (raw_token or "").strip()
        if not token or not self._keys:
            return None

        presented_digest = hash_api_token(token)
        matched: AuthPrincipal | None = None
        for entry in self._keys:
            if hmac.compare_digest(presented_digest, entry.sha256_digest):
                matched = AuthPrincipal(
                    role=entry.role,
                    key_fingerprint=entry.fingerprint,
                )
        return matched


def extract_bearer_or_api_key(
    *,
    authorization_header: str | None,
    x_api_key_header: str | None,
) -> str | None:
    """Extract raw token from Authorization Bearer or X-API-Key header."""
    if authorization_header:
        parts = authorization_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if x_api_key_header and x_api_key_header.strip():
        return x_api_key_header.strip()
    return None


def determine_required_scope(method: str, path: str) -> str:
    """Map HTTP method + /api/v1 path to required minimum role (`reader`, `writer`, `admin`)."""
    norm_method = method.upper()
    norm_path = path.rstrip("/") or "/"

    # Destructive deletes and sensitive reconciliation/admin controls require admin scope
    if norm_method == "DELETE":
        return "admin"
    if norm_path.endswith("/vectors/reconcile") and norm_method == "POST":
        return "admin"
    if "/system/models/" in norm_path and norm_path.endswith("/warmup"):
        return "admin"
    if norm_path == "/api/v1/evaluation/compare" and norm_method == "POST":
        return "admin"

    if norm_method in {"GET", "HEAD", "OPTIONS"}:
        return "reader"

    # Read-only POST search, routing analysis, graph query, and cross-modal verification
    read_post_prefixes = (
        "/api/v1/search/",
        "/api/v1/routing/analyze",
        "/api/v1/graph/query",
        "/api/v1/reasoning/verify",
    )
    if any(norm_path.startswith(prefix) for prefix in read_post_prefixes):
        return "reader"

    return "writer"


def is_scope_sufficient(*, actor_role: str, required_scope: str) -> bool:
    """Return True when actor_role meets or exceeds required_scope."""
    return ROLE_ORDER.get(actor_role, 0) >= ROLE_ORDER.get(required_scope, 99)
