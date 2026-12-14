# NEXUS Security Architecture (Phase 16)

## 1. Authentication & Scope Authorization (`backend/app/core/auth.py`)

- **Configurable Enforcement**: `NEXUS_AUTH_ENABLED=false` (default in local development/testing for seamless DX; `true` enforces authentication on all `/api/v1/*` routes except `/api/v1/health`).
- **Hashed Key Storage & Constant-Time Verification**:
  - `parse_configured_api_keys()` accepts `role:sha256:<64-hex>` pre-hashed entries or raw specs (`role:<secret>`), immediately computing lowercase SHA-256 digests and storing only `(role, sha256_digest, fingerprint[:12])` — plaintext keys are never retained in memory, logs, or DB tables.
  - `ApiKeyVerifier.verify_token()` supports `Authorization: Bearer <token>` and `X-API-Key: <token>` headers using `hmac.compare_digest` across all configured digests.
- **Role Hierarchy (`reader` < `writer` < `admin`)**:
  - `admin` (`3`): Destructive `DELETE` routes (`/knowledge-bases/*`, `/sources/*`, `/conversations/*`), `POST /api/v1/vectors/reconcile`, `POST /api/v1/system/models/{id}/warmup`, `POST /api/v1/evaluation/compare`.
  - `writer` (`2`): Uploads, ingestion/OCR/transcription triggers, job actions, chat generation, table queries.
  - `reader` (`1`): Read-only `GET` endpoints and read-only `POST` query endpoints (`/search/*`, `/routing/analyze`, `/graph/query`, `/reasoning/verify`).
  - Missing/invalid credentials return `401 AUTHENTICATION_FAILED`; insufficient role returns `403 INSUFFICIENT_SCOPE`.

## 2. Sliding-Window Rate Limiting & Security Headers (`backend/app/core/rate_limiter.py` & `main.py`)

- **Sliding-Window Rate Limiter (`NEXUS_RATE_LIMIT_ENABLED`)**:
  - Thread-safe per-key/per-IP sliding-window tracker with dual tiers: `read` (`NEXUS_RATE_LIMIT_READ_PER_MINUTE=120`) and `heavy` (`NEXUS_RATE_LIMIT_HEAVY_PER_MINUTE=30` across uploads, chat/stream, search, reasoning verification, graph traversal, and heavy processing triggers) over `NEXUS_RATE_LIMIT_WINDOW_SECONDS=60`.
  - Attaches `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `Retry-After` on `429 API_RATE_LIMIT_EXCEEDED`.
- **Middleware Stack Ordering (CORS Outermost)**:
  - `CORSMiddleware` wraps outermost so `OPTIONS` preflights succeed and error responses (`401`, `403`, `429`, `413`) retain approved CORS headers. Settings reject wildcard `"*"` CORS origins via `ConfigurationError` when `auth_enabled=True`.
  - Security headers (`NEXUS_SECURITY_HEADERS_ENABLED=true`): `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and `Cache-Control: no-store` on API responses.

## 3. Input Hardening, Privacy & Persistent Security Audit (`0019_security_hardening_schema`)

- **Upload & Path Hardening**: Rejects null bytes/control characters (`400`), dangerous executable MIME claims (`application/x-msdownload`, `application/x-dosexec`, `application/javascript`, `text/html`, etc. -> `415`), optional strict traversal/UNC/drive rejection (`NEXUS_STRICT_UPLOAD_FILENAME_VALIDATION`), magic-byte verification, ZIP/XXE bomb limits, and `BoundedUploadMiddleware` (`413`).
- **Audit Persistence (`security_audit_events`)**: Records secret-sanitized `AUTH_FAILED`, `AUTH_FORBIDDEN`, `RATE_LIMIT_EXCEEDED`, `EXTERNAL_GENERATION_DENIED`, `UNSAFE_UPLOAD_BLOCKED`, and `ADMIN_MUTATION` events without raw tokens or payloads, exposed cleanly via `GET /api/v1/system/security-status`.
- **Frontend Integration (`frontend/src/api/client.ts` & `SettingsPage.tsx`)**: Stores optional session tokens exclusively in `sessionStorage`/memory, attaches `Authorization: Bearer ...` only via headers (never URLs), and surfaces actionable `401`/`403`/`429` (`Retry-After`) UI errors.
