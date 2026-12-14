# NEXUS Deployment Guide

## 1. Local Windows Production Execution

Use [scripts/run_prod.ps1](file:///c:/Projects/NEXUS/scripts/run_prod.ps1) to build `frontend/`, verify hardware/storage headroom, apply Alembic migrations, and start the FastAPI server cleanly on `127.0.0.1:8000`:

```powershell
# Standard localhost startup (rebuilds frontend automatically if dist/ is missing)
.\scripts\run_prod.ps1

# Force clean frontend rebuild
.\scripts\run_prod.ps1 -RebuildFrontend
```

For development (separate hot-reloading Vite server at `http://127.0.0.1:5173` proxying `/api` to `127.0.0.1:8000`), run:
```powershell
.\scripts\run_dev.ps1
Push-Location frontend; npm run dev; Pop-Location
```

## 2. Docker Compose Production Deployment

NEXUS provides [Dockerfile.backend](file:///c:/Projects/NEXUS/Dockerfile.backend), [Dockerfile.frontend](file:///c:/Projects/NEXUS/Dockerfile.frontend), [docker-compose.yml](file:///c:/Projects/NEXUS/docker-compose.yml), and [deploy/nginx.conf](file:///c:/Projects/NEXUS/deploy/nginx.conf):
- **Single-Worker Policy**: Backend runs strictly with `uvicorn ... --workers 1`, `NEXUS_MAX_ACTIVE_MODELS=1`, `NEXUS_MAX_HEAVY_WORKERS=1`, and CPU limit `4.0` / RAM `4G` to preserve `ResourceGuard` and SQLite WAL invariants.
- **Nginx Reverse Proxy & SSE**: `/api/` requests proxy to `nexus-backend:8000` with `proxy_buffering off;` so Grounded Chat SSE (`/api/v1/chat/stream`) delivers incremental validated deltas immediately, and `client_max_body_size 110M;` supports bounded video uploads.
- **Persistent Storage Volume**: Named volume `nexus_storage` mounts at `/app/storage` containing `nexus.db`, Qdrant collections, uploads, processed media, and local models.
- **TLS / External Exposure Note**: `docker-compose.yml` binds strictly to `127.0.0.1:8000` and `127.0.0.1:8080`. Before exposing beyond localhost, place TLS termination in front of Nginx and enable `NEXUS_AUTH_ENABLED=true` with SHA-256 pre-hashed `NEXUS_AUTH_API_KEYS`.

## 3. Operational Monitoring Checks
- `GET /api/v1/health` and `GET /api/v1/health/ready`
- `GET /api/v1/system/resources`, `/system/storage`, `/system/security-status`
- `POST /api/v1/vectors/reconcile` (`{"dry_run": true}`)
