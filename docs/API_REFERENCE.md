# NEXUS REST API Reference (v1)

Base URL (localhost-only default): `http://127.0.0.1:8000`
Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

All error responses return a consistent JSON structure:

```json
{
  "error_code": "ENTITY_NOT_FOUND",
  "message": "Knowledge base '...' not found.",
  "details": {},
  "correlation_id": "..."
}
```

## Endpoints

### Health & System Telemetry
- `GET /api/v1/health` (`200 OK`): Application liveness metadata.
- `GET /api/v1/health/ready` (`200 OK` / `503 Service Unavailable`): Verifies SQLite connectivity, Alembic schema presence, and non-critical resource state.
- `GET /api/v1/system/resources` (`200 OK`): CPU, RAM, disk (`C:\` and project drive), optional GPU telemetry, active thresholds, and recent resource events.
- `GET /api/v1/system/storage` (`200 OK`): Per-directory storage breakdown (`database`, `uploads`, `processed`, `models`, `tmp`, `logs`), reservations, and stale candidate count.
- `GET /api/v1/system/models` (`200 OK`): Registered model lifecycle states and cache accounting (`HF_HOME`, `TORCH_HOME`, download policy).
- `GET /api/v1/system/workers` (`200 OK`): Active and recent NEXUS-tracked worker states.

### Knowledge Bases
- `POST /api/v1/knowledge-bases` (`201 Created`, `409 Conflict`, `422 Validation Error`)
- `GET /api/v1/knowledge-bases?limit=20&offset=0&status=ACTIVE` (`200 OK`)
- `GET /api/v1/knowledge-bases/{id}` (`200 OK`, `404 Not Found`)
- `PATCH /api/v1/knowledge-bases/{id}` (`200 OK`, `404 Not Found`, `409 Conflict`)
- `DELETE /api/v1/knowledge-bases/{id}` (`204 No Content`, `404 Not Found`, `409 Conflict` if active jobs exist)

### Sources (Metadata Registration)
- `POST /api/v1/sources` (`201 Created`, `400 Unsafe Path`, `404 KB Not Found`, `409 Duplicate Hash`)
- `GET /api/v1/sources?limit=20&offset=0&knowledge_base_id=...&status=...` (`200 OK`)
- `GET /api/v1/sources/{id}` (`200 OK`, `404 Not Found`)
- `DELETE /api/v1/sources/{id}` (`204 No Content`, `404 Not Found`, `409 Conflict` if active jobs exist)

### Persistent Jobs
- `POST /api/v1/jobs` (`202 Accepted`, `422 Unsupported Job Type / Validation`, `503/507/429 ResourceGuard`)
- `GET /api/v1/jobs?limit=20&offset=0&knowledge_base_id=...&source_id=...&status=...&job_type=...` (`200 OK`)
- `GET /api/v1/jobs/{id}` (`200 OK`, `404 Not Found`)
- `POST /api/v1/jobs/{id}/cancel` (`200 OK`, `404 Not Found`, `409 Already Terminal`)
