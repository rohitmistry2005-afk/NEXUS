"""Real Phase 8 evaluation: Reference vs Whisper audio retrieval Precision/Recall/MRR/nDCG."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

EVAL_QUERIES = [
    {
        "query": "What was the fourth quarter revenue and what drove it?",
        "expected": "briefing_david.flac",
    },
    {
        "query": "Are raw audio binaries allowed to be uploaded externally?",
        "expected": "security_zira.flac",
    },
    {
        "query": "How does ingestion validate headers and store SQLite provenance?",
        "expected": "architecture_david.flac",
    },
    {
        "query": "By how much did customer support response latency improve?",
        "expected": "operations_zira.flac",
    },
    {
        "query": "enterprise cloud adoption forty two million dollars",
        "expected": "briefing_david.flac",
    },
    {
        "query": "explicit user consent raw audio local storage",
        "expected": "security_zira.flac",
    },
    {
        "query": "decoding bounded audio windows sentence semantic retrieval",
        "expected": "architecture_david.flac",
    },
    {
        "query": "automated call transcript indexing twenty five percent improvement",
        "expected": "operations_zira.flac",
    },
]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(1200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            return res
        time.sleep(0.05)
    raise TimeoutError(job_id)


def _score_rankings(rankings: list[list[str]], expected_list: list[str]) -> dict[str, float]:
    n = len(rankings)
    p1 = p3 = r3 = mrr = ndcg5 = 0.0
    for preds, exp in zip(rankings, expected_list, strict=True):
        top3 = preds[:3]
        top5 = preds[:5]
        if preds and preds[0] == exp:
            p1 += 1.0
        if exp in top3:
            p3 += 1.0 / max(1, len(top3))
            r3 += 1.0
        for rank_idx, fn in enumerate(top5, start=1):
            if fn == exp:
                mrr += 1.0 / rank_idx
                ndcg5 += 1.0 / math.log2(rank_idx + 1)
                break
    return {
        "precision_at_1": round(p1 / n, 4),
        "precision_at_3": round(p3 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg_at_5": round(ndcg5 / n, 4),
    }


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-12, na * nb)


def main() -> None:
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "audio"
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_ret.db",
            uploads_dir=tmp / "storage" / "uploads",
            processed_dir=tmp / "storage" / "processed",
            vectors_dir=tmp / "storage" / "vectors",
            backup_dir=tmp / "storage" / "backups",
            tmp_dir=tmp / "storage" / "tmp",
            log_dir=tmp / "storage" / "logs",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_main = client.post("/api/v1/knowledge-bases", json={"name": "Eval Main"}).json()[
                "id"
            ]
            kb_iso = client.post("/api/v1/knowledge-bases", json={"name": "Eval Iso"}).json()["id"]

            source_ids: list[str] = []
            for item in manifest:
                p = fixtures_dir / item["filename"]
                sid = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_main},
                    files={"file": (p.name, p.read_bytes(), "audio/flac")},
                ).json()["source_id"]
                source_ids.append(sid)
                ing = client.post(f"/api/v1/sources/{sid}/ingest", json={"force": False}).json()
                assert _wait_job(client, ing["id"])["status"] == "COMPLETED"
                emb = client.post(f"/api/v1/sources/{sid}/embed", json={"force_reindex": True})
                if emb.status_code == 202:
                    assert _wait_job(client, emb.json()["job_id"])["status"] == "COMPLETED"

            # Isolated second KB source to check zero leakage
            iso_p = fixtures_dir / manifest[0]["filename"]
            iso_sid = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_iso},
                files={"file": ("iso_briefing.flac", iso_p.read_bytes(), "audio/flac")},
            ).json()["source_id"]
            ing_iso = client.post(f"/api/v1/sources/{iso_sid}/ingest", json={"force": False}).json()
            assert _wait_job(client, ing_iso["id"])["status"] == "COMPLETED"
            emb_iso = client.post(f"/api/v1/sources/{iso_sid}/embed", json={"force_reindex": True})
            if emb_iso.status_code == 202:
                assert _wait_job(client, emb_iso.json()["job_id"])["status"] == "COMPLETED"

            # Evaluate actual Whisper-indexed AudioSearchService retrieval
            actual_rankings: list[list[str]] = []
            cross_kb_leaks = 0
            for qspec in EVAL_QUERIES:
                res = client.post(
                    "/api/v1/search/audio",
                    json={
                        "query": qspec["query"],
                        "knowledge_base_id": kb_main,
                        "require_kb_scope": True,
                        "top_k": 5,
                    },
                ).json()
                hits = res["results"]
                if any(h["knowledge_base_id"] != kb_main for h in hits):
                    cross_kb_leaks += 1
                # Deduplicate filename cleanly preserving rank
                seen_fn: list[str] = []
                for h in hits:
                    if h["source_filename"] not in seen_fn:
                        seen_fn.append(h["source_filename"])
                actual_rankings.append(seen_fn)

            # Evaluate Reference-transcript MiniLM baseline directly for comparison
            enc = app.state.container.text_encoder
            ref_vecs = [
                (item["filename"], enc.encode_query(item["reference_text"])) for item in manifest
            ]
            ref_rankings: list[list[str]] = []
            for qspec in EVAL_QUERIES:
                qv = enc.encode_query(qspec["query"])
                scored = sorted(
                    ((fn, _cosine(qv, rv)) for fn, rv in ref_vecs),
                    key=lambda x: -x[1],
                )
                ref_rankings.append([fn for fn, _ in scored])

            # Delete one source & confirm 0 stale leaks
            client.delete(f"/api/v1/sources/{source_ids[0]}")
            post_del = client.post(
                "/api/v1/search/audio",
                json={"query": EVAL_QUERIES[0]["query"], "knowledge_base_id": kb_main, "top_k": 5},
            ).json()
            stale_leaks = sum(1 for h in post_del["results"] if h["source_id"] == source_ids[0])

    expected_list = [q["expected"] for q in EVAL_QUERIES]
    print(
        json.dumps(
            {
                "status": "EVALUATED",
                "query_count": len(EVAL_QUERIES),
                "reference_transcript_metrics": _score_rankings(ref_rankings, expected_list),
                "whisper_transcript_metrics": _score_rankings(actual_rankings, expected_list),
                "cross_kb_leaks": cross_kb_leaks,
                "stale_post_delete_leaks": stale_leaks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
