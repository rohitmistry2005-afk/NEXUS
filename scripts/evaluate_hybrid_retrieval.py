"""Controlled multi-mode evaluation: Dense vs BM25 Lexical vs Hybrid (RRF + Rerank)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

CORPUS: list[tuple[str, str, str]] = [
    (
        "doc_err4091",
        "exact_code",
        "Fault Code NX-ERR-4091: Secondary coolant manifold B2 dropped below 140 kPa. "
        "Close bypass relay KR-77 before cycling impeller pump.",
    ),
    (
        "doc_err5022",
        "exact_code",
        "Fault Code NX-ERR-5022: Telemetry CRC32 checksum frame fault on bus CAN-3. "
        "Inspect shielding continuity and replace terminator resistor R42.",
    ),
    (
        "doc_alembic14",
        "exact_code",
        "Migration revision 0014_hybrid_retrieval_schema provisions SQLite FTS5 virtual table "
        "chunk_fts_v1 with tokenize unicode61 and GenerationRun.retrieval_mode.",
    ),
    (
        "doc_rtx3050",
        "exact_code",
        "Hardware profile RTX3050-6GB locks default_model_device to CPU when max_active_models=1 "
        "with OpenMP thread cap at four cores and 3.0 GB project storage quota.",
    ),
    (
        "doc_sha_check",
        "exact_code",
        "Verification token SHA256-0x8F4A9C validates safetensors weight signatures prior to "
        "MiniLM-L6-v2 and CLIP-ViT-B32 activation.",
    ),
    (
        "doc_cve_patch",
        "exact_code",
        "Advisory NEXUS-SEC-2026-118 restricts external LLM prompt payloads by requiring explicit "
        "allow_external_generation consent and scrubbing restricted conversation turns.",
    ),
    (
        "doc_heap_gc",
        "semantic",
        "Automatic heap garbage collection reclaims orphaned slab allocations whenever worker "
        "process resident memory approaches system pressure limits.",
    ),
    (
        "doc_hnsw_graph",
        "semantic",
        "Hierarchical Navigable Small World graphs organize high-dimensional unit vectors into "
        "layered proximity shortcuts for logarithmic approximate nearest-neighbor lookup.",
    ),
    (
        "doc_bm25_idf",
        "semantic",
        "Okapi BM25 scores term rarity using inverse document frequency dampened by saturating "
        "term counts and passage length normalization.",
    ),
    (
        "doc_rrf_rank",
        "semantic",
        "Reciprocal rank fusion merges incompatible similarity scales from lexical and neural "
        "retrievers via reciprocal denominator rank weights without score calibration.",
    ),
    (
        "doc_qdrant_wal",
        "semantic",
        "Write-ahead disk logs persist HNSW index mutations sequentially on local storage so "
        "abrupt power loss replays cleanly on startup.",
    ),
    (
        "doc_tesseract_ocr",
        "ocr",
        "Optical character recognition transforms scanned bitmap schematics into searchable "
        "indexed passages retaining bounding-box coordinates and confidence scores.",
    ),
    (
        "doc_csv_table",
        "table",
        "Structured inventory ledger tracks VALVE-88 in Sector-South under STANDBY status and "
        "PUMP-19 in Sector-North under ACTIVE telemetry supervision.",
    ),
    (
        "doc_audio_seg",
        "audio",
        "Spoken briefing transcript at timestamp 00:01:15..00:01:28 confirms turbine blade "
        "clearance measured 2.4 mm during cold spin inspection.",
    ),
    (
        "doc_video_ocr",
        "video",
        "Slide OCR capture from frame #12 at 00:00:24 displays thermal interlock setpoint 92C "
        "for auxiliary heat exchanger HX-09.",
    ),
    (
        "doc_noise_coffee",
        "distractor",
        "Espresso extraction at 9 bars with 200 micron conical burr grind produces balanced crema.",
    ),
    (
        "doc_sib_711",
        "exact_code_sibling",
        "Controller Subsystem Bulletin: Inspect primary rail voltage, confirm telemetry heartbeat, "
        "and notify operations engineering immediately upon fault event NX-711.",
    ),
    (
        "doc_sib_712",
        "exact_code_sibling",
        "Controller Subsystem Bulletin: Inspect primary rail voltage, confirm telemetry heartbeat, "
        "and notify operations engineering immediately upon fault event NX-712.",
    ),
    (
        "doc_sib_713",
        "exact_code_sibling",
        "Controller Subsystem Bulletin: Inspect primary rail voltage, confirm telemetry heartbeat, "
        "and notify operations engineering immediately upon fault event NX-713.",
    ),
    (
        "doc_sib_714",
        "exact_code_sibling",
        "Controller Subsystem Bulletin: Inspect primary rail voltage, confirm telemetry heartbeat, "
        "and notify operations engineering immediately upon fault event NX-714.",
    ),
    (
        "doc_para_temp",
        "semantic_zero_overlap",
        "Rapid semiconductor junction overheating causes permanent silicon degradation "
        "inside high-voltage power stages.",
    ),
    (
        "doc_para_net",
        "semantic_zero_overlap",
        "Excessive queuing delays between gateway routers induce dropped datagrams during "
        "peak uplink congestion.",
    ),
]

# Format: (query_text, expected_doc_ids, is_exact_term_query)
QUERIES: list[tuple[str, set[str], bool]] = [
    ("NX-ERR-4091 bypass relay KR-77", {"doc_err4091"}, True),
    ("NX-ERR-5022 terminator resistor R42", {"doc_err5022"}, True),
    ("0014_hybrid_retrieval_schema chunk_fts_v1 unicode61", {"doc_alembic14"}, True),
    ("RTX3050-6GB max_active_models CPU quota", {"doc_rtx3050"}, True),
    ("SHA256-0x8F4A9C safetensors verification", {"doc_sha_check"}, True),
    ("NEXUS-SEC-2026-118 allow_external_generation", {"doc_cve_patch"}, True),
    ("VALVE-88 Sector-South STANDBY", {"doc_csv_table"}, True),
    ("HX-09 frame #12 interlock 92C", {"doc_video_ocr"}, True),
    ("NX-713", {"doc_sib_713"}, True),
    ("NX-714", {"doc_sib_714"}, True),
    (
        "How does automated memory cleanup reclaim unused allocations under heavy RAM load?",
        {"doc_heap_gc"},
        False,
    ),
    (
        "Layered proximity graph shortcuts for fast approximate vector lookup",
        {"doc_hnsw_graph"},
        False,
    ),
    (
        "Combining incomparable lexical and dense rank lists without score scaling",
        {"doc_rrf_rank"},
        False,
    ),
    (
        "Crash recovery sequential disk logging for vector index writes",
        {"doc_qdrant_wal"},
        False,
    ),
    ("Cold spin check turbine spacing millimetre reading", {"doc_audio_seg"}, False),
    (
        "Extracting searchable words and page coordinates from scanned images",
        {"doc_tesseract_ocr"},
        False,
    ),
    ("Rare word frequency weighting saturated by passage length", {"doc_bm25_idf"}, False),
    ("Coolant pressure drop below 140 kPa impeller restart", {"doc_err4091"}, False),
    ("chip thermal damage when transistor becomes too hot", {"doc_para_temp"}, False),
    ("network traffic bottleneck losing packets across switches", {"doc_para_net"}, False),
]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> None:
    deadline = time.monotonic() + 120.0
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        st = last.get("status")
        if st == "COMPLETED":
            return
        if st in ("FAILED", "CANCELLED", "INTERRUPTED"):
            raise RuntimeError(f"Job {job_id} ended with {st}: {last.get('error_message')}")
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {job_id}: last={last}")


def _eval_mode(
    client: TestClient,
    *,
    kb_id: str,
    source_to_doc: dict[str, str],
    isolated_source_ids: set[str],
    deleted_source_ids: set[str],
    mode: str,
) -> dict[str, object]:
    p1: list[float] = []
    r3: list[float] = []
    r5: list[float] = []
    exact_r3: list[float] = []
    mrr5: list[float] = []
    ndcg5: list[float] = []
    cross_kb_leaks = 0
    stale_leaks = 0

    for query_text, rel_docs, is_exact in QUERIES:
        if mode == "hybrid":
            resp = client.post(
                "/api/v1/search/hybrid",
                json={
                    "query": query_text,
                    "top_k": 5,
                    "knowledge_base_id": kb_id,
                    "require_kb_scope": True,
                },
            ).json()
        else:
            resp = client.post(
                "/api/v1/search/semantic",
                json={
                    "query": query_text,
                    "mode": mode,
                    "top_k": 5,
                    "knowledge_base_id": kb_id,
                    "require_kb_scope": True,
                },
            ).json()

        results = resp["results"]
        ranked_docs: list[str] = []
        for hit in results:
            sid = hit["source_id"]
            if sid in isolated_source_ids or hit["knowledge_base_id"] != kb_id:
                cross_kb_leaks += 1
            if sid in deleted_source_ids:
                stale_leaks += 1
            ranked_docs.append(source_to_doc.get(sid, "UNKNOWN"))

        p1.append(1.0 if ranked_docs and ranked_docs[0] in rel_docs else 0.0)
        rec3 = sum(1 for d in rel_docs if d in set(ranked_docs[:3])) / float(len(rel_docs))
        rec5 = sum(1 for d in rel_docs if d in set(ranked_docs[:5])) / float(len(rel_docs))
        r3.append(rec3)
        r5.append(rec5)
        if is_exact:
            exact_r3.append(rec3)

        rr = 0.0
        for idx, doc_id in enumerate(ranked_docs[:5], start=1):
            if doc_id in rel_docs:
                rr = 1.0 / float(idx)
                break
        mrr5.append(rr)

        dcg = 0.0
        for idx, doc_id in enumerate(ranked_docs[:5], start=1):
            if doc_id in rel_docs:
                dcg += 1.0 / math.log2(idx + 1)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel_docs), 5) + 1))
        ndcg5.append(dcg / idcg if idcg > 0 else 0.0)

    n = float(len(QUERIES))
    return {
        "mode": mode,
        "precision_at_1": round(sum(p1) / n, 4),
        "recall_at_3": round(sum(r3) / n, 4),
        "recall_at_5": round(sum(r5) / n, 4),
        "mrr_at_5": round(sum(mrr5) / n, 4),
        "ndcg_at_5": round(sum(ndcg5) / n, 4),
        "exact_term_recall_at_3": round(sum(exact_r3) / max(1, len(exact_r3)), 4),
        "cross_kb_leakage": cross_kb_leaks,
        "stale_post_delete_leakage": stale_leaks,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_eval_hybrid_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "eval_hybrid.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            model_cache_dir=(PROJECT_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(PROJECT_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(PROJECT_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(PROJECT_ROOT / "storage" / "models" / "torch").resolve(),
            allow_external_storage_roots=True,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_main = client.post(
                "/api/v1/knowledge-bases", json={"name": "eval-main"}
            ).json()["id"]
            kb_iso = client.post("/api/v1/knowledge-bases", json={"name": "eval-iso"}).json()["id"]

            source_to_doc: dict[str, str] = {}
            for doc_id, _cat, body in CORPUS:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_main, "auto_ingest": "true"},
                    files={"file": (f"{doc_id}.txt", body.encode("utf-8"), "text/plain")},
                ).json()
                _wait_job(client, up["ingestion_job_id"])
                emb = client.post(f"/api/v1/sources/{up['source_id']}/embed", json={}).json()
                _wait_job(client, emb["job_id"])
                source_to_doc[up["source_id"]] = doc_id

            # Trap source in isolated KB with identical codes
            iso_up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_iso, "auto_ingest": "true"},
                files={
                    "file": (
                        "trap_iso.txt",
                        b"NX-ERR-4091 NX-ERR-5022 VALVE-88 secret cross-KB trap",
                        "text/plain",
                    )
                },
            ).json()
            _wait_job(client, iso_up["ingestion_job_id"])
            iso_emb = client.post(f"/api/v1/sources/{iso_up['source_id']}/embed", json={}).json()
            _wait_job(client, iso_emb["job_id"])

            # Deleted source in kb_main to verify zero post-delete stale leakage
            del_up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_main, "auto_ingest": "true"},
                files={
                    "file": (
                        "deleted_doc.txt",
                        b"NX-ERR-4091 deleted ephemeral fault advisory",
                        "text/plain",
                    )
                },
            ).json()
            _wait_job(client, del_up["ingestion_job_id"])
            del_emb = client.post(f"/api/v1/sources/{del_up['source_id']}/embed", json={}).json()
            _wait_job(client, del_emb["job_id"])
            assert client.delete(f"/api/v1/sources/{del_up['source_id']}").status_code == 204

            isolated_sids = {iso_up["source_id"]}
            deleted_sids = {del_up["source_id"]}

            dense_metrics = _eval_mode(
                client,
                kb_id=kb_main,
                source_to_doc=source_to_doc,
                isolated_source_ids=isolated_sids,
                deleted_source_ids=deleted_sids,
                mode="dense",
            )
            bm25_metrics = _eval_mode(
                client,
                kb_id=kb_main,
                source_to_doc=source_to_doc,
                isolated_source_ids=isolated_sids,
                deleted_source_ids=deleted_sids,
                mode="lexical",
            )
            hybrid_metrics = _eval_mode(
                client,
                kb_id=kb_main,
                source_to_doc=source_to_doc,
                isolated_source_ids=isolated_sids,
                deleted_source_ids=deleted_sids,
                mode="hybrid",
            )

            report = {
                "corpus_documents": len(CORPUS),
                "queries_evaluated": len(QUERIES),
                "results_by_mode": {
                    "dense": dense_metrics,
                    "bm25": bm25_metrics,
                    "hybrid": hybrid_metrics,
                },
            }
            print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
