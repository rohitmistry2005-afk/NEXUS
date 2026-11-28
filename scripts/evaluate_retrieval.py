"""Offline semantic retrieval evaluation harness on a 24-doc / 32-query local benchmark."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

CORPUS: list[tuple[str, str, str]] = [
    (
        "doc_rag",
        "architecture",
        "Retrieval-Augmented Generation combines dense semantic vector retrieval with "
        "grounded context synthesis over verified document chunks.",
    ),
    (
        "doc_minilm",
        "ml",
        "Sentence transformer MiniLM models encode short passages into 384-dimensional "
        "unit vectors using mean pooling and L2 normalization.",
    ),
    (
        "doc_qdrant",
        "vectors",
        "Local Qdrant persistence stores HNSW cosine indexes inside project directories "
        "without external server daemons or Docker containers.",
    ),
    (
        "doc_sqlite_wal",
        "database",
        "SQLite Write-Ahead Logging enables concurrent readers alongside transactional "
        "foreign key enforcement and deterministic migrations.",
    ),
    (
        "doc_alembic",
        "database",
        "Alembic schema revisions preserve prior DDL migrations while introducing forward "
        "tables cleanly with batch SQLite support.",
    ),
    (
        "doc_chunking",
        "ingestion",
        "Token-aware boundary chunking splits documents around 200 tokens with overlap "
        "so semantic context stays intact across boundaries.",
    ),
    (
        "doc_pdf",
        "ingestion",
        "PyMuPDF extracts text blocks and page provenance numbers cleanly from "
        "multi-page PDF documents without spawning cloud OCR calls.",
    ),
    (
        "doc_docx",
        "ingestion",
        "ZIP bomb hardening limits compressed entry count, maximum entry bytes, and "
        "decompression ratios when inspecting DOCX archives.",
    ),
    (
        "doc_sha256",
        "security",
        "Streaming SHA-256 checksum computation prevents duplicate file ingestion and "
        "verifies downloaded safetensors weights against tampered files.",
    ),
    (
        "doc_pathsec",
        "security",
        "Canonical path containment rejects directory traversal, null bytes, UNC paths, "
        "and NTFS reparse junctions outside project storage.",
    ),
    (
        "doc_resguard",
        "infra",
        "ResourceGuard monitors available RAM, C drive free storage, and phase budgets "
        "before admitting heavy CPU or disk-intensive jobs.",
    ),
    (
        "doc_worker",
        "infra",
        "WorkerManager enforces cooperative cancellation heartbeats, timeout bounds, "
        "and process-tree termination on Windows runtimes.",
    ),
    (
        "doc_modelmgr",
        "ml",
        "ModelManager implements lazy model loading, active-inference reference "
        "counting, and idle eviction after five minutes of inactivity.",
    ),
    (
        "doc_outbox",
        "sync",
        "Persistent LifecycleEvent outbox tables coordinate cross-store deletions "
        "between SQLite Chunk rows and Qdrant vector points.",
    ),
    (
        "doc_gen",
        "sync",
        "Content generation counters ensure document reprocessing invalidates prior "
        "generation vectors cleanly before publishing updated embeddings.",
    ),
    (
        "doc_reconcile",
        "sync",
        "Reconciliation scans Qdrant collections against published VectorReference rows "
        "to eliminate orphaned or dangling embeddings.",
    ),
    (
        "doc_fastapi",
        "backend",
        "FastAPI modular routers expose versioned REST APIs with Pydantic validation "
        "schemas and structured JSON error responses.",
    ),
    (
        "doc_logging",
        "backend",
        "Structured logging attaches correlation IDs per HTTP request and tracks "
        "rotating file sizes within project log limits.",
    ),
    (
        "doc_sourdough",
        "distractor",
        "Artisan sourdough fermentation relies on lactobacilli acidity and hydrated "
        "wheat gluten before baking on stone hearths.",
    ),
    (
        "doc_espresso",
        "distractor",
        "Dialing in an espresso grinder balances roast density, extraction pressure, "
        "and shot duration for balanced crema.",
    ),
    (
        "doc_orbit",
        "distractor",
        "Kepler orbital mechanics describe elliptical planetary trajectories governed "
        "by inverse-square gravitational attraction.",
    ),
    (
        "doc_botany",
        "distractor",
        "Chlorophyll pigments inside leaf chloroplasts capture red and blue "
        "wavelengths to drive photosynthetic carbon fixation.",
    ),
    (
        "doc_violin",
        "distractor",
        "Spruce soundboards and maple ribs resonate across acoustic string harmonics "
        "when bowed inside concert halls.",
    ),
    (
        "doc_glacier",
        "distractor",
        "Alpine glaciers slowly carve U-shaped valleys as basal ice slides over "
        "fractured bedrock under gravity.",
    ),
]

QUERIES: list[tuple[str, set[str]]] = [
    ("How does RAG retrieve grounded context chunks?", {"doc_rag"}),
    ("How many dimensions does MiniLM produce?", {"doc_minilm"}),
    ("What pooling and normalization are applied to embeddings?", {"doc_minilm"}),
    ("Where are vector indexes saved without Docker?", {"doc_qdrant"}),
    ("Which database mode allows concurrent reads with foreign keys?", {"doc_sqlite_wal"}),
    ("How do schema upgrades avoid breaking existing tables?", {"doc_alembic"}),
    ("How are long extracted texts split cleanly with overlap?", {"doc_chunking"}),
    ("Which library extracts PDF pages with page numbers?", {"doc_pdf"}),
    ("How are malformed compressed Word documents blocked?", {"doc_docx"}),
    ("How does NEXUS detect file deduplication and tampered weights?", {"doc_sha256"}),
    ("How are symlink and directory traversal escapes stopped?", {"doc_pathsec"}),
    ("What component blocks jobs when RAM or C drive is low?", {"doc_resguard"}),
    ("How are stuck Windows background worker processes stopped cleanly?", {"doc_worker"}),
    ("How are idle ML models evicted safely without breaking inference?", {"doc_modelmgr"}),
    ("How does NEXUS track pending cross-store deletions?", {"doc_outbox"}),
    ("What stops stale vectors from appearing after reprocessing?", {"doc_gen", "doc_reconcile"}),
    ("How are orphaned Qdrant points detected and deleted?", {"doc_reconcile"}),
    ("How do HTTP requests carry trace IDs in JSON logs?", {"doc_logging"}),
    ("What web framework validates requests using Pydantic?", {"doc_fastapi"}),
    ("Wait time and pressure in coffee extraction", {"doc_espresso"}),
    ("Sourdough wild yeast bread fermentation", {"doc_sourdough"}),
    ("Elliptical planetary motion and gravity", {"doc_orbit"}),
    ("Plant leaf light absorption for photosynthesis", {"doc_botany"}),
    ("Acoustic resonance in wooden string instruments", {"doc_violin"}),
    ("Ice erosion carving alpine mountain valleys", {"doc_glacier"}),
    ("Cosine similarity search engine with local files", {"doc_qdrant", "doc_rag"}),
    ("CPU inference reference counting lock before unloading weights", {"doc_modelmgr"}),
    ("Protection against zip compression ratio explosions", {"doc_docx"}),
    ("Preventing stale search hits during document updates", {"doc_gen", "doc_reconcile"}),
    ("Monitoring free disk space on Windows C drive", {"doc_resguard"}),
    ("Checking safetensors integrity before loading neural networks", {"doc_sha256", "doc_minilm"}),
    ("Token limit chunk overlap configuration", {"doc_chunking"}),
]


def _wait(client: TestClient, job_id: str) -> None:
    import time

    for _ in range(4800):
        status = client.get(f"/api/v1/jobs/{job_id}").json()["status"]
        if status == "COMPLETED":
            return
        if status in ("FAILED", "CANCELLED", "INTERRUPTED"):
            raise RuntimeError(f"Job {job_id} ended with {status}")
        time.sleep(0.025)
    raise TimeoutError(f"Timed out waiting for {job_id}")


def run_evaluation() -> dict[str, object]:
    eval_dir = PROJECT_ROOT / "storage" / "tmp" / "eval_retrieval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir, ignore_errors=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    try:
        settings = Settings(
            project_root=PROJECT_ROOT,
            env="testing",
            storage_dir=eval_dir / "storage",
            database_path=eval_dir / "storage" / "eval.db",
            uploads_dir=eval_dir / "storage" / "uploads",
            processed_dir=eval_dir / "storage" / "processed",
            vectors_dir=eval_dir / "storage" / "vectors" / "qdrant",
            backup_dir=eval_dir / "storage" / "backups",
            tmp_dir=eval_dir / "storage" / "tmp",
            log_dir=eval_dir / "storage" / "logs",
            model_cache_dir=PROJECT_ROOT / "storage" / "models",
            tokenizer_dir=PROJECT_ROOT / "storage" / "tokenizers",
            hf_home=PROJECT_ROOT / "storage" / "models" / "huggingface",
            torch_home=PROJECT_ROOT / "storage" / "models" / "torch",
        )
        settings.ensure_storage_directories()
        cfg = Config("alembic.ini")
        cfg.set_main_option("sqlalchemy.url", settings.sqlalchemy_database_url)
        command.upgrade(cfg, "head")

        app = create_app(settings)
        source_to_doc: dict[str, str] = {}
        with TestClient(app) as client:
            kb_res = client.post("/api/v1/knowledge-bases", json={"name": "eval-corpus"})
            kb_res.raise_for_status()
            kb_id = kb_res.json()["id"]
            for doc_id, _cat, text in CORPUS:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (f"{doc_id}.txt", text.encode("utf-8"), "text/plain")},
                ).json()
                _wait(client, up["ingestion_job_id"])
                emb = client.post(f"/api/v1/sources/{up['source_id']}/embed", json={}).json()
                _wait(client, emb["job_id"])
                source_to_doc[up["source_id"]] = doc_id

            p1, p3, p5 = [], [], []
            r3, r5 = [], []
            h1, h3, h5 = [], [], []
            mrr5, ndcg5 = [], []
            rel_scores, irrel_scores = [], []
            latencies_ms = []

            for query_text, relevant_docs in QUERIES:
                resp = client.post(
                    "/api/v1/search/semantic",
                    json={"query": query_text, "top_k": 5, "knowledge_base_id": kb_id},
                ).json()
                latencies_ms.append(resp["elapsed_ms"])
                ranked_docs = [source_to_doc[item["source_id"]] for item in resp["results"]]
                for item in resp["results"]:
                    doc_id = source_to_doc[item["source_id"]]
                    if doc_id in relevant_docs:
                        rel_scores.append(item["score"])
                    else:
                        irrel_scores.append(item["score"])

                def _prec(k: int, rd=ranked_docs, rel=relevant_docs) -> float:
                    top = rd[:k]
                    return sum(1 for d in top if d in rel) / max(1, len(top))

                def _rec(k: int, rd=ranked_docs, rel=relevant_docs) -> float:
                    top = set(rd[:k])
                    return sum(1 for d in rel if d in top) / max(1, len(rel))

                def _hit(k: int, rd=ranked_docs, rel=relevant_docs) -> float:
                    return 1.0 if any(d in rel for d in rd[:k]) else 0.0

                p1.append(_prec(1))
                p3.append(_prec(3))
                p5.append(_prec(5))
                r3.append(_rec(3))
                r5.append(_rec(5))
                h1.append(_hit(1))
                h3.append(_hit(3))
                h5.append(_hit(5))

                rr = 0.0
                for idx, d in enumerate(ranked_docs[:5], start=1):
                    if d in relevant_docs:
                        rr = 1.0 / idx
                        break
                mrr5.append(rr)

                dcg = 0.0
                for idx, d in enumerate(ranked_docs[:5], start=1):
                    if d in relevant_docs:
                        dcg += 1.0 / math.log2(idx + 1)
                ideal_hits = min(len(relevant_docs), 5)
                idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
                ndcg5.append(dcg / idcg if idcg > 0 else 0.0)

            n = len(QUERIES)
            sorted_lat = sorted(latencies_ms)
            p50 = sorted_lat[n // 2]
            p95 = sorted_lat[min(n - 1, int(n * 0.95))]
            avg_rel = sum(rel_scores) / max(1, len(rel_scores))
            avg_irrel = sum(irrel_scores) / max(1, len(irrel_scores))

            return {
                "corpus_documents": len(CORPUS),
                "queries_evaluated": n,
                "precision_at_1": round(sum(p1) / n, 4),
                "precision_at_3": round(sum(p3) / n, 4),
                "precision_at_5": round(sum(p5) / n, 4),
                "recall_at_3": round(sum(r3) / n, 4),
                "recall_at_5": round(sum(r5) / n, 4),
                "hit_rate_at_1": round(sum(h1) / n, 4),
                "hit_rate_at_3": round(sum(h3) / n, 4),
                "hit_rate_at_5": round(sum(h5) / n, 4),
                "mrr_at_5": round(sum(mrr5) / n, 4),
                "ndcg_at_5": round(sum(ndcg5) / n, 4),
                "avg_relevant_score": round(avg_rel, 4),
                "avg_irrelevant_score": round(avg_irrel, 4),
                "score_margin": round(avg_rel - avg_irrel, 4),
                "query_latency_p50_ms": round(p50, 2),
                "query_latency_p95_ms": round(p95, 2),
            }
    finally:
        shutil.rmtree(eval_dir, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
