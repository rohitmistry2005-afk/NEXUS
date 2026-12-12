"""Quantitative held-out evaluation of Phase 11 ML query classification & routing."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import defaultdict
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
from backend.app.routing.contracts import QueryIntent  # noqa: E402
from backend.app.routing.training_data import INTENT_TRAINING_CORPUS  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

# 64 unseen held-out test queries (8 per intent, strictly disjoint from training set)
_EVAL_BY_INTENT: dict[tuple[QueryIntent, str], list[str]] = {
    (QueryIntent.FACTUAL_LOOKUP, "HYBRID"): [
        "What port number does the FastAPI server listen on locally?",
        "Which database pragma enables write-ahead logging in NEXUS?",
        "What is the upper limit on concurrent heavy background workers?",
        "Which neural architecture generates 512-dimensional image vectors?",
        "What directory houses uploaded raw source documents?",
        "Who is designated as incident commander in the escalation roster?",
        "What pixel ceiling applies to standalone image decoding?",
        "Which HTTP response code signals a missing knowledge base?",
    ],
    (QueryIntent.EXACT_IDENTIFIER, "HYBRID"): [
        "Investigate fault signature ERR-9032 in storage logs",
        "Find occurrences of KRNL-PANIC-0x99 in server alerts",
        "Trace part SKU MTR-4402-X9 replacement guidelines",
        "Where is Alembic revision 0015_ml_routing_schema referenced?",
        "Retrieve CVE-2025-8841 mitigation procedure",
        "Search identifier BREAKER-C14 in maintenance notes",
        "Check SHA256-0x7E2D91 artifact digest mismatch alert",
        "Locate setting NEXUS_ROUTING_CONFIDENCE_THRESHOLD definition",
    ],
    (QueryIntent.NUMERICAL_ANALYTICS, "STRUCTURED_ANALYTICS"): [
        "Compute the sum of quarterly shipping costs in the logistics table.",
        "What is the average unit weight per category in the CSV?",
        "How many rows show overdue invoices in the ledger spreadsheet?",
        "Find the maximum CPU temperature recorded across sensor rows.",
        "Calculate total operating profit grouped by fiscal quarter.",
        "What percentage of tickets exceeded SLA targets in metrics CSV?",
        "Count distinct supplier codes inside the procurement xlsx file.",
        "Compute the minimum spare parts inventory across warehouses.",
    ],
    (QueryIntent.VISUAL_SEARCH, "VISUAL_RETRIEVAL"): [
        "Locate diagrams illustrating the red triangle warning badge.",
        "Find uploaded screenshots showing Grafana memory charts.",
        "Show all circuit board schematics saved as PNG pictures.",
        "What is depicted inside the scanned piping blueprint image?",
        "Retrieve visual figures displaying electrical relay layouts.",
        "Find JPEG photos capturing rotor hub corrosion patterns.",
        "Search embedded PDF flowcharts on hardware calibration.",
        "Which image shows a yellow connector pinout diagram?",
    ],
    (QueryIntent.AUDIO_TEMPORAL, "AUDIO_RETRIEVAL"): [
        "What did the operator say around 00:02:15 in the WAV audio?",
        "Search spoken debriefing audio between 00:15 and 01:05.",
        "When did the speaker mention valve pressure inside the MP3?",
        "Locate voicemail transcript segments before 00:40 about alarms.",
        "What was said in the first 60 seconds of the podcast recording?",
        "Find spoken compliance remarks in FLAC audio logs.",
        "Which speaker announced the firmware freeze in the audio call?",
        "Retrieve audio recording timestamps mentioning pump cavitation.",
    ],
    (QueryIntent.VIDEO_TEMPORAL, "VIDEO_RETRIEVAL"): [
        "What text appears on screen at 00:00:35 in the MP4 video?",
        "Show video keyframes depicting the amber alarm indicator.",
        "Locate slides OCR-extracted from the training video near 01:10.",
        "What happened on screen during the MOV walkthrough video?",
        "Search video footage frames for terminal stack trace dialogs.",
        "Find scenes inside the WebM clip where the switch opens.",
        "When in the inspection video is the red warning banner shown?",
        "Retrieve video keyframes showing panel disassembly steps.",
    ],
    (QueryIntent.COMPARATIVE_SYNTHESIS, "MULTIMODAL_HYBRID"): [
        "Compare dense vector similarity against FTS5 BM25 recall.",
        "Contrast local extractive answers versus Gemini cloud generation.",
        "What differences exist between Phase 8 audio and Phase 9 video limits?",
        "Reconcile figures in the sales spreadsheet with the briefing PDF.",
        "Synthesize requirements across privacy policy and resource policy.",
        "Compare trade-offs between single-model eviction and peak RAM.",
        "Correlate the oscilloscope diagram with the spoken incident audio.",
        "Summarize pros and cons of automatic routing versus fixed lexical search.",
    ],
    (QueryIntent.GENERAL_SEMANTIC, "HYBRID"): [
        "How does NEXUS avoid race conditions during concurrent reprocessing?",
        "Explain why separate vector spaces protect heterogeneous embeddings.",
        "Describe how transactional outbox queues ensure eventual cleanup.",
        "Why does canonical path validation reject Windows reparse points?",
        "Explain the role of sliding overlap windows when splitting text chunks.",
        "How do strict citation validators catch ungrounded model claims?",
        "Describe how automatic idle unloading stabilizes long-running RAM.",
        "Why must deleted source excerpts disappear from conversation citation APIs?",
    ],
}

HELD_OUT_QUERIES: list[tuple[str, QueryIntent, str]] = [
    (q, intent, strategy)
    for (intent, strategy), items in _EVAL_BY_INTENT.items()
    for q in items
]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def main() -> int:
    # Verify strict disjointness from training set
    train_texts = {q.strip().lower() for q, _ in INTENT_TRAINING_CORPUS}
    overlap = [q for q, _, _ in HELD_OUT_QUERIES if q.strip().lower() in train_texts]
    assert not overlap, f"Train/eval leakage detected: {overlap}"

    with tempfile.TemporaryDirectory(prefix="nexus_eval_routing_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "eval_routing.db",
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
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "eval-rt-kb"}).json()["id"]
            other_kb = client.post(
                "/api/v1/knowledge-bases", json={"name": "other-rt-kb"}
            ).json()["id"]

            tp: dict[str, int] = defaultdict(int)
            fp: dict[str, int] = defaultdict(int)
            fn: dict[str, int] = defaultdict(int)
            support: dict[str, int] = defaultdict(int)
            correct_intent = 0
            false_routes = 0
            fallback_count = 0
            latencies: list[float] = []

            for query_text, exp_intent, exp_strategy in HELD_OUT_QUERIES:
                t0 = time.perf_counter()
                res = client.post("/api/v1/routing/analyze", json={"query": query_text}).json()
                latencies.append(round((time.perf_counter() - t0) * 1000.0, 2))
                pred_intent = res["predicted_intent"]
                pred_strategy = res["chosen_strategy"]
                support[exp_intent.value] += 1
                if pred_intent == exp_intent.value:
                    correct_intent += 1
                    tp[exp_intent.value] += 1
                else:
                    fp[pred_intent] += 1
                    fn[exp_intent.value] += 1
                if pred_strategy != exp_strategy:
                    false_routes += 1
                if res["low_confidence_fallback"]:
                    fallback_count += 1

            # Verify strict KB scoping on /api/v1/search/hybrid mode=auto
            cross_kb_leaks = 0
            up_other = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": other_kb, "auto_ingest": "true"},
                files={
                    "file": ("secret_other.txt", b"ERR-9032 confidential secret", "text/plain")
                },
            ).json()
            other_job = up_other["ingestion_job_id"]
            while client.get(f"/api/v1/jobs/{other_job}").json()["status"] not in (
                "COMPLETED",
                "FAILED",
            ):
                time.sleep(0.03)
            hy_check = client.post(
                "/api/v1/search/hybrid",
                json={
                    "query": "ERR-9032 confidential",
                    "mode": "auto",
                    "knowledge_base_id": kb_id,
                    "require_kb_scope": True,
                },
            ).json()
            for r in hy_check["results"]:
                if r["knowledge_base_id"] != kb_id:
                    cross_kb_leaks += 1

            per_intent: dict[str, dict[str, float | int]] = {}
            f1_vals: list[float] = []
            for intent_enum in QueryIntent:
                name = intent_enum.value
                t_pos = tp[name]
                f_pos = fp[name]
                f_neg = fn[name]
                prec = t_pos / float(t_pos + f_pos) if (t_pos + f_pos) > 0 else 0.0
                rec = t_pos / float(t_pos + f_neg) if (t_pos + f_neg) > 0 else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                f1_vals.append(f1)
                per_intent[name] = {
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "support": support[name],
                }

            total = len(HELD_OUT_QUERIES)
            sorted_lat = sorted(latencies)
            report = {
                "total_queries": total,
                "intent_accuracy": round(correct_intent / float(total), 4),
                "macro_f1": round(sum(f1_vals) / float(len(f1_vals)), 4),
                "false_routing_rate": round(false_routes / float(total), 4),
                "low_confidence_fallback_rate": round(fallback_count / float(total), 4),
                "http_analyze_mean_ms": round(sum(latencies) / float(total), 2),
                "http_analyze_p95_ms": sorted_lat[min(total - 1, int(total * 0.95))],
                "cross_kb_leakage": cross_kb_leaks,
                "per_intent": per_intent,
            }
            print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
