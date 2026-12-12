"""Quantitative evaluation of Phase 12 Knowledge Graph extraction & multi-hop recall."""

from __future__ import annotations

import json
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
from backend.app.graph.entity_extractor import EntityExtractor, normalize_entity_key  # noqa: E402
from backend.app.graph.relation_extractor import RelationExtractor  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

CORPUS_DOCS: list[dict[str, object]] = [
    {
        "filename": "team_roster.md",
        "text": "Dr. Elena Vance works at Vertex Labs Inc located in Zurich.",
        "gold_entities": ["dr. elena vance", "vertex labs inc", "zurich"],
        "gold_relations": [
            ("dr. elena vance", "WORKS_AT", "vertex labs inc"),
            ("vertex labs inc", "LOCATED_IN", "zurich"),
        ],
    },
    {
        "filename": "atlas_core.md",
        "text": "Project Atlas uses Engine X. Project Atlas authored by Dr. Elena Vance.",
        "gold_entities": ["project atlas", "engine x", "dr. elena vance"],
        "gold_relations": [
            ("project atlas", "USES", "engine x"),
            ("project atlas", "AUTHORED_BY", "dr. elena vance"),
        ],
    },
    {
        "filename": "engine_deps.md",
        "text": "Engine X depends on Module Z. Module Z is part of Security Subsystem.",
        "gold_entities": ["engine x", "module z", "security subsystem"],
        "gold_relations": [
            ("engine x", "DEPENDS_ON", "module z"),
            ("module z", "PART_OF", "security subsystem"),
        ],
    },
    {
        "filename": "module_faults.md",
        "text": (
            "Security Subsystem references CVE-2025-8841 "
            "and Patch Release occurred on 2026-04-15."
        ),
        "gold_entities": ["security subsystem", "cve-2025-8841", "patch release", "2026-04-15"],
        "gold_relations": [
            ("security subsystem", "REFERENCES", "cve-2025-8841"),
            ("patch release", "OCCURRED_ON", "2026-04-15"),
        ],
    },
    {
        "filename": "horizon_net.md",
        "text": (
            "Project Horizon uses Gateway Alpha. "
            "Gateway Alpha depends on Valve V9 inside Sector-South."
        ),
        "gold_entities": ["project horizon", "gateway alpha", "valve v9", "sector south"],
        "gold_relations": [
            ("project horizon", "USES", "gateway alpha"),
            ("gateway alpha", "DEPENDS_ON", "valve v9"),
            ("valve v9", "LOCATED_IN", "sector south"),
        ],
    },
]

ONE_HOP_QUERIES: list[tuple[str, str]] = [
    ("Dr. Elena Vance", "vertex labs inc"),
    ("Project Atlas", "engine x"),
    ("Engine X", "module z"),
    ("Module Z", "security subsystem"),
    ("Project Horizon", "gateway alpha"),
    ("Gateway Alpha", "valve v9"),
]

TWO_HOP_QUERIES: list[tuple[str, str]] = [
    ("Dr. Elena Vance", "zurich"),
    ("Project Atlas", "module z"),
    ("Engine X", "security subsystem"),
    ("Module Z", "cve-2025-8841"),
    ("Project Horizon", "valve v9"),
    ("Gateway Alpha", "sector south"),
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


def _wait_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.03)
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    ent_ext = EntityExtractor()
    rel_ext = RelationExtractor()

    ent_tp = ent_fp = ent_fn = 0
    rel_tp = rel_fp = rel_fn = 0
    for doc in CORPUS_DOCS:
        text = str(doc["text"])
        ents = ent_ext.extract(text)
        rels = rel_ext.extract(text, ents, max_relations=25)

        pred_ent_keys = {e.normalized_key for e in ents}
        gold_ent_keys = {normalize_entity_key(g) for g in doc["gold_entities"]}  # type: ignore[arg-type]
        ent_tp += len(pred_ent_keys & gold_ent_keys)
        ent_fp += len(pred_ent_keys - gold_ent_keys)
        ent_fn += len(gold_ent_keys - pred_ent_keys)

        pred_rels = {
            (r.source_normalized_key, r.relation_type.value, r.target_normalized_key)
            for r in rels
        }
        gold_rels = {
            (normalize_entity_key(s), rt, normalize_entity_key(t))
            for s, rt, t in doc["gold_relations"]  # type: ignore[attr-defined]
        }
        rel_tp += len(pred_rels & gold_rels)
        rel_fp += len(pred_rels - gold_rels)
        rel_fn += len(gold_rels - pred_rels)

    ent_p = ent_tp / float(ent_tp + ent_fp) if (ent_tp + ent_fp) else 0.0
    ent_r = ent_tp / float(ent_tp + ent_fn) if (ent_tp + ent_fn) else 0.0
    ent_f1 = (2 * ent_p * ent_r / (ent_p + ent_r)) if (ent_p + ent_r) else 0.0

    rel_p = rel_tp / float(rel_tp + rel_fp) if (rel_tp + rel_fp) else 0.0
    rel_r = rel_tp / float(rel_tp + rel_fn) if (rel_tp + rel_fn) else 0.0
    rel_f1 = (2 * rel_p * rel_r / (rel_p + rel_r)) if (rel_p + rel_r) else 0.0

    with tempfile.TemporaryDirectory(prefix="nexus_eval_kg_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "eval_kg.db",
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
            kb1 = client.post("/api/v1/knowledge-bases", json={"name": "eval-kg1"}).json()["id"]
            kb2 = client.post("/api/v1/knowledge-bases", json={"name": "eval-kg2"}).json()["id"]

            uploaded_src_ids: list[str] = []
            for doc in CORPUS_DOCS:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                    files={
                        "file": (
                            str(doc["filename"]),
                            str(doc["text"]).encode("utf-8"),
                            "text/markdown",
                        )
                    },
                ).json()
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"
                uploaded_src_ids.append(up["source_id"])

            trap_up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb2, "auto_ingest": "true"},
                files={
                    "file": (
                        "trap.md",
                        b"Project Atlas uses SecretTrapNode-KB2.",
                        "text/markdown",
                    )
                },
            ).json()
            assert _wait_job(client, trap_up["ingestion_job_id"])["status"] == "COMPLETED"

            one_hop_hits = 0
            cross_kb_leaks = 0
            for q_ent, expected_nbr in ONE_HOP_QUERIES:
                gq = client.post(
                    "/api/v1/graph/query",
                    json={"query": q_ent, "knowledge_base_id": kb1, "max_hops": 1},
                ).json()
                keys = {n["normalized_key"] for n in gq["nodes"]}
                if expected_nbr in keys:
                    one_hop_hits += 1
                if any("secrettrapnode" in k for k in keys):
                    cross_kb_leaks += 1

            two_hop_hits = 0
            for q_ent, expected_nbr in TWO_HOP_QUERIES:
                gq = client.post(
                    "/api/v1/graph/query",
                    json={"query": q_ent, "knowledge_base_id": kb1, "max_hops": 2},
                ).json()
                keys = {n["normalized_key"] for n in gq["nodes"]}
                if expected_nbr in keys:
                    two_hop_hits += 1
                if any("secrettrapnode" in k for k in keys):
                    cross_kb_leaks += 1

            # Delete engine_deps.md (index 2) and measure stale post-delete leakage
            del_sid = uploaded_src_ids[2]
            assert client.delete(f"/api/v1/sources/{del_sid}").status_code == 204
            after_del = client.post(
                "/api/v1/graph/query",
                json={"query": "Project Atlas", "knowledge_base_id": kb1, "max_hops": 2},
            ).json()
            stale_leaks = sum(1 for ev in after_del["evidences"] if ev["source_id"] == del_sid)
            stale_leaks += sum(
                1 for n in after_del["nodes"] if n["normalized_key"] == "module z"
            )

            report = {
                "corpus_documents": len(CORPUS_DOCS),
                "entity_precision": round(ent_p, 4),
                "entity_recall": round(ent_r, 4),
                "entity_f1": round(ent_f1, 4),
                "relation_precision": round(rel_p, 4),
                "relation_recall": round(rel_r, 4),
                "relation_f1": round(rel_f1, 4),
                "one_hop_recall": round(one_hop_hits / float(len(ONE_HOP_QUERIES)), 4),
                "two_hop_recall": round(two_hop_hits / float(len(TWO_HOP_QUERIES)), 4),
                "cross_kb_leakage": cross_kb_leaks,
                "stale_post_delete_leakage": stale_leaks,
            }
            print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
