"""Offline reproducible CLIP visual retrieval evaluation over 32 synthetic visual fixtures."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.evaluation import evaluate_visual_queries  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _EvalProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def _draw_fixture(kind: str, variant: int) -> bytes:
    im = Image.new("RGB", (256, 256), (245, 245, 245))
    d = ImageDraw.Draw(im)
    shift = (variant % 4) * 6
    if kind == "red_circle":
        d.ellipse([48 + shift, 48 + shift, 208 - shift, 208 - shift], fill=(220, 20, 20))
    elif kind == "blue_square":
        im = Image.new("RGB", (256, 256), (240, 248, 255))
        d = ImageDraw.Draw(im)
        d.rectangle([50 + shift, 50 + shift, 206 - shift, 206 - shift], fill=(20, 60, 220))
    elif kind == "green_triangle":
        d.polygon([(128, 36 + shift), (36 + shift, 216), (220 - shift, 216)], fill=(20, 175, 45))
    elif kind == "yellow_star_band":
        im = Image.new("RGB", (256, 256), (30, 30, 60))
        d = ImageDraw.Draw(im)
        d.rectangle([20, 96 + shift, 236, 156 + shift], fill=(250, 215, 20))
    elif kind == "bar_chart":
        for idx, h in enumerate((60, 110, 160, 90)):
            x0 = 32 + idx * 50
            d.rectangle([x0, 220 - h - shift, x0 + 34, 220], fill=(40 + idx * 45, 90, 200))
    elif kind == "flowchart_nodes":
        d.rectangle([30 + shift, 40, 110 + shift, 95], fill=(60, 140, 230), outline=(0, 0, 0))
        d.rectangle([146 - shift, 150, 226 - shift, 205], fill=(230, 110, 50), outline=(0, 0, 0))
        d.line([110 + shift, 67, 146 - shift, 177], fill=(0, 0, 0), width=4)
    elif kind == "checkerboard":
        cell = 64 - (variant % 4) * 4
        for r in range(4):
            for c in range(4):
                col = (20, 20, 20) if (r + c) % 2 == 0 else (240, 240, 240)
                d.rectangle(
                    [c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=col
                )
    else:  # "purple_diamond"
        d.polygon(
            [
                (128, 30 + shift),
                (226 - shift, 128),
                (128, 226 - shift),
                (30 + shift, 128),
            ],
            fill=(150, 30, 200),
        )
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    concepts = [
        ("red_circle", "a red circle on a white background"),
        ("blue_square", "a solid blue square"),
        ("green_triangle", "a green triangle shape"),
        ("yellow_star_band", "a bright yellow horizontal stripe on dark background"),
        ("bar_chart", "a vertical colorful bar chart diagram"),
        ("flowchart_nodes", "two connected flowchart boxes with an arrow line"),
        ("checkerboard", "a black and white checkerboard grid pattern"),
        ("purple_diamond", "a purple diamond polygon shape"),
    ]

    with tempfile.TemporaryDirectory(prefix="nexus_eval_vis_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            ocr_enabled=False,  # isolate visual retrieval evaluation cleanly
            storage_dir=storage,
            database_path=storage / "database" / "eval_vis.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
            use_process_isolation_for_parsing=False,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option(
            "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
        )
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_EvalProbe())
        with TestClient(app) as client:
            kb_a = client.post("/api/v1/knowledge-bases", json={"name": "vis_eval_a"}).json()["id"]
            kb_b = client.post("/api/v1/knowledge-bases", json={"name": "vis_eval_b"}).json()["id"]

            relevant_by_kind: dict[str, set[str]] = {}
            total_assets = 0
            for kind, _q in concepts:
                relevant_by_kind[kind] = set()
                for var in range(4):  # 8 * 4 = 32 distinct visual assets
                    img_bytes = _draw_fixture(kind, var)
                    up_resp = client.post(
                        "/api/v1/sources/upload",
                        data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
                        files={"file": (f"{kind}_{var}.png", img_bytes, "image/png")},
                    )
                    if up_resp.status_code != 201:
                        raise RuntimeError(f"Upload failed ({up_resp.status_code}): {up_resp.text}")
                    up = up_resp.json()
                    _wait_job(client, up["ingestion_job_id"])
                    vj = client.post(f"/api/v1/sources/{up['source_id']}/visual-index").json()
                    _wait_job(client, vj["job_id"])
                    relevant_by_kind[kind].add(up["source_id"])
                    total_assets += 1

            # Evaluate text-to-image + image-to-image across all 8 concepts (16 labelled queries)
            text_cases = []
            image_cases = []
            for kind, prompt in concepts:
                res_txt = client.post(
                    "/api/v1/search/visual/text",
                    json={
                        "query": prompt,
                        "knowledge_base_id": kb_a,
                        "top_k": 5,
                        "require_kb_scope": True,
                    },
                ).json()
                text_cases.append(
                    {
                        "query": prompt,
                        "ranked_ids": [r["source_id"] for r in res_txt["results"]],
                        "relevant_ids": relevant_by_kind[kind],
                        "latency_ms": res_txt["elapsed_ms"],
                    }
                )
                q_img = _draw_fixture(kind, 9)
                res_img = client.post(
                    "/api/v1/search/visual/image",
                    data={"knowledge_base_id": kb_a, "top_k": "5", "require_kb_scope": "true"},
                    files={"file": (f"q_{kind}.png", q_img, "image/png")},
                ).json()
                image_cases.append(
                    {
                        "query": f"image:{kind}",
                        "ranked_ids": [r["source_id"] for r in res_img["results"]],
                        "relevant_ids": relevant_by_kind[kind],
                        "latency_ms": res_img["elapsed_ms"],
                    }
                )

            cross_kb = client.post(
                "/api/v1/search/visual/text",
                json={
                    "query": "a red circle",
                    "knowledge_base_id": kb_b,
                    "top_k": 5,
                    "require_kb_scope": True,
                },
            ).json()

        print(
            json.dumps(
                {
                    "status": "EVALUATED",
                    "dataset_assets_indexed": total_assets,
                    "distinct_concepts": len(concepts),
                    "text_to_image_metrics": evaluate_visual_queries(text_cases, ks=(1, 3, 5)),
                    "image_to_image_metrics": evaluate_visual_queries(image_cases, ks=(1, 3, 5)),
                    "cross_kb_leak_count": cross_kb["total_results"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
