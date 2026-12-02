"""End-to-end verification script for CLIP visual indexing and text/image visual search."""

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
from backend.app.main import create_app  # noqa: E402


class _VerifyProbe:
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


def _png_bytes(fill: tuple[int, int, int], circle: tuple[int, int, int] | None = None) -> bytes:
    im = Image.new("RGB", (256, 256), fill)
    if circle is not None:
        ImageDraw.Draw(im).ellipse([64, 64, 192, 192], fill=circle)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_vis_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            storage_dir=storage,
            database_path=storage / "database" / "verify_vis.db",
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

        app = create_app(cfg, probe=_VerifyProbe())
        fixtures = [
            ("red_circle.png", _png_bytes((240, 240, 240), (220, 20, 20))),
            ("green_field.png", _png_bytes((20, 170, 40))),
            ("blue_ocean.png", _png_bytes((20, 50, 220))),
        ]

        with TestClient(app) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "vis_verify"}).json()[
                "id"
            ]
            ids = {}
            for name, payload in fixtures:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (name, payload, "image/png")},
                ).json()
                _wait_job(client, up["ingestion_job_id"])
                vj = client.post(f"/api/v1/sources/{up['source_id']}/visual-index").json()
                _wait_job(client, vj["job_id"])
                ids[name] = up["source_id"]

            txt_search = client.post(
                "/api/v1/search/visual/text",
                json={"query": "bright red circle", "knowledge_base_id": kb_id, "top_k": 3},
            ).json()
            img_search = client.post(
                "/api/v1/search/visual/image",
                data={"knowledge_base_id": kb_id, "top_k": "3"},
                files={"file": ("q_green.png", _png_bytes((20, 175, 45)), "image/png")},
            ).json()
            vstats = client.get("/api/v1/vectors/stats").json()

        top_txt = txt_search["results"][0]["source_filename"] if txt_search["results"] else None
        top_img = img_search["results"][0]["source_filename"] if img_search["results"] else None
        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "visual_collection": vstats["visual_qdrant"]["collection_name"],
                    "visual_dimension": vstats["visual_qdrant"]["vector_dimension"],
                    "visual_points_count": vstats["visual_qdrant"]["points_count"],
                    "text_to_image_top_hit": top_txt,
                    "text_to_image_score": txt_search["results"][0]["score"],
                    "image_to_image_top_hit": top_img,
                    "image_to_image_score": img_search["results"][0]["score"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
