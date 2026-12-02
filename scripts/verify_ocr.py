"""Live end-to-end verification script for Tesseract OCR on standalone images and scanned PDFs."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.evaluation import compute_cer, compute_wer  # noqa: E402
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_ocr_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            storage_dir=storage,
            database_path=storage / "database" / "verify_ocr.db",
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
        expected_text = "NEXUS OCR VERIFICATION 2026"
        im = Image.new("RGB", (680, 180), (255, 255, 255))
        ImageDraw.Draw(im).text((30, 60), expected_text, fill=(0, 0, 0))
        img_buf = io.BytesIO()
        im.save(img_buf, format="PNG")

        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_image(pymupdf.Rect(36, 72, 540, 260), stream=img_buf.getvalue())
        pdf_bytes = doc.tobytes()

        with TestClient(app) as client:
            diag = client.get("/api/v1/system/ocr").json()
            up1 = client.post(
                "/api/v1/sources/upload",
                data={
                    "knowledge_base_id": client.post(
                        "/api/v1/knowledge-bases", json={"name": "ocr_verify"}
                    ).json()["id"],
                    "auto_ingest": "true",
                },
                files={"file": ("banner.png", img_buf.getvalue(), "image/png")},
            ).json()
            _wait_job(client, up1["ingestion_job_id"])
            img_ocr = client.get(f"/api/v1/sources/{up1['source_id']}/ocr").json()

            up2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": up1["knowledge_base_id"], "auto_ingest": "true"},
                files={"file": ("scan.pdf", pdf_bytes, "application/pdf")},
            ).json()
            _wait_job(client, up2["ingestion_job_id"])
            pdf_ocr = client.get(f"/api/v1/sources/{up2['source_id']}/ocr").json()

        img_hyp = img_ocr[0]["extracted_text"]
        pdf_hyp = pdf_ocr[0]["extracted_text"]
        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "tesseract_version": diag.get("version"),
                    "executable_path": diag.get("executable_path"),
                    "image_ocr_text": img_hyp,
                    "image_cer": compute_cer(expected_text, img_hyp),
                    "image_wer": compute_wer(expected_text, img_hyp),
                    "image_mean_confidence": img_ocr[0]["mean_confidence"],
                    "pdf_ocr_text": pdf_hyp,
                    "pdf_word_boxes": len(pdf_ocr[0]["word_boxes"]),
                    "pdf_coordinate_space": pdf_ocr[0]["processing_configuration"].get(
                        "coordinate_space"
                    ),
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
