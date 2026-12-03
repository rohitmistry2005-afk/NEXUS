"""Live end-to-end verification of Phase 3 document ingestion on local Uvicorn."""

from __future__ import annotations

import contextlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
import psutil
import pymupdf
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
BASE_URL = "http://127.0.0.1:8000"


def _create_fixtures(tmp_dir: Path) -> dict[str, Path]:
    pdf_path = tmp_dir / "verify_sample.pdf"
    doc = pymupdf.open()
    doc.set_metadata({"title": "NEXUS Verification PDF", "author": "NEXUS"})
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "NEXUS Phase 3 PDF verification page one. "
        "This validates PyMuPDF extraction, normalization, and token-aware chunking.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Page two provides multi-page provenance verification for Phase 4 vector indexing.",
    )
    doc.save(str(pdf_path))
    doc.close()

    docx_path = tmp_dir / "verify_sample.docx"
    d = Document()
    d.core_properties.title = "NEXUS Verification DOCX"
    d.add_heading("Verification Section", level=1)
    d.add_paragraph("DOCX paragraph extracted in true reading order.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Component"
    tbl.cell(0, 1).text = "Status"
    tbl.cell(1, 0).text = "Ingestion"
    tbl.cell(1, 1).text = "Active"
    d.save(str(docx_path))

    txt_path = tmp_dir / "verify_sample.txt"
    txt_path.write_text(
        "NEXUS plain text verification paragraph one.\n\n"
        "Paragraph two preserves symbols like alpha+beta=42 and URLs https://nexus.local.\n",
        encoding="utf-8",
    )

    md_path = tmp_dir / "verify_sample.md"
    md_path.write_text(
        "# NEXUS Markdown\n\n"
        "Testing [markdown link](https://example.org) and fenced code:\n\n"
        "```python\ndef hello() -> str:\n    return 'nexus'\n```\n",
        encoding="utf-8",
    )

    bad_pdf = tmp_dir / "malformed.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nbroken-data")

    return {
        "pdf": pdf_path,
        "docx": docx_path,
        "txt": txt_path,
        "md": md_path,
        "bad_pdf": bad_pdf,
    }


def _tree_rss_mb(pid: int) -> float:
    proc = psutil.Process(pid)
    total = proc.memory_info().rss
    for ch in proc.children(recursive=True):
        with contextlib.suppress(psutil.Error):
            total += ch.memory_info().rss
    return round(total / (1024 * 1024), 2)


def main() -> int:
    log_path = PROJECT_ROOT / "storage" / "logs" / "verify_live_uvicorn.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("w", encoding="utf-8")

    proc = subprocess.Popen(
        [
            str(VENV_PYTHON),
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        text=True,
    )

    peak_rss_mb = 0.0
    results: dict = {"formats": {}}

    try:
        with (
            tempfile.TemporaryDirectory() as td,
            httpx.Client(base_url=BASE_URL, timeout=15.0) as client,
        ):
            fixtures = _create_fixtures(Path(td))

            # Wait for startup
            for _ in range(40):
                try:
                    if client.get("/api/v1/health").status_code == 200:
                        break
                except httpx.RequestError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Backend did not start in time.")

            readiness = client.get("/api/v1/health/ready").json()
            assert readiness["ready"] is True
            results["readiness"] = readiness
            peak_rss_mb = max(peak_rss_mb, _tree_rss_mb(proc.pid))

            kb = client.post(
                "/api/v1/knowledge-bases",
                json={"name": "Live Phase 3 Verification KB", "description": "Temporary test KB"},
            )
            assert kb.status_code == 201
            kb_id = kb.json()["id"]

            source_ids: dict[str, str] = {}
            for fmt in ("pdf", "docx", "txt", "md"):
                fpath = fixtures[fmt]
                t0 = time.perf_counter()
                with fpath.open("rb") as fh:
                    up = client.post(
                        "/api/v1/sources/upload",
                        data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
                        files={"file": (fpath.name, fh, "application/octet-stream")},
                    )
                upload_ms = round((time.perf_counter() - t0) * 1000, 2)
                assert up.status_code == 201
                up_json = up.json()
                sid = up_json["source_id"]
                source_ids[fmt] = sid

                t_ing0 = time.perf_counter()
                ing = client.post(f"/api/v1/sources/{sid}/ingest")
                assert ing.status_code == 202
                jid = ing.json()["id"]

                final_job = None
                for _ in range(100):
                    peak_rss_mb = max(peak_rss_mb, _tree_rss_mb(proc.pid))
                    jr = client.get(f"/api/v1/jobs/{jid}").json()
                    if jr["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                        final_job = jr
                        break
                    time.sleep(0.1)
                proc_ms = round((time.perf_counter() - t_ing0) * 1000, 2)
                assert final_job is not None and final_job["status"] == "COMPLETED"

                units = client.get(f"/api/v1/sources/{sid}/content").json()
                chunks = client.get(f"/api/v1/sources/{sid}/chunks").json()
                token_counts = [c["token_count"] for c in chunks["items"]]
                assert all(1 <= tc <= 200 for tc in token_counts)

                results["formats"][fmt] = {
                    "upload_status": up.status_code,
                    "upload_ms": upload_ms,
                    "file_size_bytes": up_json["file_size_bytes"],
                    "sha256": up_json["content_hash"],
                    "processing_ms": proc_ms,
                    "unit_count": units["total"],
                    "chunk_count": chunks["total"],
                    "token_counts": token_counts,
                    "sample_chunk_text": chunks["items"][0]["text"][:160],
                }

            # Duplicate upload rejection
            with fixtures["pdf"].open("rb") as fh:
                dup = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id},
                    files={"file": ("dup.pdf", fh, "application/pdf")},
                )
            results["duplicate_status"] = dup.status_code
            assert dup.status_code == 409

            # Malformed PDF rejection
            with fixtures["bad_pdf"].open("rb") as fh:
                bad = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id},
                    files={"file": ("malformed.pdf", fh, "application/pdf")},
                )
            results["malformed_pdf_status"] = bad.status_code
            assert bad.status_code == 400

            # Reprocess TXT source
            reproc = client.post(
                f"/api/v1/sources/{source_ids['txt']}/reprocess",
                json={"priority": 3, "confirm_replace": True},
            )
            assert reproc.status_code == 202
            for _ in range(100):
                jr = client.get(f"/api/v1/jobs/{reproc.json()['id']}").json()
                if jr["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    results["reprocess_status"] = jr["status"]
                    assert jr["status"] == "COMPLETED"
                    break
                time.sleep(0.1)

            # Storage telemetry & clean deletion of test KB
            results["storage_before_cleanup"] = client.get("/api/v1/system/storage").json()
            assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204
            results["kb_deleted"] = True
            results["peak_process_tree_rss_mb"] = peak_rss_mb

    finally:
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for child in children:
                with contextlib.suppress(psutil.Error):
                    child.terminate()
            parent.terminate()
            _, alive = psutil.wait_procs([*children, parent], timeout=5.0)
            for p in alive:
                with contextlib.suppress(psutil.Error):
                    p.kill()
        except psutil.Error:
            proc.terminate()
        log_fp.close()
        with contextlib.suppress(OSError):
            log_path.unlink(missing_ok=True)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
