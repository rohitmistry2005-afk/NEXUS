"""Phase 9 real retrieval evaluation: Precision@1, Recall@3, MRR, nDCG@5 & isolation."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
import numpy as np  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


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


def _wait_job(client: TestClient, jid: str) -> dict:
    dl = time.monotonic() + 180.0
    while time.monotonic() < dl:
        r = client.get(f"/api/v1/jobs/{jid}").json()
        if r["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return r
        time.sleep(0.05)
    raise TimeoutError(jid)


def _slide(lines: list[str], *, bg: tuple[int, int, int], right: bool) -> Image.Image:
    im = Image.new("RGB", (640, 360), color=(250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([420 if right else 25, 30, 610 if right else 185, 330], fill=bg)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    for i, ln in enumerate(lines):
        d.text((40, 95 + i * 55), ln, fill=(10, 10, 10), font=font)
    return im


def _make_video(
    out_path: Path, spoken_flac: Path, slide_a: Image.Image, slide_b: Image.Image
) -> None:
    res_in = av.AudioResampler(format="flt", layout="mono", rate=16000)
    parts = []
    with av.open(str(spoken_flac), mode="r") as ain:
        for fr in ain.decode(audio=0):
            for rf in res_in.resample(fr):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    parts.append(arr)
    samples = np.concatenate(parts)
    fps = 5
    total_v = max(10, int(round((len(samples) / 16000.0) * fps)))
    with av.open(str(out_path), mode="w", format="mp4") as out:
        vst = out.add_stream("libx264", rate=fps)
        vst.width = 640
        vst.height = 360
        vst.pix_fmt = "yuv420p"
        ast = out.add_stream("aac", rate=16000, layout="mono")
        ast.time_base = Fraction(1, 16000)
        res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for idx in range(total_v):
            vf = av.VideoFrame.from_image(slide_a if idx < (total_v // 2) else slide_b)
            vf.pts = idx
            for pkt in vst.encode(vf):
                out.mux(pkt)
        for pkt in vst.encode(None):
            out.mux(pkt)
        apts = 0
        for off in range(0, len(samples), 1024):
            af = av.AudioFrame.from_ndarray(
                samples[off : off + 1024].reshape(1, -1), format="flt", layout="mono"
            )
            af.sample_rate = 16000
            for rf in res_out.resample(af):
                rf.pts = apts
                apts += rf.samples
                for pkt in ast.encode(rf):
                    out.mux(pkt)
        for rf in res_out.resample(None):
            rf.pts = apts
            apts += rf.samples
            for pkt in ast.encode(rf):
                out.mux(pkt)
        for pkt in ast.encode(None):
            out.mux(pkt)


def main() -> None:
    fixtures = REPO_ROOT / "tests" / "fixtures" / "audio"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "eval_vret.db",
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
        ac = Config(str(REPO_ROOT / "alembic.ini"))
        ac.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(ac, "head")

        v1 = tmp / "finance_video.mp4"
        v2 = tmp / "security_video.mp4"
        s1a = _slide(["QUARTERLY FINANCIAL CHART", "REVENUE LEDGER"], bg=(30, 80, 190), right=False)
        s1b = _slide(["CLOUD ADOPTION METRICS", "ANNUAL REPORT"], bg=(25, 130, 90), right=True)
        s2a = _slide(
            ["CONSENT GATEWAY FIREWALL", "ZERO TRUST TOKEN"], bg=(180, 40, 40), right=False
        )
        s2b = _slide(["RAW AUDIO QUARANTINE", "ENCRYPTED STORE"], bg=(120, 40, 150), right=True)
        _make_video(v1, fixtures / "briefing_david.flac", s1a, s1b)
        _make_video(v2, fixtures / "security_zira.flac", s2a, s2b)

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb1 = client.post(
                "/api/v1/knowledge-bases", json={"name": "Video Eval KB1"}
            ).json()["id"]
            kb2 = client.post(
                "/api/v1/knowledge-bases", json={"name": "Video Eval KB2"}
            ).json()["id"]

            id_map = {}
            for name, path in [("finance_video.mp4", v1), ("security_video.mp4", v2)]:
                sid = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb1},
                    files={"file": (name, path.read_bytes(), "video/mp4")},
                ).json()["source_id"]
                ing_id = client.post(f"/api/v1/sources/{sid}/ingest").json()["id"]
                assert _wait_job(client, ing_id)["status"] == "COMPLETED"
                emb_id = client.post(f"/api/v1/sources/{sid}/embed").json()["job_id"]
                assert _wait_job(client, emb_id)["status"] == "COMPLETED"
                vis_id = client.post(f"/api/v1/sources/{sid}/visual-index").json()["job_id"]
                assert _wait_job(client, vis_id)["status"] == "COMPLETED"
                id_map[name] = sid

            queries = [
                ("quarterly revenue enterprise cloud", "transcript", "finance_video.mp4"),
                ("explicit user consent raw audio", "transcript", "security_video.mp4"),
                ("QUARTERLY FINANCIAL CHART", "ocr", "finance_video.mp4"),
                ("CLOUD ADOPTION METRICS", "ocr", "finance_video.mp4"),
                ("CONSENT GATEWAY FIREWALL", "ocr", "security_video.mp4"),
                ("RAW AUDIO QUARANTINE", "ocr", "security_video.mp4"),
                ("blue rectangle financial chart", "frame", "finance_video.mp4"),
                ("red firewall box", "frame", "security_video.mp4"),
            ]
            p1_hits = 0
            r3_hits = 0
            mrrs = []
            ndcgs = []
            for q_txt, mod, expected_fn in queries:
                exp_sid = id_map[expected_fn]
                res = client.post(
                    "/api/v1/search/video",
                    json={
                        "query": q_txt,
                        "knowledge_base_id": kb1,
                        "modalities": [mod],
                        "top_k": 5,
                        "require_kb_scope": True,
                    },
                ).json()
                hits = res["results"]
                first_rel = None
                for idx, h in enumerate(hits, start=1):
                    if h["source_id"] == exp_sid:
                        first_rel = idx
                        break
                if first_rel == 1:
                    p1_hits += 1
                if first_rel is not None and first_rel <= 3:
                    r3_hits += 1
                mrrs.append(1.0 / first_rel if first_rel else 0.0)
                ndcgs.append(1.0 / math.log2(first_rel + 1) if first_rel else 0.0)

            cross_kb = client.post(
                "/api/v1/search/video",
                json={
                    "query": "quarterly revenue",
                    "knowledge_base_id": kb2,
                    "require_kb_scope": True,
                },
            ).json()
            del_res = client.delete(f"/api/v1/sources/{id_map['finance_video.mp4']}")
            assert del_res.status_code == 204
            post_del = client.post(
                "/api/v1/search/video",
                json={
                    "query": "QUARTERLY FINANCIAL CHART",
                    "knowledge_base_id": kb1,
                    "source_ids": None,
                    "require_kb_scope": True,
                },
            ).json()
            leaked_deleted = sum(
                1 for h in post_del["results"] if h["source_id"] == id_map["finance_video.mp4"]
            )

            n = len(queries)
            print(
                json.dumps(
                    {
                        "status": "EVALUATED",
                        "queries_evaluated": n,
                        "precision_at_1": round(p1_hits / n, 4),
                        "recall_at_3": round(r3_hits / n, 4),
                        "mrr": round(sum(mrrs) / n, 4),
                        "ndcg_at_5": round(sum(ndcgs) / n, 4),
                        "cross_kb_leakage": cross_kb["total_results"],
                        "stale_post_delete_leakage": leaked_deleted,
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
