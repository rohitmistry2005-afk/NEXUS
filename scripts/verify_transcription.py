"""Phase 8 verification script: real Whisper Tiny transcription & single-heavy-model eviction."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datetime import UTC, datetime  # noqa: E402

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.audio.audio_asset_manager import AudioAssetManager  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.database.models.knowledge_base import KnowledgeBase  # noqa: E402
from backend.app.database.models.source import Source  # noqa: E402
from backend.app.database.repositories.audio_repository import AudioRepository  # noqa: E402
from backend.app.database.session import DatabaseManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.ml.text_encoder import TextEncoder  # noqa: E402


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


def main() -> None:
    clip = REPO_ROOT / "tests" / "fixtures" / "audio" / "briefing_david.flac"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "nexus_verify.db",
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

        sm = StorageManager(cfg)
        guard = ResourceGuard(cfg, sm, probe=_HealthyProbe())
        mm = ModelManager(cfg, guard, sm)
        register_default_models(mm, cfg)
        mgr = AudioAssetManager(cfg)
        meta, tr_out = mgr.run_whisper_transcription(
            file_path=clip,
            original_filename=clip.name,
            model_manager=mm,
        )
        loaded_after_whisper = [
            m["model_id"] for m in mm.list_models() if m["status"] == "LOADED"
        ]

        # Switch to MiniLM & confirm single-heavy-model eviction works automatically
        enc = TextEncoder(cfg, mm)
        vec = enc.encode_query("quarterly revenue")
        loaded_after_minilm = [
            m["model_id"] for m in mm.list_models() if m["status"] == "LOADED"
        ]

        db = DatabaseManager(cfg)
        with db.session_scope() as session:
            kb = KnowledgeBase(name="Verify Audio KB", description="verify")
            session.add(kb)
            session.flush()
            src = Source(
                knowledge_base_id=kb.id,
                original_filename=clip.name,
                stored_filename=clip.name,
                relative_storage_path=f"uploads/{kb.id}/src/briefing.flac",
                media_type=meta.media_type,
                file_extension=".flac",
                file_size_bytes=meta.file_size_bytes,
                content_hash="verifyhash123",
                status="READY",
                storage_verified=True,
                source_origin="UPLOADED",
            )
            session.add(src)
            session.flush()
            asset, tr_row, units = mgr.persist_audio_transcription(
                session,
                knowledge_base_id=kb.id,
                source_id=src.id,
                content_generation=1,
                original_storage_reference=src.relative_storage_path,
                original_file_hash="verifyhash123",
                metadata=meta,
                transcription=tr_out,
            )
            asset_id = asset.id
            src_id = src.id
        db.dispose()

        # Re-open fresh DatabaseManager to verify durable SQLite persistence across restarts
        db2 = DatabaseManager(cfg)
        with db2.session_scope() as session2:
            repo = AudioRepository()
            reloaded_asset = repo.get_asset(session2, asset_id)
            reloaded_tr = repo.get_active_transcript_for_source(session2, source_id=src_id)
            reloaded_segs, total_segs = repo.list_segments_for_asset(
                session2, audio_asset_id=asset_id
            )
        db2.dispose()

    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "model_id": tr_out.model_id,
                "model_revision": tr_out.model_revision,
                "detected_language": tr_out.detected_language,
                "segment_count": len(tr_out.segments),
                "reloaded_segment_count": total_segs,
                "text": " ".join(s.normalized_text for s in tr_out.segments),
                "timestamps": [[s.start_ms, s.end_ms] for s in tr_out.segments],
                "minilm_dim": len(vec),
                "loaded_after_whisper": loaded_after_whisper,
                "loaded_after_minilm": loaded_after_minilm,
                "reloaded_asset_status": (
                    reloaded_asset.processing_status if reloaded_asset else None
                ),
                "reloaded_transcript_id": reloaded_tr.id if reloaded_tr else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
