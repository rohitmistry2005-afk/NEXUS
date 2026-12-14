from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import yaml
from backend.app.core.config import Settings
from scripts.backup_nexus import create_backup
from scripts.restore_nexus import verify_and_restore

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_backup_and_restore_roundtrip_and_tamper_detection(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    db_file = isolated_settings.resolved_database_path
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("CREATE TABLE sample_items (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        conn.execute("INSERT INTO sample_items (name) VALUES ('nexus-v1')")
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(64) NOT NULL)")
        conn.execute("INSERT INTO alembic_version VALUES ('0019_security_hardening_schema')")
        conn.commit()
    finally:
        conn.close()

    vec_file = isolated_settings.resolved_vectors_dir / "collection_meta.json"
    vec_file.parent.mkdir(parents=True, exist_ok=True)
    vec_file.write_text('{"collection": "nexus_text_v1"}', encoding="utf-8")

    # Even if a dummy .env exists inside project_root, backup must NEVER include secrets
    (isolated_settings.project_root / ".env").write_text("GEMINI_API_KEY=secret", encoding="utf-8")

    backup_out = tmp_path / "bk_out"
    res = create_backup(settings=isolated_settings, output_dir=backup_out)
    assert res["status"] == "COMPLETED"
    assert res["vectors_included"] is True
    assert res["alembic_revision"] == "0019_security_hardening_schema"

    manifest = json.loads((backup_out / "manifest.json").read_text(encoding="utf-8"))
    assert "database/nexus.db" in manifest["files"]
    assert all(".env" not in rel for rel in manifest["files"])

    verify_res = verify_and_restore(backup_dir=backup_out, verify_only=True)
    assert verify_res["status"] == "VERIFIED"
    assert verify_res["restored"] is False

    restore_target = tmp_path / "restored_storage"
    restore_res = verify_and_restore(backup_dir=backup_out, target_dir=restore_target)
    assert restore_res["status"] == "RESTORED"
    assert (restore_target / "database" / "nexus.db").is_file()
    assert (restore_target / "vectors" / "qdrant" / "collection_meta.json").is_file()

    # Tampered artifact must fail SHA-256 verification cleanly
    (backup_out / "vectors" / "qdrant" / "collection_meta.json").write_text(
        '{"tampered": true}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="mismatch"):
        verify_and_restore(backup_dir=backup_out, verify_only=True)


def test_deployment_configs_exist_and_validate() -> None:
    expected_files = (
        PROJECT_ROOT / "Dockerfile.backend",
        PROJECT_ROOT / "Dockerfile.frontend",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / ".dockerignore",
        PROJECT_ROOT / "deploy" / "nginx.conf",
        PROJECT_ROOT / "scripts" / "run_prod.ps1",
    )
    for path in expected_files:
        assert path.is_file(), f"Missing deployment artifact: {path}"

    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "services" in compose
    assert "nexus-backend" in compose["services"]
    assert "nexus-frontend" in compose["services"]
    assert compose["services"]["nexus-backend"]["environment"]["NEXUS_MAX_ACTIVE_MODELS"] == "1"
    assert (
        compose["services"]["nexus-backend"]["environment"]["NEXUS_ALLOW_EXTERNAL_GENERATION"]
        == "false"
    )

    nginx_conf = (PROJECT_ROOT / "deploy" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_buffering off;" in nginx_conf
    assert "proxy_pass http://nexus-backend:8000/api/;" in nginx_conf
    assert "X-Content-Type-Options" in nginx_conf

    backend_df = (PROJECT_ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "USER nexus" in backend_df
    assert "alembic upgrade head" in backend_df
