"""Phase 0 automated tests: configuration, path resolution, environment audit."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from backend.app.core.config import Settings, get_settings
from scripts import check_environment


def test_default_settings_safe_localhost(isolated_settings: Settings) -> None:
    assert isolated_settings.host == "127.0.0.1"
    assert isolated_settings.port == 8000
    assert isolated_settings.allow_model_downloads is False
    assert isolated_settings.default_model_device == "cpu"
    assert isolated_settings.max_heavy_workers == 1


def test_path_resolution_and_ml_cache_scoping(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    settings = Settings(project_root=tmp_path, _env_file=None)
    assert settings.resolved_storage_dir == (tmp_path / "storage").resolve()
    assert settings.resolved_database_path == (tmp_path / "storage/database/nexus.db").resolve()
    assert settings.resolved_hf_home == (tmp_path / "storage/models/huggingface").resolve()
    assert settings.resolved_torch_home == (tmp_path / "storage/models/torch").resolve()
    assert settings.sqlalchemy_database_url.startswith("sqlite:///")

    caches = settings.configure_process_ml_caches()
    assert caches["HF_HOME"] == str(settings.resolved_hf_home)
    assert caches["TORCH_HOME"] == str(settings.resolved_torch_home)


def test_environment_report_generation(tmp_path: Path) -> None:
    output_file = tmp_path / "reports" / "environment_baseline.json"
    report = check_environment.write_environment_report(output_file)
    assert output_file.exists()

    loaded = json.loads(output_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.0.0"
    assert loaded["python"]["version"] == report["python"]["version"]
    assert "ram" in loaded and "storage" in loaded
    assert loaded["storage"]["c_drive"]["available"] is True
    assert loaded["storage"]["project_drive"]["available"] is True
    # Ensure personal identifiers are not collected
    assert "username" not in loaded
    assert "hostname" not in loaded


def test_missing_optional_system_utilities(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    gpu = check_environment.get_gpu_report()
    git = check_environment.get_git_report(Path("."))
    assert gpu["available"] is False
    assert "not found" in gpu["reason"]
    assert git["installed"] is False

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1)

    monkeypatch.setattr(
        shutil, "which", lambda name: "nvidia-smi" if name == "nvidia-smi" else None
    )
    monkeypatch.setattr(subprocess, "run", raise_timeout)
    gpu_timeout = check_environment.get_gpu_report()
    assert gpu_timeout["available"] is False
    assert "TimeoutExpired" in gpu_timeout["reason"]


def test_dependency_files_and_singleton_settings_exist() -> None:
    root = Path(__file__).resolve().parents[2]
    assert (root / "requirements" / "core.txt").exists()
    assert (root / "requirements" / "dev.txt").exists()
    assert (root / "requirements" / "constraints.txt").exists()
    assert (root / "pyproject.toml").exists()
    s = get_settings()
    assert s.app_name == "NEXUS"
