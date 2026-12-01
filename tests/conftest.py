"""Shared pytest fixtures for NEXUS test suites."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from backend.app.core.config import Settings, clear_settings_cache


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    orig_hf = os.environ.get("HF_HOME")
    orig_torch = os.environ.get("TORCH_HOME")
    clear_settings_cache()
    yield
    clear_settings_cache()
    for key, val in (("HF_HOME", orig_hf), ("TORCH_HOME", orig_torch)):
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide an isolated Settings instance rooted in pytest tmp_path."""
    storage_dir = tmp_path / "storage"
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        env="testing",
        generation_provider="local",
        allow_external_generation=False,
        gemini_api_key=None,
        storage_dir=storage_dir,
        database_path=storage_dir / "database" / "nexus_test.db",
        uploads_dir=storage_dir / "uploads",
        processed_dir=storage_dir / "processed",
        model_cache_dir=storage_dir / "models",
        tokenizer_dir=storage_dir / "tokenizers",
        vectors_dir=storage_dir / "vectors" / "qdrant",
        backup_dir=storage_dir / "backups",
        tmp_dir=storage_dir / "tmp",
        log_dir=storage_dir / "logs",
        hf_home=storage_dir / "models" / "huggingface",
        torch_home=storage_dir / "models" / "torch",
    )
    settings.ensure_storage_directories()
    return settings
