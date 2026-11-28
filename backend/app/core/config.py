"""Application configuration management using Pydantic Settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized, validated configuration for NEXUS."""

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application metadata
    app_name: str = Field(default="NEXUS", min_length=1, max_length=64)
    app_version: str = Field(default="0.1.0", min_length=1, max_length=32)
    env: Literal["development", "testing", "production"] = "development"
    debug: bool = False

    # Network & API binding (localhost-only by default)
    host: str = Field(default="127.0.0.1", min_length=1, max_length=128)
    port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"]
    )

    # Project root & project-owned directories
    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT)
    storage_dir: Path = Field(default=Path("storage"))
    database_path: Path = Field(default=Path("storage/database/nexus.db"))
    uploads_dir: Path = Field(default=Path("storage/uploads"))
    processed_dir: Path = Field(default=Path("storage/processed"))
    model_cache_dir: Path = Field(default=Path("storage/models"))
    tmp_dir: Path = Field(default=Path("storage/tmp"))
    log_dir: Path = Field(default=Path("storage/logs"))

    # Project-scoped ML cache locations (for future phases; no automatic downloads)
    hf_home: Path = Field(
        default=Path("storage/models/huggingface"),
        validation_alias=AliasChoices("HF_HOME", "NEXUS_HF_HOME"),
    )
    torch_home: Path = Field(
        default=Path("storage/models/torch"),
        validation_alias=AliasChoices("TORCH_HOME", "NEXUS_TORCH_HOME"),
    )
    allow_model_downloads: bool = False
    default_model_device: Literal["cpu", "cuda"] = "cpu"
    max_active_models: int = Field(default=1, ge=1, le=4)
    model_idle_timeout_seconds: int = Field(default=300, ge=10, le=86400)

    # Resource protection thresholds
    c_drive_warn_free_gb: float = Field(default=20.0, gt=0.0)
    c_drive_block_free_gb: float = Field(default=18.0, gt=0.0)
    c_drive_critical_free_gb: float = Field(default=15.0, gt=0.0)
    project_storage_warn_gb: float = Field(default=8.0, gt=0.0)
    project_storage_max_gb: float = Field(default=10.0, gt=0.0)
    current_phase_budget_gb: float = Field(default=1.0, gt=0.0)
    ram_warn_percent: float = Field(default=80.0, gt=0.0, lt=100.0)
    ram_critical_percent: float = Field(default=90.0, gt=0.0, le=100.0)
    min_available_ram_gb: float = Field(default=2.0, gt=0.0)
    max_heavy_workers: int = Field(default=1, ge=1, le=4)
    resource_cache_ttl_seconds: float = Field(default=5.0, ge=0.0, le=300.0)

    # Storage & logging limits
    tmp_file_ttl_hours: int = Field(default=24, ge=1, le=720)
    max_log_storage_mb: int = Field(default=50, ge=1, le=1024)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Job processing limits
    default_job_timeout_seconds: int = Field(default=60, ge=1, le=3600)
    default_max_job_attempts: int = Field(default=3, ge=1, le=10)
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=100, le=60000)

    @field_validator("project_root", mode="after")
    @classmethod
    def _resolve_project_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured path relative to project_root when not absolute."""
        if path.is_absolute():
            return path.resolve()
        return (self.project_root / path).resolve()

    @property
    def resolved_storage_dir(self) -> Path:
        return self.resolve_path(self.storage_dir)

    @property
    def resolved_database_path(self) -> Path:
        return self.resolve_path(self.database_path)

    @property
    def resolved_uploads_dir(self) -> Path:
        return self.resolve_path(self.uploads_dir)

    @property
    def resolved_processed_dir(self) -> Path:
        return self.resolve_path(self.processed_dir)

    @property
    def resolved_model_cache_dir(self) -> Path:
        return self.resolve_path(self.model_cache_dir)

    @property
    def resolved_tmp_dir(self) -> Path:
        return self.resolve_path(self.tmp_dir)

    @property
    def resolved_log_dir(self) -> Path:
        return self.resolve_path(self.log_dir)

    @property
    def resolved_hf_home(self) -> Path:
        return self.resolve_path(self.hf_home)

    @property
    def resolved_torch_home(self) -> Path:
        return self.resolve_path(self.torch_home)

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return the SQLite SQLAlchemy URL using forward slashes."""
        db_path = self.resolved_database_path.as_posix()
        return f"sqlite:///{db_path}"

    def ensure_storage_directories(self) -> None:
        """Create all project-owned storage directories if missing."""
        for directory in (
            self.resolved_storage_dir,
            self.resolved_database_path.parent,
            self.resolved_uploads_dir,
            self.resolved_processed_dir,
            self.resolved_model_cache_dir,
            self.resolved_tmp_dir,
            self.resolved_log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def configure_process_ml_caches(self) -> dict[str, str]:
        """Set process-local Hugging Face / PyTorch cache paths without altering system env."""
        hf_path = str(self.resolved_hf_home)
        torch_path = str(self.resolved_torch_home)
        os.environ["HF_HOME"] = hf_path
        os.environ["TORCH_HOME"] = torch_path
        return {"HF_HOME": hf_path, "TORCH_HOME": torch_path}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (primarily for testing)."""
    get_settings.cache_clear()
