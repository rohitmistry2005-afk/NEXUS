"""Application configuration management using Pydantic Settings."""

from __future__ import annotations

import os
import shutil
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.app.core.exceptions import ConfigurationError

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
        default_factory=lambda: [
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
    allow_local_frontend_dev_origins: bool = True

    # Project root & project-owned directories
    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT)
    allow_external_storage_roots: bool = False
    storage_dir: Path = Field(default=Path("storage"))
    database_path: Path = Field(default=Path("storage/database/nexus.db"))
    uploads_dir: Path = Field(default=Path("storage/uploads"))
    processed_dir: Path = Field(default=Path("storage/processed"))
    model_cache_dir: Path = Field(default=Path("storage/models"))
    tokenizer_dir: Path = Field(default=Path("storage/tokenizers"))
    backup_dir: Path = Field(default=Path("storage/backups"))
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
    current_phase_budget_gb: float = Field(default=3.0, gt=0.0)
    enforce_phase_budget: bool = True
    ram_warn_percent: float = Field(default=80.0, gt=0.0, lt=100.0)
    ram_critical_percent: float = Field(default=90.0, gt=0.0, le=100.0)
    min_available_ram_gb: float = Field(default=2.0, gt=0.0)
    max_heavy_workers: int = Field(default=1, ge=1, le=4)
    resource_cache_ttl_seconds: float = Field(default=5.0, ge=0.0, le=300.0)

    # Storage & logging limits
    tmp_file_ttl_hours: int = Field(default=24, ge=1, le=720)
    max_log_storage_mb: int = Field(default=50, ge=1, le=1024)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Job processing & ingestion limits
    default_job_timeout_seconds: int = Field(default=60, ge=1, le=3600)
    document_ingestion_timeout_seconds: int = Field(default=300, ge=10, le=900)
    max_document_ingestion_timeout_seconds: int = Field(default=900, ge=30, le=3600)
    default_max_job_attempts: int = Field(default=3, ge=1, le=10)
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=100, le=60000)

    # Phase 3 document ingestion & chunking defaults
    max_cumulative_uploads_mb: int = Field(default=200, ge=1, le=10240)
    max_pdf_size_mb: int = Field(default=50, ge=1, le=512)
    max_docx_size_mb: int = Field(default=20, ge=1, le=256)
    max_text_size_mb: int = Field(default=5, ge=1, le=64)
    upload_buffer_bytes: int = Field(default=262144, ge=65536, le=1048576)
    max_pdf_pages: int = Field(default=200, ge=1, le=2000)
    max_extracted_text_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    max_content_units_per_source: int = Field(default=5000, ge=1, le=50000)
    max_chunks_per_source: int = Field(default=10000, ge=1, le=100000)
    chunk_target_tokens: int = Field(default=200, ge=32, le=1000)
    chunk_overlap_tokens: int = Field(default=30, ge=0, le=200)
    use_process_isolation_for_parsing: bool = False
    expected_tokenizer_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    expected_tokenizer_revision: str = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    expected_tokenizer_sha256: str = (
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
    )
    vectors_dir: Path = Path("storage/vectors/qdrant")
    qdrant_collection_name: str = "nexus_text_v1"
    qdrant_max_vectors_policy: int = Field(default=25000, ge=100, le=1000000)
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_model_revision: str = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    embedding_model_version: str = "all-MiniLM-L6-v2@c9745ed1d9f2"
    embedding_dimension: int = 384
    embedding_max_sequence_length: int = 256
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    embedding_torch_num_threads: int = Field(default=4, ge=1, le=16)
    embedding_default_chunk_limit_per_job: int = Field(default=1000, ge=1, le=100000)
    semantic_search_default_top_k: int = Field(default=5, ge=1, le=50)
    semantic_search_max_top_k: int = Field(default=50, ge=1, le=100)
    semantic_search_candidate_multiplier: int = Field(default=4, ge=1, le=10)
    retrieval_max_scan_candidates: int = Field(default=200, ge=10, le=1000)
    retrieval_timeout_seconds: float = Field(default=10.0, gt=0.5, le=120.0)
    inference_admission_timeout_seconds: float = Field(default=15.0, ge=0.0, le=120.0)
    reconciliation_default_dry_run: bool = True

    # Phase 5 generation & privacy settings (external API disabled by default)
    generation_enabled: bool = True
    generation_provider: Literal["local", "gemini"] = "local"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("NEXUS_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    allow_external_generation: bool = False
    generation_timeout_seconds: int = Field(default=60, ge=5, le=300)
    generation_max_retries: int = Field(default=2, ge=0, le=5)
    generation_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    generation_max_input_tokens: int = Field(default=8192, ge=512, le=32768)
    generation_max_concurrent_requests: int = Field(default=1, ge=1, le=4)
    generation_max_rpm: int = Field(default=5, ge=1, le=120)
    generation_max_rpd: int = Field(default=50, ge=1, le=5000)
    rag_initial_candidates: int = Field(default=20, ge=1, le=100)
    rag_default_evidence_chunks: int = Field(default=5, ge=1, le=20)
    rag_max_evidence_chunks: int = Field(default=10, ge=1, le=20)
    rag_max_context_chars: int = Field(default=20000, ge=500, le=100000)
    rag_max_conversation_turns: int = Field(default=6, ge=0, le=20)
    rag_max_citation_excerpt_chars: int = Field(default=800, ge=100, le=4000)
    rag_max_message_chars: int = Field(default=16000, ge=500, le=64000)
    rag_min_evidence_score: float = Field(default=0.25, ge=0.0, le=1.0)
    diagnostic_prompt_logging: bool = False

    # Phase 6 OCR, visual processing & CLIP settings (external image transmission disabled)
    vision_enabled: bool = True
    vision_device: Literal["cpu"] = "cpu"
    vision_torch_num_threads: int = Field(default=4, ge=1, le=16)
    max_image_upload_mb: int = Field(default=10, ge=1, le=25)
    max_decoded_pixels: int = Field(default=20_000_000, ge=100_000, le=50_000_000)
    visual_derivative_max_side: int = Field(default=768, ge=128, le=2048)
    visual_thumbnail_max_side: int = Field(default=256, ge=64, le=1024)
    ocr_enabled: bool = True
    ocr_engine: Literal["tesseract"] = "tesseract"
    ocr_language: str = "eng"
    tesseract_dir: Path = Path("storage/tools/tesseract")
    tesseract_executable_path: Path | None = None
    ocr_render_dpi: int = Field(default=175, ge=72, le=300)
    ocr_max_pages_per_job: int = Field(default=20, ge=1, le=200)
    ocr_concurrent_pages: int = Field(default=1, ge=1, le=2)
    ocr_page_timeout_seconds: int = Field(default=30, ge=5, le=120)
    ocr_job_timeout_seconds: int = Field(default=300, ge=30, le=900)
    clip_model_id: str = "openai/clip-vit-base-patch32"
    clip_model_name: str = "clip-vit-base-patch32"
    clip_model_revision: str = "c237dc49a33fc61debc9276459120b7eac67e7ef"
    clip_model_version: str = "clip-vit-base-patch32@c237dc49a33f"
    clip_embedding_dimension: int = 512
    clip_max_sequence_length: int = 77
    clip_batch_size: int = Field(default=2, ge=1, le=8)
    clip_min_batch_size: int = 1
    clip_min_similarity_score: float = Field(default=0.12, ge=-1.0, le=1.0)
    visual_search_default_top_k: int = Field(default=5, ge=1, le=20)
    visual_search_max_top_k: int = Field(default=20, ge=1, le=50)
    qdrant_visual_collection_name: str = "nexus_visual_v1"
    qdrant_max_visual_vectors_policy: int = Field(default=10000, ge=100, le=500000)
    pdf_visual_min_width: int = Field(default=96, ge=16, le=512)
    pdf_visual_min_height: int = Field(default=96, ge=16, le=512)
    pdf_max_visual_assets_per_source: int = Field(default=24, ge=1, le=200)
    # Phase 6.1 PDF page-render memory caps, vector diagrams & occurrence tracking
    pdf_render_max_pixels: int = Field(default=16_000_000, ge=250_000, le=50_000_000)
    pdf_render_max_rgb_bytes: int = Field(
        default=48 * 1024 * 1024, ge=1_000_000, le=150 * 1024 * 1024
    )
    pdf_render_min_dpi: int = Field(default=96, ge=72, le=175)
    pdf_vector_diagram_extraction_enabled: bool = True
    pdf_vector_diagram_max_per_page: int = Field(default=3, ge=0, le=10)
    pdf_vector_diagram_max_per_source: int = Field(default=16, ge=0, le=50)
    pdf_vector_diagram_min_width_pt: float = Field(default=90.0, ge=24.0, le=500.0)
    pdf_vector_diagram_min_height_pt: float = Field(default=70.0, ge=24.0, le=500.0)
    pdf_max_occurrences_per_asset: int = Field(default=100, ge=1, le=500)
    # Phase 7 structured data & table intelligence (external structured transmission disabled)
    structured_enabled: bool = True
    max_csv_size_mb: int = Field(default=15, ge=1, le=50)
    max_xlsx_size_mb: int = Field(default=15, ge=1, le=50)
    structured_max_sheets_per_workbook: int = Field(default=15, ge=1, le=50)
    structured_max_tables_per_source: int = Field(default=30, ge=1, le=100)
    structured_max_columns_per_table: int = Field(default=64, ge=2, le=200)
    structured_max_rows_per_table: int = Field(default=10_000, ge=10, le=50_000)
    structured_max_total_rows_per_source: int = Field(default=25_000, ge=10, le=100_000)
    structured_max_cell_chars: int = Field(default=1000, ge=64, le=8000)
    structured_max_scan_rows: int = Field(default=5000, ge=10, le=50_000)
    structured_xlsx_max_entries: int = Field(default=2000, ge=10, le=20_000)
    structured_xlsx_max_uncompressed_bytes: int = Field(default=100 * 1024 * 1024, ge=1024 * 1024)
    structured_xlsx_max_compression_ratio: float = Field(default=100.0, ge=5.0, le=1000.0)
    structured_max_tables_in_rag: int = Field(default=3, ge=1, le=10)
    structured_max_sample_rows_in_rag: int = Field(default=5, ge=1, le=20)
    structured_external_max_payload_bytes: int = Field(default=65_536, ge=1024, le=512_000)
    allow_external_structured_generation: bool = False
    structured_query_timeout_seconds: float = Field(default=10.0, ge=0.5, le=120.0)
    structured_query_batch_size: int = Field(default=500, ge=50, le=5000)
    structured_max_groups: int = Field(default=500, ge=10, le=5000)
    structured_max_distinct_values: int = Field(default=2000, ge=50, le=10_000)
    structured_max_materialized_rows: int = Field(default=10_000, ge=100, le=50_000)
    structured_estimated_bytes_per_row: int = Field(default=1024, ge=128, le=16_384)
    structured_decimal_precision_digits: int = Field(default=12, ge=4, le=28)
    # Phase 8 audio & Whisper Tiny speech recognition settings
    audio_enabled: bool = True
    audio_device: Literal["cpu"] = "cpu"
    audio_torch_num_threads: int = Field(default=4, ge=1, le=16)
    max_audio_upload_mb: int = Field(default=50, ge=1, le=100)
    max_audio_duration_seconds: int = Field(default=1800, ge=10, le=3600)
    max_audio_channels: int = Field(default=8, ge=1, le=16)
    max_audio_sample_rate: int = Field(default=192_000, ge=8000, le=384_000)
    audio_target_sample_rate: int = 16_000
    audio_target_channels: int = 1
    audio_decode_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    whisper_model_id: str = "openai/whisper-tiny"
    whisper_model_name: str = "whisper-tiny"
    whisper_model_revision: str = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
    whisper_model_version: str = "whisper-tiny@169d4a4341b3"
    whisper_batch_size: int = Field(default=1, ge=1, le=4)
    whisper_window_seconds: int = Field(default=30, ge=5, le=30)
    whisper_overlap_seconds: int = Field(default=2, ge=0, le=10)
    whisper_max_segments_per_source: int = Field(default=2000, ge=10, le=10_000)
    audio_search_default_top_k: int = Field(default=5, ge=1, le=20)
    audio_search_max_top_k: int = Field(default=20, ge=1, le=50)
    audio_min_similarity_score: float = Field(default=0.15, ge=-1.0, le=1.0)
    rag_max_audio_evidence: int = Field(default=5, ge=1, le=10)
    audio_external_max_payload_bytes: int = Field(default=32_768, ge=1024, le=262_144)
    allow_external_audio_transcript_generation: bool = False
    allow_external_raw_audio: bool = False
    multimodal_max_text_evidence: int = Field(default=5, ge=1, le=15)
    multimodal_max_visual_evidence: int = Field(default=3, ge=0, le=4)
    multimodal_hard_max_visual_evidence: int = Field(default=4, ge=1, le=4)
    multimodal_max_external_image_payload_mb: float = Field(default=2.0, gt=0.1, le=10.0)
    multimodal_external_max_payload_bytes: int = Field(
        default=2 * 1024 * 1024, ge=1024, le=10 * 1024 * 1024
    )
    multimodal_external_max_image_bytes: int = Field(
        default=2 * 1024 * 1024, ge=1024, le=10 * 1024 * 1024
    )
    allow_external_visual_generation: bool = False

    # Phase 9 Video Intelligence settings
    video_enabled: bool = True
    max_video_upload_mb: int = Field(default=100, ge=1, le=500)
    max_video_duration_seconds: int = Field(default=900, ge=5, le=1800)
    max_video_width: int = Field(default=1920, ge=64, le=3840)
    max_video_height: int = Field(default=1080, ge=64, le=2160)
    max_video_fps: float = Field(default=60.0, gt=0.0, le=120.0)
    video_decode_timeout_seconds: float = Field(default=180.0, gt=5.0, le=900.0)
    video_max_retained_frames: int = Field(default=120, ge=4, le=300)
    video_target_sampling_interval_seconds: float = Field(default=5.0, ge=0.5, le=60.0)
    video_max_ocr_frames: int = Field(default=60, ge=0, le=120)
    video_scene_diff_threshold: float = Field(default=0.14, ge=0.02, le=0.9)
    video_duplicate_hamming_threshold: int = Field(default=4, ge=0, le=16)
    video_temporal_association_window_ms: int = Field(default=5000, ge=500, le=30000)
    video_search_default_top_k: int = Field(default=5, ge=1, le=20)
    video_search_max_top_k: int = Field(default=20, ge=1, le=50)
    video_min_similarity_score: float = Field(default=0.15, ge=-1.0, le=1.0)
    video_rag_max_frame_evidence: int = Field(default=3, ge=0, le=4)
    video_rag_max_speech_evidence: int = Field(default=5, ge=0, le=10)
    video_rag_max_ocr_evidence: int = Field(default=5, ge=0, le=10)
    video_external_max_payload_bytes: int = Field(default=32_768, ge=1024, le=262_144)
    allow_external_video_generation: bool = False
    allow_external_raw_video: bool = False

    # Phase 10 Hybrid Retrieval settings
    hybrid_retrieval_enabled: bool = True
    hybrid_default_mode: Literal["hybrid", "dense", "lexical"] = "hybrid"
    rrf_k: int = Field(default=60, ge=1, le=500)
    hybrid_dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    hybrid_bm25_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    hybrid_candidate_multiplier: int = Field(default=3, ge=1, le=10)
    reranker_enabled: bool = True
    hybrid_dedup_text_overlap_threshold: float = Field(default=0.82, ge=0.1, le=1.0)
    hybrid_dedup_temporal_overlap_ratio: float = Field(default=0.65, ge=0.1, le=1.0)
    lexical_max_query_terms: int = Field(default=32, ge=1, le=128)

    # Phase 11 ML Classification & Intelligent Routing settings
    intelligent_routing_enabled: bool = True
    routing_confidence_threshold: float = Field(default=0.55, ge=0.05, le=0.99)
    routing_resource_fallback_enabled: bool = True

    # Phase 12 Knowledge Graph Engine settings
    knowledge_graph_enabled: bool = True
    kg_max_hops: int = Field(default=2, ge=1, le=3)
    kg_max_nodes_per_query: int = Field(default=50, ge=5, le=250)
    kg_max_edges_per_query: int = Field(default=100, ge=5, le=500)
    kg_max_relations_per_chunk: int = Field(default=25, ge=1, le=100)

    # Phase 13 Multimodal Reasoning & Evidence Verification settings
    multimodal_reasoning_enabled: bool = True
    cross_modal_max_subqueries: int = Field(default=4, ge=1, le=8)
    conflict_detection_enabled: bool = True
    numerical_comparison_tolerance: Decimal = Field(
        default=Decimal("0.0001"), ge=Decimal("0"), le=Decimal("1")
    )

    # Phase 14 Unified Experiments & Benchmarking settings
    experiments_enabled: bool = True
    experiment_default_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    experiment_quality_regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)
    experiment_latency_regression_pct: float = Field(default=25.0, ge=0.0, le=500.0)

    # Phase 16 Full-Stack Security & Rate Limiting settings (backward-compatible dev defaults)
    auth_enabled: bool = False
    auth_api_keys: list[str] = Field(default_factory=list)
    rate_limit_enabled: bool = False
    rate_limit_read_per_minute: int = Field(default=120, ge=1, le=10000)
    rate_limit_heavy_per_minute: int = Field(default=30, ge=1, le=2000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    security_headers_enabled: bool = True
    strict_upload_filename_validation: bool = False

    def get_gemini_api_key(self) -> str | None:
        if self.gemini_api_key is None:
            return None
        if isinstance(self.gemini_api_key, str):
            val = self.gemini_api_key.strip()
            return val or None
        val = self.gemini_api_key.get_secret_value().strip()
        return val or None

    docx_max_entries: int = Field(default=2000, ge=10, le=20000)
    docx_max_uncompressed_bytes: int = Field(default=100 * 1024 * 1024, ge=1024 * 1024)
    docx_max_entry_bytes: int = Field(default=25 * 1024 * 1024, ge=1024 * 1024)
    docx_max_compression_ratio: float = Field(default=100.0, ge=5.0, le=1000.0)

    @field_validator("project_root", mode="after")
    @classmethod
    def _resolve_project_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def _validate_managed_storage_roots(self) -> Settings:
        if not self.allow_external_storage_roots:
            root = self.project_root.resolve()
            for label, target in (
                ("storage_dir", self.resolved_storage_dir),
                ("database_path", self.resolved_database_path),
                ("uploads_dir", self.resolved_uploads_dir),
                ("processed_dir", self.resolved_processed_dir),
                ("model_cache_dir", self.resolved_model_cache_dir),
                ("tokenizer_dir", self.resolved_tokenizer_dir),
                ("vectors_dir", self.resolved_vectors_dir),
                ("backup_dir", self.resolved_backup_dir),
                ("tmp_dir", self.resolved_tmp_dir),
                ("log_dir", self.resolved_log_dir),
                ("hf_home", self.resolved_hf_home),
                ("torch_home", self.resolved_torch_home),
            ):
                if not target.is_relative_to(root):
                    raise ConfigurationError(
                        f"Managed storage path '{label}' escapes approved NEXUS project root.",
                        details={"setting": label},
                    )
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ConfigurationError(
                "chunk_overlap_tokens must be strictly less than chunk_target_tokens."
            )
        if self.auth_enabled and any(o.strip() == "*" for o in self.cors_origins):
            raise ConfigurationError(
                "Wildcard CORS origins ('*') are prohibited when authentication is enabled."
            )
        return self

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured path relative to project_root when not absolute."""
        if path.is_absolute():
            return path.resolve()
        return (self.project_root / path).resolve()

    @property
    def resolved_cors_origins(self) -> list[str]:
        origins = list(self.cors_origins)
        if self.allow_local_frontend_dev_origins and self.env in {"development", "testing"}:
            for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
                if origin not in origins:
                    origins.append(origin)
        return origins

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
    def resolved_tokenizer_dir(self) -> Path:
        return self.resolve_path(self.tokenizer_dir)

    @property
    def resolved_vectors_dir(self) -> Path:
        return self.resolve_path(self.vectors_dir)

    @property
    def resolved_backup_dir(self) -> Path:
        return self.resolve_path(self.backup_dir)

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
    def resolved_tesseract_dir(self) -> Path:
        return self.resolve_path(self.tesseract_dir)

    @property
    def resolved_tesseract_executable(self) -> Path:
        if self.tesseract_executable_path is not None:
            return self.resolve_path(self.tesseract_executable_path)
        managed = self.resolved_tesseract_dir / "tesseract.exe"
        if managed.is_file():
            return managed
        program_files = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if program_files.is_file():
            return program_files
        which_path = shutil.which("tesseract")
        if which_path:
            return Path(which_path).resolve()
        return managed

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
            self.resolved_processed_dir / "visual",
            self.resolved_processed_dir / "visual" / "derivatives",
            self.resolved_processed_dir / "visual" / "thumbnails",
            self.resolved_processed_dir / "audio",
            self.resolved_processed_dir / "video",
            self.resolved_processed_dir / "video" / "frames",
            self.resolved_processed_dir / "video" / "thumbnails",
            self.resolved_model_cache_dir,
            self.resolved_model_cache_dir / "vision",
            self.resolved_model_cache_dir / "audio",
            self.resolved_tokenizer_dir,
            self.resolved_vectors_dir,
            self.resolved_backup_dir,
            self.resolved_tmp_dir,
            self.resolved_tmp_dir / "uploads",
            self.resolved_tmp_dir / "ingestion",
            self.resolved_tmp_dir / "ocr",
            self.resolved_tmp_dir / "vision",
            self.resolved_tmp_dir / "audio",
            self.resolved_tmp_dir / "video",
            self.resolved_tmp_dir / "model_downloads",
            self.resolved_log_dir,
            self.resolved_tesseract_dir,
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
