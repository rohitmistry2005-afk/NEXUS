"""Phase 10 unit tests: FTS5 sanitization, RRF, reranking, dedup, & zero-ML lexical."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.session import DatabaseManager
from backend.app.retrieval.evidence_deduplicator import ModalityAwareDeduplicator
from backend.app.retrieval.hybrid_search import HybridSearchService
from backend.app.retrieval.lexical_search import LexicalSearchService, sanitize_fts5_query
from backend.app.retrieval.reranker import LightweightReranker
from backend.app.retrieval.rrf_fusion import reciprocal_rank_fusion


class _StaticProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=10.0,
            ram_used_percent=37.5,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def test_sanitize_fts5_query_handles_special_chars_operators_identifiers_and_empty() -> None:
    empty = sanitize_fts5_query("")
    assert empty.match_expression == ""
    assert empty.tokens == []

    punct = sanitize_fts5_query("??? --- !!! ::: () * \"\"")
    assert punct.match_expression == ""
    assert punct.tokens == []

    inj = sanitize_fts5_query('ERR-409 "DROP TABLE chunk_fts_v1" AND OR NOT NEAR (RTX-3050)')
    assert '"err"' in inj.match_expression
    assert '"409"' in inj.match_expression
    assert '"err 409"' in inj.match_expression
    assert '"rtx 3050"' in inj.match_expression
    assert "err-409" in inj.identifier_tokens
    assert "rtx-3050" in inj.identifier_tokens
    # Stopwords/operators like AND/OR/NOT/NEAR stay safely quoted or omitted, never bare syntax
    for tok in inj.match_expression.split(" OR "):
        assert tok.startswith('"') and tok.endswith('"')

    bounded = sanitize_fts5_query(" ".join(f"term{i}" for i in range(50)), max_terms=6)
    assert len(bounded.tokens) == 6


def test_reciprocal_rank_fusion_combines_channels_deterministically() -> None:
    dense = [
        {"chunk_id": "c_dense_only", "source_id": "s1", "score": 0.92, "qdrant_point_id": "qp1"},
        {
            "chunk_id": "c_both",
            "source_id": "s1",
            "score": 0.78,
            "qdrant_point_id": "qp2",
            "dense_score": 0.78,
        },
        {"chunk_id": "c_tail", "source_id": "s2", "score": 0.61, "qdrant_point_id": "qp3"},
    ]
    bm25 = [
        {
            "chunk_id": "c_bm25_only",
            "source_id": "s2",
            "bm25_score": 0.89,
            "model_version": "fts5-unicode61",
        },
        {
            "chunk_id": "c_both",
            "source_id": "s1",
            "bm25_score": 0.85,
            "model_version": "fts5-unicode61",
        },
    ]

    fused = reciprocal_rank_fusion(
        channels=[("dense", dense, 1.0), ("bm25", bm25, 1.0)],
        k=60,
        top_k=4,
    )
    assert len(fused) == 4
    # c_both appears at rank 2 in both dense and bm25 -> sum = 2/62 > 1/61
    assert fused[0]["chunk_id"] == "c_both"
    assert fused[0]["retrieval_mode"] == "hybrid"
    assert fused[0]["retrieval_channels"] == ["dense", "bm25"]
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["bm25_rank"] == 2
    assert fused[0]["qdrant_point_id"] == "qp2"
    assert abs(fused[0]["rrf_score"] - round(2.0 / 62.0, 8)) < 1e-8
    assert [row["rank"] for row in fused] == [1, 2, 3, 4]


def test_lightweight_reranker_boosts_exact_identifier_and_phrase_matches() -> None:
    reranker = LightweightReranker(rrf_k=60)
    candidates = [
        {
            "chunk_id": "c_generic",
            "source_id": "s1",
            "text": "General diagnostic status note about service errors during startup.",
            "heading_path": ["Diagnostics"],
            "rrf_score": 0.016,
            "retrieval_channels": ["dense"],
        },
        {
            "chunk_id": "c_exact",
            "source_id": "s1",
            "text": "Mitigation procedure for fault code ERR-409 on cluster node.",
            "heading_path": ["Fault Codes", "ERR-409"],
            "rrf_score": 0.0155,
            "retrieval_channels": ["dense", "bm25"],
        },
    ]
    out = reranker.rerank(query="What is the fix for ERR-409 fault code?", candidates=candidates)
    assert out[0]["chunk_id"] == "c_exact"
    assert out[0]["rank"] == 1
    assert out[0]["rerank_score"] > out[1]["rerank_score"]
    signals = out[0]["metadata"]["rerank_signals"]
    assert signals["identifier_score"] == 1.0
    assert signals["both_channels_bonus"] == 0.08


def test_modality_aware_deduplicator_preserves_cross_modal_and_suppresses_same_modality() -> None:
    dedup = ModalityAwareDeduplicator(text_overlap_threshold=0.82, temporal_overlap_ratio=0.65)
    shared_text = "Calibration error ERR-409 occurs when gimbal torque exceeds 4.5 Nm threshold."
    items = [
        {
            "chunk_id": "c1",
            "source_id": "src-vid",
            "modality": "video_transcript",
            "audio_asset_id": None,
            "video_asset_id": "va1",
            "audio_start_ms": 1000,
            "audio_end_ms": 5000,
            "chunk_content_hash": "h1",
            "text": shared_text,
        },
        # Duplicate chunk_id
        {
            "chunk_id": "c1",
            "source_id": "src-vid",
            "modality": "video_transcript",
            "video_asset_id": "va1",
            "audio_start_ms": 1000,
            "audio_end_ms": 5000,
            "chunk_content_hash": "h1",
            "text": shared_text,
        },
        # Near-duplicate same source & same modality overlapping temporal window
        {
            "chunk_id": "c2",
            "source_id": "src-vid",
            "modality": "video_transcript",
            "video_asset_id": "va1",
            "audio_start_ms": 1200,
            "audio_end_ms": 5100,
            "chunk_content_hash": "h2",
            "text": shared_text + " Check log immediately.",
        },
        # Cross-modal corroboration from video_ocr on the same source & timestamp -> MUST KEEP
        {
            "chunk_id": "c3",
            "source_id": "src-vid",
            "modality": "video_ocr",
            "video_asset_id": "va1",
            "video_timestamp_ms": 2000,
            "chunk_content_hash": "h3",
            "text": shared_text,
        },
    ]
    kept, dropped = dedup.deduplicate(items)
    assert dropped == 2
    assert [k["chunk_id"] for k in kept] == ["c1", "c3"]


def test_lexical_mode_executes_without_loading_neural_models(isolated_settings: Settings) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", isolated_settings.sqlalchemy_database_url)
    command.upgrade(cfg, "head")

    db = DatabaseManager(isolated_settings)
    probe = _StaticProbe()
    storage_mgr = StorageManager(isolated_settings)
    guard = ResourceGuard(isolated_settings, storage_mgr, probe=probe)
    model_mgr = ModelManager(isolated_settings, guard, storage_mgr)

    class _ForbiddenDenseRetriever:
        def search(self, **kwargs):  # pragma: no cover - must never run in lexical mode
            raise AssertionError("Dense retriever / MiniLM must not execute in lexical mode.")

    kb_id = str(uuid.uuid4())
    src_id = str(uuid.uuid4())
    chk_id = str(uuid.uuid4())
    with db.session_scope() as session:
        session.add(KnowledgeBase(id=kb_id, name="lex-only-kb", status="ACTIVE"))
        session.add(
            Source(
                id=src_id,
                knowledge_base_id=kb_id,
                original_filename="protocol.md",
                stored_filename="protocol.md",
                relative_storage_path="uploads/protocol.md",
                media_type="text/markdown",
                file_extension=".md",
                file_size_bytes=128,
                content_hash="abc123",
                status="READY",
                content_generation=1,
            )
        )
        session.flush()
        chk = Chunk(
            id=chk_id,
            source_id=src_id,
            knowledge_base_id=kb_id,
            sequence_index=0,
            text="Exact protocol token XQZ-9942 triggers thermal bypass valve B7.",
            token_count=12,
            tokenizer_identifier="test-tok",
            tokenizer_version="1.0",
            content_generation=1,
            chunking_strategy="fixed",
            chunking_version="1.0",
            normalized_start_offset=0,
            normalized_end_offset=64,
            content_hash="ch1",
            metadata_json={"extraction_method": "MARKDOWN_TEXT"},
        )
        session.add(chk)
        session.flush()
        LexicalRepository().upsert_source_chunks(
            session,
            source_id=src_id,
            knowledge_base_id=kb_id,
            content_generation=1,
            chunks=[chk],
        )

    lexical_svc = LexicalSearchService(settings=isolated_settings, db=db, resource_guard=guard)
    hybrid = HybridSearchService(
        settings=isolated_settings,
        db=db,
        dense_retriever=_ForbiddenDenseRetriever(),  # type: ignore[arg-type]
        lexical_retriever=lexical_svc,
        resource_guard=guard,
    )
    res = hybrid.search(
        query="XQZ-9942 thermal bypass",
        mode="lexical",
        knowledge_base_id=kb_id,
        require_kb_scope=True,
        top_k=5,
    )
    assert res["retrieval_mode"] == "lexical"
    assert res["total_results"] == 1
    assert res["results"][0]["chunk_id"] == chk_id
    assert res["results"][0]["retrieval_channels"] == ["bm25"]
    assert res["results"][0]["bm25_score"] > 0.0
    assert model_mgr.get_cache_accounting()["loaded_models"] == 0
    db.dispose()
