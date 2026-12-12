"""Phase 11 unit tests: ML intent classifier, complexity, overrides, fallback, & pressure."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.session import DatabaseManager
from backend.app.routing.complexity_estimator import ComplexityEstimator
from backend.app.routing.contracts import QueryComplexity, QueryIntent, RetrievalStrategy
from backend.app.routing.intent_classifier import IntentClassifier
from backend.app.routing.query_router import IntelligentQueryRouter


class _StaticProbe:
    def __init__(self, *, ram_pct: float = 42.0, ram_avail_gb: float = 9.0) -> None:
        self._ram_pct = ram_pct
        self._ram_avail_gb = ram_avail_gb

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=15.0,
            ram_total_gb=16.0,
            ram_available_gb=self._ram_avail_gb,
            ram_used_percent=self._ram_pct,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def test_intent_classifier_all_classes_verified_artifact_and_sub_10ms_latency() -> None:
    clf = IntentClassifier()
    clf.ensure_loaded()
    assert clf.artifact_path.exists()
    assert clf.artifact_path.stat().st_size < 5 * 1024 * 1024
    assert len(clf.artifact_sha256) == 64

    cases = [
        ("What is the default chunk overlap token setting?", QueryIntent.FACTUAL_LOOKUP),
        ("Search fault identifier NX-7782-ALPHA in runbooks", QueryIntent.EXACT_IDENTIFIER),
        ("Compute average monthly revenue per warehouse CSV", QueryIntent.NUMERICAL_ANALYTICS),
        ("Find uploaded PNG diagram showing red flow boxes", QueryIntent.VISUAL_SEARCH),
        ("What did the speaker say at 00:01:40 in WAV audio?", QueryIntent.AUDIO_TEMPORAL),
        ("Show video keyframes from MP4 screen at 00:19", QueryIntent.VIDEO_TEMPORAL),
        (
            "Compare trade-offs between dense HNSW versus BM25 lexical search",
            QueryIntent.COMPARATIVE_SYNTHESIS,
        ),
        (
            "Explain why Safetensors verification protects local model startup",
            QueryIntent.GENERAL_SEMANTIC,
        ),
    ]
    # Warm first call, then assert every subsequent classification runs < 10 ms
    clf.predict("warmup query")
    for query, expected_intent in cases:
        pred = clf.predict(query)
        assert pred.intent == expected_intent, (query, pred.intent, pred.confidence)
        assert pred.confidence >= 0.65
        assert pred.latency_ms < 10.0


def test_complexity_estimator_tiers_and_budgets() -> None:
    clf = IntentClassifier()
    est = ComplexityEstimator()

    p_low = clf.predict("NX-4091 error")
    comp_low, top_low, mult_low = est.estimate(
        intent=p_low.intent,
        features=p_low.features,
        secondary_intents=p_low.secondary_intents,
        base_top_k=5,
        default_multiplier=3,
    )
    assert comp_low == QueryComplexity.LOW
    assert top_low <= 5
    assert mult_low == 2

    p_med = clf.predict("Calculate the average monthly budget across all table rows")
    comp_med, top_med, mult_med = est.estimate(
        intent=p_med.intent,
        features=p_med.features,
        secondary_intents=p_med.secondary_intents,
        base_top_k=5,
        default_multiplier=3,
    )
    assert comp_med == QueryComplexity.MEDIUM
    assert top_med >= 5
    assert mult_med >= 3

    p_high = clf.predict(
        "Compare the Q3 budget spreadsheet totals against both the speaker audio briefing "
        "and the architectural diagram, then summarize trade-offs."
    )
    comp_high, top_high, mult_high = est.estimate(
        intent=p_high.intent,
        features=p_high.features,
        secondary_intents=p_high.secondary_intents,
        base_top_k=5,
        default_multiplier=3,
    )
    assert comp_high == QueryComplexity.HIGH
    assert top_high >= 8
    assert mult_high >= 4


def test_low_confidence_fallback_and_explicit_override(isolated_settings: Settings) -> None:
    strict_cfg = isolated_settings.model_copy(update={"routing_confidence_threshold": 0.9999})
    router = IntelligentQueryRouter(settings=strict_cfg)

    dec_fb = router.route(query="Tell me something general about the workspace system")
    assert dec_fb.low_confidence_fallback is True
    assert dec_fb.fallback_reason is not None
    assert dec_fb.chosen_strategy == RetrievalStrategy.HYBRID
    assert dec_fb.effective_retrieval_mode == "hybrid"

    dec_ov = router.route(
        query="Compare dense HNSW vs BM25 lexical search",
        explicit_retrieval_mode="lexical",
    )
    assert dec_ov.override_applied is True
    assert dec_ov.override_mode == "lexical"
    assert dec_ov.effective_retrieval_mode == "lexical"
    assert dec_ov.chosen_strategy == RetrievalStrategy.LEXICAL_ONLY
    assert dec_ov.activate_visual is False
    assert dec_ov.predicted_intent == QueryIntent.COMPARATIVE_SYNTHESIS


def test_resource_guard_pressure_triggers_safe_lexical_degradation(
    isolated_settings: Settings,
) -> None:
    storage_mgr = StorageManager(isolated_settings)
    pressured_guard = ResourceGuard(
        isolated_settings, storage_mgr, probe=_StaticProbe(ram_pct=91.5, ram_avail_gb=1.1)
    )
    router = IntelligentQueryRouter(settings=isolated_settings, resource_guard=pressured_guard)

    dec = router.route(
        query="Show all visual diagrams explaining the RRF architecture and audio timestamps"
    )
    assert dec.resource_degraded is True
    assert dec.degradation_reason is not None
    assert "RAM_" in dec.degradation_reason
    assert dec.chosen_strategy == RetrievalStrategy.LEXICAL_ONLY
    assert dec.effective_retrieval_mode == "lexical"
    assert dec.activate_visual is False
    assert dec.activate_audio is False
    assert dec.activate_video is False
    assert dec.recommended_top_k <= 3
    assert dec.recommended_candidate_multiplier == 1


def test_kb_inventory_short_circuit_skips_missing_modalities(isolated_settings: Settings) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", isolated_settings.sqlalchemy_database_url)
    command.upgrade(cfg, "head")

    db = DatabaseManager(isolated_settings)
    kb_id = str(uuid.uuid4())
    src_id = str(uuid.uuid4())
    with db.session_scope() as session:
        session.add(KnowledgeBase(id=kb_id, name="text-only-kb", status="ACTIVE"))
        session.add(
            Source(
                id=src_id,
                knowledge_base_id=kb_id,
                original_filename="notes.md",
                stored_filename="notes.md",
                relative_storage_path="uploads/notes.md",
                media_type="text/markdown",
                file_extension=".md",
                file_size_bytes=100,
                content_hash="h1",
                status="READY",
                content_generation=1,
            )
        )
        session.flush()
        session.add(
            Chunk(
                id=str(uuid.uuid4()),
                source_id=src_id,
                knowledge_base_id=kb_id,
                sequence_index=0,
                text="Architecture description note.",
                token_count=4,
                tokenizer_identifier="test",
                tokenizer_version="1.0",
                content_generation=1,
                chunking_strategy="fixed",
                chunking_version="1.0",
                normalized_start_offset=0,
                normalized_end_offset=30,
                content_hash="ch1",
            )
        )

    router = IntelligentQueryRouter(settings=isolated_settings, db=db)
    dec = router.route(
        query="Find the diagram image showing the blue network blueprint",
        knowledge_base_id=kb_id,
    )
    assert dec.predicted_intent == QueryIntent.VISUAL_SEARCH
    assert dec.inventory_adjusted is True
    assert dec.inventory_adjustment_reason == "kb_has_no_visual_assets"
    assert dec.activate_visual is False
    assert dec.chosen_strategy == RetrievalStrategy.HYBRID
    db.dispose()
