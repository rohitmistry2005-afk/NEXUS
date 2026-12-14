"""Phase 13 unit tests: decomposition, cross-modal correlation, Decimal verification & schema."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.session import DatabaseManager
from backend.app.reasoning.cross_modal_correlator import (
    CrossModalCorrelator,
    NormalizedEvidenceItem,
)
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier
from backend.app.reasoning.multimodal_contracts import (
    ConflictType,
    CrossModalVerificationReport,
    VerificationStatus,
)
from backend.app.reasoning.multimodal_synthesizer import MultimodalSynthesizer
from backend.app.reasoning.query_decomposer import QueryDecomposer
from backend.app.routing.contracts import KBInventorySnapshot
from sqlalchemy import inspect


class _StaticProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.5,
            ram_used_percent=40.6,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _full_inventory(
    *, audio: bool = True, video: bool = True, visual: bool = True
) -> KBInventorySnapshot:
    return KBInventorySnapshot(
        knowledge_base_id="kb-unit",
        has_text_chunks=True,
        text_chunk_count=10,
        has_tables=True,
        table_count=2,
        has_visuals=visual,
        visual_count=2 if visual else 0,
        has_audio=audio,
        audio_count=1 if audio else 0,
        has_video=video,
        video_count=1 if video else 0,
    )


def test_query_decomposer_bounds_and_inventory_awareness() -> None:
    settings = Settings(cross_modal_max_subqueries=3)
    decomposer = QueryDecomposer(settings)

    simple = decomposer.decompose(query="What is the API timeout?", inventory=_full_inventory())
    assert not simple.is_cross_modal
    assert not simple.requires_verification
    assert len(simple.sub_queries) == 1

    plan = decomposer.decompose(
        query=(
            "Compare the spreadsheet budget with the PDF specification, "
            "the diagram OCR slide, the audio recording, and the video clip."
        ),
        inventory=_full_inventory(audio=False, video=False, visual=True),
    )
    assert plan.is_cross_modal is True
    assert plan.requires_verification is True
    assert len(plan.sub_queries) <= 3
    assert set(plan.missing_modalities) == {"audio", "video"}
    assert all(s.target_modality not in {"audio", "video"} for s in plan.sub_queries)


def test_correlator_entity_metric_and_temporal_alignment() -> None:
    correlator = CrossModalCorrelator(temporal_window_ms=4000)
    items = [
        NormalizedEvidenceItem(
            evidence_id="E1",
            source_id="src-doc",
            source_filename="spec.md",
            modality="document",
            text="Project Atlas uses gateway ERR-409 fallback at 94.5% availability.",
            entity_keys={"project:project atlas", "identifier:err-409"},
            identifier_tokens={"err-409", "94.5%"},
        ),
        NormalizedEvidenceItem(
            evidence_id="S1",
            source_id="src-vid",
            source_filename="demo.mp4",
            modality="video_transcript",
            text="Speaker explains Project Atlas gateway recovery ERR-409.",
            entity_keys={"project:project atlas", "identifier:err-409"},
            identifier_tokens={"err-409"},
            start_ms=10000,
            end_ms=15000,
        ),
        NormalizedEvidenceItem(
            evidence_id="O1",
            source_id="src-vid",
            source_filename="demo.mp4",
            modality="video_ocr",
            text="Slide: Recovery Metrics",
            entity_keys=set(),
            identifier_tokens=set(),
            start_ms=12000,
            end_ms=13000,
        ),
    ]
    links = correlator.find_links(items)
    types = {lnk.link_type for lnk in links}
    assert "entity" in types
    assert "metric" in types
    assert "temporal" in types


def test_verifier_exact_decimal_corroboration_and_tolerance() -> None:
    settings = Settings(numerical_comparison_tolerance=Decimal("0.0001"))
    verifier = CrossModalEvidenceVerifier(settings=settings)
    decomposer = QueryDecomposer(settings)
    plan = decomposer.decompose(
        query="Verify the spreadsheet uptime matches the PDF report.",
        inventory=_full_inventory(audio=False, video=False, visual=False),
    )

    items = [
        NormalizedEvidenceItem(
            evidence_id="E1",
            source_id="src-pdf",
            source_filename="report.pdf",
            modality="document",
            text="Project Atlas latency was 120.00000 ms and uptime reached 99.5%.",
            entity_keys={"project:project atlas"},
        ),
        NormalizedEvidenceItem(
            evidence_id="T1",
            source_id="src-csv",
            source_filename="metrics.csv",
            modality="table",
            text="Structured table metrics.csv exact metrics latency=120.00005 uptime=99.5",
            entity_keys={"project:project atlas"},
            raw={
                "computed_summary": {"exact_metrics": {"latency": "120.00005", "uptime": "99.5"}},
                "query_plan": {},
            },
        ),
    ]
    report = verifier.verify(plan=plan, items=items)
    assert report.status == VerificationStatus.CORROBORATED
    assert report.conflicts == []
    assert report.loaded_neural_models == 0
    assert any(c.agreed_value in {"120.00000ms", "99.5%"} for c in report.corroborated_claims)


def test_verifier_detects_numerical_factual_and_temporal_conflicts() -> None:
    settings = Settings(numerical_comparison_tolerance=Decimal("0.0001"))
    verifier = CrossModalEvidenceVerifier(settings=settings)
    decomposer = QueryDecomposer(settings)
    plan = decomposer.decompose(
        query="Verify whether the CSV spreadsheet and video slide support the PDF report.",
        inventory=_full_inventory(audio=False, video=True, visual=False),
    )

    items = [
        NormalizedEvidenceItem(
            evidence_id="E1",
            source_id="src-doc",
            source_filename="spec.pdf",
            modality="document",
            text=(
                "Project Atlas error rate is 2.5%. "
                "Project Atlas audit status is active. "
                "Project Atlas launch occurred on 2025-03-01."
            ),
            entity_keys={"project:project atlas"},
        ),
        NormalizedEvidenceItem(
            evidence_id="T1",
            source_id="src-csv",
            source_filename="metrics.csv",
            modality="table",
            text="Project Atlas error_rate=14.8",
            entity_keys={"project:project atlas"},
            raw={"computed_summary": {"exact_metrics": {"error rate": "14.8"}}, "query_plan": {}},
        ),
        NormalizedEvidenceItem(
            evidence_id="O1",
            source_id="src-vid",
            source_filename="briefing.mp4",
            modality="video_ocr",
            text=(
                "Project Atlas status is disabled. "
                "Project Atlas launch date 2025-04-15."
            ),
            entity_keys={"project:project atlas"},
            start_ms=4000,
            end_ms=6000,
        ),
    ]
    report = verifier.verify(plan=plan, items=items)
    assert report.status == VerificationStatus.CONFLICTING
    ctypes = {c.conflict_type for c in report.conflicts}
    assert ConflictType.NUMERICAL_MISMATCH in ctypes
    assert ConflictType.FACTUAL_CONFLICT in ctypes
    assert ConflictType.TEMPORAL_MISMATCH in ctypes
    num_cf = next(c for c in report.conflicts if c.conflict_type == ConflictType.NUMERICAL_MISMATCH)
    assert {num_cf.side_a_citation, num_cf.side_b_citation} == {"[E1]", "[T1]"}

    # Verify conflict detection toggle cleanly disables conflict emission
    disabled_verifier = CrossModalEvidenceVerifier(
        Settings(conflict_detection_enabled=False)
    )
    quiet = disabled_verifier.verify(plan=plan, items=items)
    assert quiet.conflicts == []


def test_verifier_abstains_safely_when_evidence_insufficient() -> None:
    settings = Settings()
    verifier = CrossModalEvidenceVerifier(settings=settings)
    decomposer = QueryDecomposer(settings)
    inv = _full_inventory(audio=False, video=False, visual=False)
    plan = decomposer.decompose(
        query="Compare the audio recording with the video slide.",
        inventory=inv,
    )
    assert "audio" in plan.missing_modalities
    assert "video" in plan.missing_modalities

    report = verifier.verify(plan=plan, items=[])
    assert report.status == VerificationStatus.INSUFFICIENT
    assert report.abstention_reason == "NO_ELIGIBLE_CROSS_MODAL_EVIDENCE"

    synth = MultimodalSynthesizer()
    payload = synth.synthesize_local(question="Compare audio and video", report=report)
    assert payload.insufficient_evidence is True
    assert "insufficient" in payload.answer.lower()


def test_synthesizer_surfaces_conflicts_and_external_brief_cap() -> None:
    synth = MultimodalSynthesizer()
    verifier = CrossModalEvidenceVerifier(Settings())
    plan = QueryDecomposer(Settings()).decompose(
        query="Verify CSV vs PDF throughput.",
        inventory=_full_inventory(audio=False, video=False, visual=False),
    )
    items = [
        NormalizedEvidenceItem(
            evidence_id="E1",
            source_id="s1",
            source_filename="a.md",
            modality="document",
            text="Project Atlas throughput is 420 rps.",
            entity_keys={"project:project atlas"},
        ),
        NormalizedEvidenceItem(
            evidence_id="T1",
            source_id="s2",
            source_filename="b.csv",
            modality="table",
            text="Project Atlas throughput=180",
            entity_keys={"project:project atlas"},
            raw={"computed_summary": {"exact_metrics": {"throughput": "180"}}},
        ),
    ]
    report: CrossModalVerificationReport = verifier.verify(plan=plan, items=items)
    payload = synth.synthesize_local(question="Verify throughput", report=report)
    assert payload.insufficient_evidence is False
    assert "CONFLICTING" in payload.answer
    assert "[E1]" in payload.answer and "[T1]" in payload.answer
    brief = synth.build_external_verification_brief(report)
    assert len(brief) <= 1800
    assert "VERIFICATION_STATUS=CONFLICTING" in brief


def test_migration_0017_creates_reasoning_tables_and_columns(isolated_settings: Settings) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", isolated_settings.sqlalchemy_database_url)
    command.upgrade(cfg, "head")
    db = DatabaseManager(isolated_settings)
    with db.session_scope() as session:
        insp = inspect(session.bind)
        tables = set(insp.get_table_names())
        assert "reasoning_verifications" in tables
        gen_cols = {c["name"] for c in insp.get_columns("generation_runs")}
        assert {
            "reasoning_mode",
            "verification_status",
            "cross_modal_conflict_count",
            "modalities_used_json",
        } <= gen_cols
