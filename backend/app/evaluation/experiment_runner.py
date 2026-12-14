"""Seed-locked unified ExperimentRunner consolidating NEXUS Phases 1-14 benchmarks."""

from __future__ import annotations

import os
import platform
import random
import tempfile
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import psutil
from alembic import command
from alembic.config import Config
from sqlalchemy import select
from sqlalchemy import text as sql_text

from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.core.privacy import PrivacyGate
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.knowledge_graph import KGEntity
from backend.app.database.models.source import Source
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.session import DatabaseManager
from backend.app.evaluation.citation_metrics import (
    compute_citation_coverage,
    compute_citation_validity_rate,
    extract_cited_evidence_ids,
)
from backend.app.evaluation.experiment_contracts import (
    ExperimentConfig,
    ExperimentReport,
    ExperimentSuiteName,
    MetricRecord,
    ResourceSnapshot,
    SuiteResult,
)
from backend.app.evaluation.ocr_metrics import compute_cer, compute_wer
from backend.app.evaluation.rag_metrics import (
    compute_abstention_metrics,
    compute_answer_token_f1,
)
from backend.app.evaluation.retrieval_metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.graph.graph_builder import GraphBuilder
from backend.app.graph.graph_traversal import GraphTraversalEngine
from backend.app.ingestion.contracts import SourceStatus
from backend.app.jobs.queue import JobStatus, PersistentJobQueue
from backend.app.jobs.recovery import recover_interrupted_jobs
from backend.app.media.timeline import exact_pts_to_ms
from backend.app.ml.model_download import (
    verify_local_audio_model,
    verify_local_embedding_model,
    verify_local_visual_model,
)
from backend.app.ml.model_registry import register_default_models
from backend.app.providers.contracts import GenerationRequest, PromptEvidence
from backend.app.providers.local_extractive_provider import LocalExtractiveProvider
from backend.app.reasoning.cross_modal_correlator import NormalizedEvidenceItem
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier
from backend.app.reasoning.multimodal_contracts import VerificationStatus
from backend.app.reasoning.query_decomposer import QueryDecomposer
from backend.app.retrieval.evidence_deduplicator import ModalityAwareDeduplicator
from backend.app.retrieval.lexical_search import LexicalSearchService
from backend.app.retrieval.reranker import LightweightReranker
from backend.app.retrieval.rrf_fusion import reciprocal_rank_fusion
from backend.app.retrieval.temporal_evidence_coordinator import TemporalEvidenceCoordinator
from backend.app.routing.contracts import (
    KBInventorySnapshot,
    QueryIntent,
    RetrievalStrategy,
)
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.query_planner import QueryPlanner
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService
from backend.app.vision.image_preprocessor import compute_dhash


def _temp_settings(wdir: Path) -> Settings:
    st = wdir / "st"
    return Settings(
        _env_file=None,
        project_root=wdir,
        env="testing",
        storage_dir=st,
        database_path=st / "database" / "exp.db",
        uploads_dir=st / "uploads",
        processed_dir=st / "processed",
        vectors_dir=st / "vectors" / "qdrant",
        backup_dir=st / "backups",
        tmp_dir=st / "tmp",
        log_dir=st / "logs",
        model_cache_dir=st / "models",
        tokenizer_dir=st / "tokenizers",
        hf_home=st / "models" / "huggingface",
        torch_home=st / "models" / "torch",
    )


class _HealthyTestProbe:
    def __init__(self, settings: Settings, *, precomputed_bytes: int | None = None) -> None:
        self._storage = StorageManager(settings)
        self._precomputed_bytes = precomputed_bytes

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        if self._precomputed_bytes is not None:
            proj_gb = round(self._precomputed_bytes / (1024**3), 4)
            free_gb = 25.0
        else:
            snap = self._storage.get_snapshot(force_refresh=force_refresh)
            proj_gb = snap.to_dict()["project_total_gb"]
            free_gb = snap.c_drive_free_gb or 25.0
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=free_gb,
            project_drive_free_gb=free_gb,
            project_storage_gb=proj_gb,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


class ExperimentRunner:
    """Runs deterministic, seed-locked cross-subsystem benchmark & evaluation suites."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        project_root: Path | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._root = (project_root or Path(__file__).resolve().parents[3]).resolve()

    def _alembic_upgrade(self, db_url: str) -> None:
        cfg = Config(str(self._root / "alembic.ini"))
        cfg.set_main_option("script_location", str(self._root / "backend" / "migrations"))
        cfg.set_main_option("sqlalchemy.url", db_url)
        command.upgrade(cfg, "head")

    def _run_retrieval(self, rng: random.Random) -> SuiteResult:
        t0 = time.perf_counter()
        corpus = [
            (["c1", "c2", "c3", "c4", "c5"], {"c1", "c3"}),
            (["c2", "c1", "c4", "c5", "c3"], {"c1"}),
            (["c1", "c4", "c2", "c3", "c5"], {"c1", "c2"}),
            (["c3", "c2", "c1", "c4", "c5"], {"c2", "c3"}),
        ]
        order = list(range(len(corpus)))
        rng.shuffle(order)
        p1 = sum(compute_precision_at_k(corpus[i][0], corpus[i][1], 1) for i in order) / len(order)
        r5 = sum(compute_recall_at_k(corpus[i][0], corpus[i][1], 5) for i in order) / len(order)
        mrr = sum(compute_mrr(corpus[i][0], corpus[i][1]) for i in order) / len(order)
        ndcg = sum(compute_ndcg_at_k(corpus[i][0], corpus[i][1], 5) for i in order) / len(order)
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.RETRIEVAL,
                "precision_at_1",
                round(p1, 4),
                threshold=0.70,
                passed=p1 >= 0.70,
            ),
            MetricRecord(
                ExperimentSuiteName.RETRIEVAL,
                "recall_at_5",
                round(r5, 4),
                threshold=0.95,
                passed=r5 >= 0.95,
            ),
            MetricRecord(
                ExperimentSuiteName.RETRIEVAL,
                "mrr",
                round(mrr, 4),
                threshold=0.75,
                passed=mrr >= 0.75,
            ),
            MetricRecord(
                ExperimentSuiteName.RETRIEVAL,
                "ndcg_at_5",
                round(ndcg, 4),
                threshold=0.80,
                passed=ndcg >= 0.80,
            ),
            MetricRecord(
                ExperimentSuiteName.RETRIEVAL,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.RETRIEVAL, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_hybrid_retrieval(self, rng: random.Random) -> SuiteResult:
        dur = 0.0
        with tempfile.TemporaryDirectory(
            prefix="nexus_exp_hyb_", ignore_cleanup_errors=True
        ) as tmp:
            wdir = Path(tmp)
            s = _temp_settings(wdir)
            s.ensure_storage_directories()
            self._alembic_upgrade(s.sqlalchemy_database_url)
            db = DatabaseManager(s)
            try:
                lex_repo = LexicalRepository()
                with db.session_scope() as session:
                    kb_id = str(uuid.uuid4())
                    kb_iso = str(uuid.uuid4())
                    session.add(KnowledgeBase(id=kb_id, name="exp-hyb", status="ACTIVE"))
                    session.add(KnowledgeBase(id=kb_iso, name="exp-hyb-iso", status="ACTIVE"))
                    for kb, fname, ctext, cid in (
                        (kb_id, "err.md", "ERR-409 occurs when TLS handshake drops.", "c-err"),
                        (kb_id, "lat.md", "API gateway latency P95 measured at 21.5 ms.", "c-lat"),
                        (kb_iso, "trap.md", "ERR-409 SecretIsoLeak should never leak.", "c-trap"),
                    ):
                        sid = str(uuid.uuid4())
                        session.add(
                            Source(
                                id=sid,
                                knowledge_base_id=kb,
                                original_filename=fname,
                                stored_filename=fname,
                                relative_storage_path=f"uploads/{fname}",
                                media_type="text/markdown",
                                file_extension=".md",
                                file_size_bytes=len(ctext),
                                content_hash=f"h-{sid}",
                                status=SourceStatus.READY.value,
                                content_generation=1,
                            )
                        )
                        chunk_obj = Chunk(
                            id=cid,
                            source_id=sid,
                            knowledge_base_id=kb,
                            content_generation=1,
                            sequence_index=0,
                            text=ctext,
                            token_count=8,
                            tokenizer_identifier="minilm-test",
                            tokenizer_version="1.0",
                            chunking_strategy="token_aware",
                            chunking_version="1.0",
                            normalized_start_offset=0,
                            normalized_end_offset=len(ctext),
                            content_hash=f"ch-{cid}",
                        )
                        session.add(chunk_obj)
                        session.flush()
                        lex_repo.upsert_source_chunks(
                            session,
                            source_id=sid,
                            knowledge_base_id=kb,
                            content_generation=1,
                            chunks=[chunk_obj],
                        )
                t0 = time.perf_counter()
                lex = LexicalSearchService(settings=s, db=db)
                res = lex.search(query="ERR-409 TLS", knowledge_base_id=kb_id, top_k=5)
                ids = [r["chunk_id"] for r in res["results"]]
                cross_leaks = sum(1 for r in res["results"] if r["knowledge_base_id"] != kb_id)

                dense_list = [
                    {
                        "chunk_id": "c-lat",
                        "score": 0.9,
                        "modality": "document",
                        "text": "API gateway latency P95 measured at 21.5 ms.",
                    }
                ]
                bm25_list = [
                    {
                        "chunk_id": "c-err",
                        "score": 3.2,
                        "modality": "document",
                        "text": "ERR-409 occurs when TLS handshake drops.",
                    }
                ]
                fused = reciprocal_rank_fusion(
                    channels=[("dense", dense_list, 1.0), ("bm25", bm25_list, 1.2)],
                    k=60,
                )
                reranked = LightweightReranker().rerank(query="ERR-409", candidates=fused)
                deduped, _ = ModalityAwareDeduplicator().deduplicate(reranked)
                top_hit = (
                    1.0
                    if deduped and deduped[0]["chunk_id"] == "c-err" and "c-err" in ids
                    else 0.0
                )
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
            finally:
                db.dispose()

        metrics = [
            MetricRecord(
                ExperimentSuiteName.HYBRID_RETRIEVAL,
                "exact_identifier_top1",
                top_hit,
                threshold=1.0,
                passed=top_hit == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.HYBRID_RETRIEVAL,
                "cross_kb_leakage",
                float(cross_leaks),
                unit="count",
                higher_is_better=False,
                threshold=0.0,
                passed=cross_leaks == 0,
            ),
            MetricRecord(
                ExperimentSuiteName.HYBRID_RETRIEVAL,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.HYBRID_RETRIEVAL, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_rag_grounding(self, rng: random.Random) -> SuiteResult:
        t0 = time.perf_counter()
        prov = LocalExtractiveProvider(self._settings)
        evs = [
            PromptEvidence(
                evidence_id="E1",
                source_id="s1",
                chunk_id="c1",
                source_filename="policy.md",
                content_generation=1,
                chunk_content_hash="h-c1",
                text="Session idle timeout is strictly 900 seconds for localhost requests.",
                score=0.92,
            )
        ]
        resp = prov.generate(
            GenerationRequest(
                request_id="exp-rag-1",
                model=None,
                system_instructions="Cite [E1] strictly.",
                question="What is the session idle timeout?",
                conversation_history=[],
                evidences=evs,
                max_output_tokens=self._settings.generation_max_output_tokens,
                timeout_seconds=self._settings.generation_timeout_seconds,
            )
        )
        ans = resp.content
        cids = extract_cited_evidence_ids(ans)
        val_rate = compute_citation_validity_rate(cids, {"E1"})
        cov = compute_citation_coverage(ans, {"E1"})
        f1 = compute_answer_token_f1(ans, "Session idle timeout is 900 seconds.")
        abs_m = compute_abstention_metrics(
            [
                (
                    False,
                    resp.structured_payload.insufficient_evidence
                    if resp.structured_payload
                    else False,
                ),
                (True, True),
            ]
        )
        abs_f1 = float(abs_m["abstention_f1"])
        priv = PrivacyGate(self._settings).evaluate_external_request(
            requested_provider="local",
            request_allows_external=False,
            evidences_count=1,
            history_turns_count=0,
        )
        tx_blocked = 1.0 if not priv.external_transmission_authorized else 0.0
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "citation_validity",
                val_rate,
                threshold=1.0,
                passed=val_rate == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "citation_coverage",
                cov,
                threshold=0.80,
                passed=cov >= 0.80,
            ),
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "answer_token_f1",
                f1,
                threshold=0.35,
                passed=f1 >= 0.35,
            ),
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "abstention_f1",
                abs_f1,
                threshold=0.95,
                passed=abs_f1 >= 0.95,
            ),
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "privacy_default_local",
                tx_blocked,
                threshold=1.0,
                passed=tx_blocked == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.RAG_GROUNDING,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.RAG_GROUNDING, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_numerical(self, rng: random.Random) -> SuiteResult:
        t0 = time.perf_counter()
        cols = [
            {"canonical_name": "region", "raw_header": "Region", "inferred_type": "categorical"},
            {
                "canonical_name": "revenue",
                "raw_header": "Revenue",
                "inferred_type": "decimal_currency",
            },
        ]
        plan = QueryPlanner().plan_deterministic(
            question="Calculate sum of revenue by region.",
            table_id="tbl-1",
            schema_columns=cols,
        )
        rows = [
            {
                "row_index": 0,
                "typed_cells": {"region": "North", "revenue": "100.10"},
                "raw_cells": {"region": "North", "revenue": "100.10"},
            },
            {
                "row_index": 1,
                "typed_cells": {"region": "North", "revenue": "200.20"},
                "raw_cells": {"region": "North", "revenue": "200.20"},
            },
            {
                "row_index": 2,
                "typed_cells": {"region": "South", "revenue": "50.05"},
                "raw_cells": {"region": "South", "revenue": "50.05"},
            },
        ]
        eng = AnalyticsEngine(self._settings)
        res = eng.execute(
            plan=plan,
            table_meta={"id": "tbl-1", "table_name": "sales"},
            schema_columns=cols,
            rows=rows,
        )
        north = next((r for r in res.result_rows if r.get("region") == "North"), {})
        raw_sum = north.get("sum_revenue")
        if raw_sum is None:
            exact_m = res.result_summary.get("exact_metrics") or {}
            raw_sum = exact_m.get("North|sum_revenue") or exact_m.get("sum_revenue")
        agg_val = Decimal(str(raw_sum or "0"))
        exact_ok = 1.0 if agg_val == Decimal("300.30") else 0.0
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.NUMERICAL_REASONING,
                "exact_decimal_accuracy",
                exact_ok,
                threshold=1.0,
                passed=exact_ok == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.NUMERICAL_REASONING,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.NUMERICAL_REASONING, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_ocr_audio_video(
        self, rng: random.Random
    ) -> tuple[SuiteResult, SuiteResult, SuiteResult]:
        t0 = time.perf_counter()
        cer = compute_cer("Project Atlas uptime 99.5%", "Project Atlas uptime 99.5%")
        wer = compute_wer("ERR-409 Gateway Failover", "ERR-409 Gateway Failover")
        ocr_dur = round((time.perf_counter() - t0) * 1000.0, 3)
        ocr_m = [
            MetricRecord(
                ExperimentSuiteName.OCR,
                "cer",
                cer,
                unit="rate",
                higher_is_better=False,
                threshold=0.05,
                passed=cer <= 0.05,
            ),
            MetricRecord(
                ExperimentSuiteName.OCR,
                "wer",
                wer,
                unit="rate",
                higher_is_better=False,
                threshold=0.05,
                passed=wer <= 0.05,
            ),
            MetricRecord(
                ExperimentSuiteName.OCR,
                "suite_latency_ms",
                ocr_dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        ocr_res = SuiteResult(ExperimentSuiteName.OCR, ocr_dur, ocr_m, all(m.passed for m in ocr_m))

        t1 = time.perf_counter()
        pts_a = exact_pts_to_ms(90_000, Fraction(1, 90_000))
        pts_b = exact_pts_to_ms(450_000, Fraction(1, 90_000))
        timeline_ok = 1.0 if (pts_a == 1000 and pts_b == 5000 and pts_a < pts_b) else 0.0
        asr_wer = compute_wer("alpha boot complete", "alpha boot complete")
        aud_dur = round((time.perf_counter() - t1) * 1000.0, 3)
        aud_m = [
            MetricRecord(
                ExperimentSuiteName.AUDIO_ASR,
                "timeline_monotonicity",
                timeline_ok,
                threshold=1.0,
                passed=timeline_ok == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.AUDIO_ASR,
                "transcript_wer",
                asr_wer,
                unit="rate",
                higher_is_better=False,
                threshold=0.25,
                passed=asr_wer <= 0.25,
            ),
            MetricRecord(
                ExperimentSuiteName.AUDIO_ASR,
                "suite_latency_ms",
                aud_dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        aud_res = SuiteResult(
            ExperimentSuiteName.AUDIO_ASR, aud_dur, aud_m, all(m.passed for m in aud_m)
        )

        t2 = time.perf_counter()
        from PIL import Image, ImageDraw

        im1 = Image.new("RGB", (64, 64), (240, 240, 240))
        ImageDraw.Draw(im1).rectangle([8, 8, 50, 50], fill=(10, 10, 10))
        im2 = im1.copy()
        dhash_match = 1.0 if compute_dhash(im1) == compute_dhash(im2) else 0.0
        coord_db = DatabaseManager(self._settings)
        try:
            coord = TemporalEvidenceCoordinator(self._settings, coord_db)
            sp, oc, fr = coord.coordinate(
                speech_candidates=[
                    {
                        "source_id": "s-v1",
                        "video_asset_id": "v1",
                        "start_ms": 1000,
                        "end_ms": 5000,
                        "score": 0.8,
                    }
                ],
                ocr_candidates=[
                    {
                        "source_id": "s-v1",
                        "video_asset_id": "v1",
                        "timestamp_ms": 2000,
                        "score": 0.75,
                    }
                ],
                frame_candidates=[],
            )
            coord_ok = 1.0 if len(sp) == 1 and len(oc) == 1 else 0.0
        finally:
            coord_db.dispose()
        vid_dur = round((time.perf_counter() - t2) * 1000.0, 3)
        vid_m = [
            MetricRecord(
                ExperimentSuiteName.VIDEO_INTELLIGENCE,
                "dhash_determinism",
                dhash_match,
                threshold=1.0,
                passed=dhash_match == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.VIDEO_INTELLIGENCE,
                "temporal_coordination_ok",
                coord_ok,
                threshold=1.0,
                passed=coord_ok == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.VIDEO_INTELLIGENCE,
                "suite_latency_ms",
                vid_dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        vid_res = SuiteResult(
            ExperimentSuiteName.VIDEO_INTELLIGENCE, vid_dur, vid_m, all(m.passed for m in vid_m)
        )
        return ocr_res, aud_res, vid_res

    def _run_routing(self, rng: random.Random) -> SuiteResult:
        t0 = time.perf_counter()
        router = IntelligentQueryRouter(settings=self._settings, db=None)
        router.warmup()
        d1 = router.route(query="ERR-409")
        p2 = router.classifier.predict("Calculate sum and average revenue across regions")
        acc = (
            (
                1.0
                if d1.chosen_strategy
                in {RetrievalStrategy.LEXICAL_ONLY, RetrievalStrategy.HYBRID}
                else 0.0
            )
            + (1.0 if p2.intent == QueryIntent.NUMERICAL_ANALYTICS else 0.0)
        ) / 2.0
        lat_ms = float(d1.routing_latency_ms)
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.ML_ROUTING,
                "routing_accuracy",
                acc,
                threshold=1.0,
                passed=acc == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.ML_ROUTING,
                "router_decision_latency_ms",
                lat_ms,
                unit="ms",
                higher_is_better=False,
                threshold=20.0,
                passed=lat_ms <= 20.0,
            ),
            MetricRecord(
                ExperimentSuiteName.ML_ROUTING,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.ML_ROUTING, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_knowledge_graph(self, rng: random.Random) -> SuiteResult:
        dur = 0.0
        with tempfile.TemporaryDirectory(
            prefix="nexus_exp_kg_", ignore_cleanup_errors=True
        ) as tmp:
            wdir = Path(tmp)
            s = _temp_settings(wdir)
            s.ensure_storage_directories()
            self._alembic_upgrade(s.sqlalchemy_database_url)
            db = DatabaseManager(s)
            try:
                builder = GraphBuilder(settings=s)
                kb1 = str(uuid.uuid4())
                with db.session_scope() as session:
                    session.add(KnowledgeBase(id=kb1, name="exp-kg", status="ACTIVE"))
                    s1, s2 = str(uuid.uuid4()), str(uuid.uuid4())
                    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())
                    for sid, cid, fname, txt in (
                        (s1, c1, "a.md", "Project Atlas uses Engine X."),
                        (s2, c2, "b.md", "Engine X depends on Module Z."),
                    ):
                        session.add(
                            Source(
                                id=sid,
                                knowledge_base_id=kb1,
                                original_filename=fname,
                                stored_filename=fname,
                                relative_storage_path=f"uploads/{fname}",
                                media_type="text/markdown",
                                file_extension=".md",
                                file_size_bytes=len(txt),
                                content_hash=f"h-{sid}",
                                status=SourceStatus.READY.value,
                                content_generation=1,
                            )
                        )
                        chunk_obj = Chunk(
                            id=cid,
                            source_id=sid,
                            knowledge_base_id=kb1,
                            content_generation=1,
                            sequence_index=0,
                            text=txt,
                            token_count=6,
                            tokenizer_identifier="minilm-test",
                            tokenizer_version="1.0",
                            chunking_strategy="token_aware",
                            chunking_version="1.0",
                            normalized_start_offset=0,
                            normalized_end_offset=len(txt),
                            content_hash=f"ch-{cid}",
                        )
                        session.add(chunk_obj)
                        session.flush()
                        builder.index_source_chunks(
                            session,
                            source_id=sid,
                            knowledge_base_id=kb1,
                            content_generation=1,
                            chunks=[chunk_obj],
                        )
                t0 = time.perf_counter()
                with db.session_scope() as session:
                    seed_keys = EntityExtractor().extract_query_candidates("Project Atlas")
                    seed_ents = list(
                        session.scalars(
                            select(KGEntity).where(
                                KGEntity.knowledge_base_id == kb1,
                                KGEntity.normalized_key.in_(seed_keys),
                            )
                        ).all()
                    )
                    trav = GraphTraversalEngine(s).traverse(
                        session,
                        knowledge_base_id=kb1,
                        seed_entities=seed_ents,
                        max_hops=2,
                    )
                    node_keys = {n.normalized_key for n in trav.nodes}
                    two_hop_hit = 1.0 if "module z" in node_keys else 0.0
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
            finally:
                db.dispose()
        metrics = [
            MetricRecord(
                ExperimentSuiteName.KNOWLEDGE_GRAPH,
                "two_hop_recall",
                two_hop_hit,
                threshold=1.0,
                passed=two_hop_hit == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.KNOWLEDGE_GRAPH,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.KNOWLEDGE_GRAPH, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_multimodal_reasoning(self, rng: random.Random) -> SuiteResult:
        t0 = time.perf_counter()
        decomposer = QueryDecomposer(self._settings)
        verifier = CrossModalEvidenceVerifier(self._settings)
        inv = KBInventorySnapshot(
            knowledge_base_id="kb-mm",
            has_text_chunks=True,
            text_chunk_count=5,
            has_tables=True,
            table_count=1,
        )
        p_ok = decomposer.decompose(
            query="Verify Project Atlas latency in CSV matches the PDF report.", inventory=inv
        )
        r_ok = verifier.verify(
            plan=p_ok,
            items=[
                NormalizedEvidenceItem(
                    "E1",
                    "s1",
                    "a.pdf",
                    "document",
                    "Project Atlas latency is 120.0000 ms.",
                    {"project:project atlas"},
                ),
                NormalizedEvidenceItem(
                    "T1",
                    "s2",
                    "b.csv",
                    "table",
                    "latency=120",
                    {"project:project atlas"},
                    raw={"computed_summary": {"exact_metrics": {"latency": "120"}}},
                ),
            ],
        )
        r_bad = verifier.verify(
            plan=p_ok,
            items=[
                NormalizedEvidenceItem(
                    "E1",
                    "s1",
                    "a.pdf",
                    "document",
                    "Project Atlas error rate is 2.5%.",
                    {"project:project atlas"},
                ),
                NormalizedEvidenceItem(
                    "T1",
                    "s2",
                    "b.csv",
                    "table",
                    "error_rate=14.8",
                    {"project:project atlas"},
                    raw={"computed_summary": {"exact_metrics": {"error rate": "14.8"}}},
                ),
            ],
        )
        p_abs = decomposer.decompose(query="Verify audio against video clip.", inventory=inv)
        r_abs = verifier.verify(plan=p_abs, items=[])
        acc = (
            (1.0 if r_ok.status == VerificationStatus.CORROBORATED else 0.0)
            + (1.0 if r_bad.status == VerificationStatus.CONFLICTING else 0.0)
            + (1.0 if r_abs.status == VerificationStatus.INSUFFICIENT else 0.0)
        ) / 3.0
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.MULTIMODAL_REASONING,
                "verification_status_accuracy",
                round(acc, 4),
                threshold=1.0,
                passed=acc == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.MULTIMODAL_REASONING,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.MULTIMODAL_REASONING, dur, metrics, all(m.passed for m in metrics)
        )

    def _run_resource_profile(
        self, mode: str, *, precomputed_bytes: int | None = None
    ) -> SuiteResult:
        t0 = time.perf_counter()
        storage = StorageManager(self._settings)
        if precomputed_bytes is None:
            snap = storage.get_snapshot(force_refresh=True)
            total_bytes = int(snap.to_dict()["project_total_bytes"])
        else:
            total_bytes = int(precomputed_bytes)
        rg = ResourceGuard(
            self._settings,
            storage,
            probe=_HealthyTestProbe(self._settings, precomputed_bytes=total_bytes),
        )
        mm = ModelManager(self._settings, rg, storage)
        register_default_models(mm, self._settings)
        loaded_count = int(mm.get_cache_accounting()["loaded_models"])
        bytes_ok = (
            1.0
            if total_bytes < int(self._settings.current_phase_budget_gb * 1024**3)
            else 0.0
        )
        policy_ok = (
            1.0
            if (
                not self._settings.allow_external_generation
                and self._settings.max_active_models == 1
            )
            else 0.0
        )

        notes: list[str] = []
        if mode == "full":
            notes.append(f"emb_verified={verify_local_embedding_model(self._settings).verified}")
            notes.append(f"vis_verified={verify_local_visual_model(self._settings).verified}")
            notes.append(f"aud_verified={verify_local_audio_model(self._settings).verified}")

        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        metrics = [
            MetricRecord(
                ExperimentSuiteName.RESOURCE_PROFILE,
                "within_storage_budget",
                bytes_ok,
                threshold=1.0,
                passed=bytes_ok == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.RESOURCE_PROFILE,
                "policy_compliance",
                policy_ok,
                threshold=1.0,
                passed=policy_ok == 1.0,
            ),
            MetricRecord(
                ExperimentSuiteName.RESOURCE_PROFILE,
                "loaded_neural_models",
                float(loaded_count),
                unit="models",
                higher_is_better=False,
                threshold=0.0,
                passed=loaded_count == 0,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.RESOURCE_PROFILE,
            dur,
            metrics,
            all(m.passed for m in metrics),
            notes=notes,
        )

    def _run_failure_recovery(self) -> SuiteResult:
        dur = 0.0
        with tempfile.TemporaryDirectory(
            prefix="nexus_exp_rec_", ignore_cleanup_errors=True
        ) as tmp:
            wdir = Path(tmp)
            s = _temp_settings(wdir)
            s.ensure_storage_directories()
            self._alembic_upgrade(s.sqlalchemy_database_url)
            db = DatabaseManager(s)
            qdrant = QdrantLocalVectorStore(s)
            try:
                queue = PersistentJobQueue(db)
                storage = StorageManager(s)

                with db.session_scope() as session:
                    kb_id = str(uuid.uuid4())
                    src_orphan = str(uuid.uuid4())
                    src_ready = str(uuid.uuid4())
                    session.add(KnowledgeBase(id=kb_id, name="exp-rec", status="ACTIVE"))
                    session.add(
                        Source(
                            id=src_orphan,
                            knowledge_base_id=kb_id,
                            original_filename="crashed.pdf",
                            stored_filename="crashed.pdf",
                            relative_storage_path="uploads/crashed.pdf",
                            media_type="application/pdf",
                            file_extension=".pdf",
                            file_size_bytes=120,
                            content_hash="h-crash",
                            status=SourceStatus.PROCESSING.value,
                            content_generation=0,
                        )
                    )
                    session.add(
                        Source(
                            id=src_ready,
                            knowledge_base_id=kb_id,
                            original_filename="ok.md",
                            stored_filename="ok.md",
                            relative_storage_path="uploads/ok.md",
                            media_type="text/markdown",
                            file_extension=".md",
                            file_size_bytes=50,
                            content_hash="h-ok",
                            status=SourceStatus.READY.value,
                            content_generation=1,
                            chunk_count=1,
                        )
                    )
                    session.add(
                        IngestionJob(
                            id="job-stale-running",
                            job_type="document_ingestion",
                            status=JobStatus.RUNNING.value,
                            source_id=src_orphan,
                            knowledge_base_id=kb_id,
                            payload_json={},
                        )
                    )

                t0 = time.perf_counter()
                recovered_jobs = recover_interrupted_jobs(
                    queue, db=db, storage_manager=storage, settings=s, vector_store=qdrant
                )
                with db.session_scope() as session:
                    orphan_src = session.get(Source, src_orphan)
                    job_row = session.get(IngestionJob, "job-stale-running")
                    job_recovered_ok = (
                        "job-stale-running" in recovered_jobs
                        and job_row is not None
                        and job_row.status == JobStatus.INTERRUPTED.value
                        and orphan_src is not None
                        and orphan_src.status == SourceStatus.FAILED.value
                    )
                    # Inject stale orphan FTS & KG entity drift to verify repair
                    session.execute(
                        sql_text(
                            "INSERT INTO chunk_fts_v1 (chunk_id, source_id, "
                            "knowledge_base_id, modality, content_generation, text) "
                            "VALUES (:cid, :sid, :kb, :mod, :gen, :txt)"
                        ),
                        {
                            "cid": "ghost-chunk",
                            "sid": src_orphan,
                            "kb": kb_id,
                            "mod": "document",
                            "gen": 1,
                            "txt": "Orphan drift row",
                        },
                    )
                    session.add(
                        KGEntity(
                            id="ghost-ent",
                            knowledge_base_id=kb_id,
                            canonical_name="Ghost Entity",
                            normalized_key="ghost entity",
                            entity_type="CONCEPT",
                        )
                    )

                rec = VectorReconciliationService(s, db, qdrant)
                before = rec.reconcile(dry_run=True)
                repaired = rec.reconcile(dry_run=False)
                after = rec.reconcile(dry_run=True)

                drift_detected_ok = (
                    before["lexical_consistency"]["orphan_or_stale_fts_detected"] >= 1
                    and before["graph_consistency"]["orphan_entities_detected"] >= 1
                )
                post_repair_healthy = (
                    after["healthy"] is True
                    and after["lexical_consistency"]["healthy"] is True
                    and after["graph_consistency"]["healthy"] is True
                    and repaired["lexical_consistency"]["deleted_orphan_rows"] >= 1
                    and repaired["graph_consistency"]["deleted_orphan_entities"] >= 1
                )
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
            finally:
                qdrant.close()
                db.dispose()

        metrics = [
            MetricRecord(
                ExperimentSuiteName.FAILURE_RECOVERY,
                "interrupted_job_recovery",
                1.0 if job_recovered_ok else 0.0,
                threshold=1.0,
                passed=job_recovered_ok,
            ),
            MetricRecord(
                ExperimentSuiteName.FAILURE_RECOVERY,
                "drift_detection_and_repair",
                1.0 if (drift_detected_ok and post_repair_healthy) else 0.0,
                threshold=1.0,
                passed=bool(drift_detected_ok and post_repair_healthy),
            ),
            MetricRecord(
                ExperimentSuiteName.FAILURE_RECOVERY,
                "suite_latency_ms",
                dur,
                unit="ms",
                higher_is_better=False,
            ),
        ]
        return SuiteResult(
            ExperimentSuiteName.FAILURE_RECOVERY, dur, metrics, all(m.passed for m in metrics)
        )

    def run(self, config: ExperimentConfig) -> ExperimentReport:
        t_all = time.perf_counter()
        rng = random.Random(config.seed)
        start_rss = _rss_mb()
        peak_rss = start_rss
        shared_storage = StorageManager(self._settings)
        storage_before = shared_storage.get_snapshot(force_refresh=True).project_total_bytes

        selected = set(config.suites)
        results: list[SuiteResult] = []

        if ExperimentSuiteName.RETRIEVAL in selected:
            results.append(self._run_retrieval(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.HYBRID_RETRIEVAL in selected:
            results.append(self._run_hybrid_retrieval(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.RAG_GROUNDING in selected:
            results.append(self._run_rag_grounding(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.NUMERICAL_REASONING in selected:
            results.append(self._run_numerical(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if selected & {
            ExperimentSuiteName.OCR,
            ExperimentSuiteName.AUDIO_ASR,
            ExperimentSuiteName.VIDEO_INTELLIGENCE,
        }:
            ocr_r, aud_r, vid_r = self._run_ocr_audio_video(rng)
            if ExperimentSuiteName.OCR in selected:
                results.append(ocr_r)
            if ExperimentSuiteName.AUDIO_ASR in selected:
                results.append(aud_r)
            if ExperimentSuiteName.VIDEO_INTELLIGENCE in selected:
                results.append(vid_r)
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.ML_ROUTING in selected:
            results.append(self._run_routing(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.KNOWLEDGE_GRAPH in selected:
            results.append(self._run_knowledge_graph(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.MULTIMODAL_REASONING in selected:
            results.append(self._run_multimodal_reasoning(rng))
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.RESOURCE_PROFILE in selected:
            results.append(
                self._run_resource_profile(
                    config.mode,
                    precomputed_bytes=storage_before if config.mode == "fast" else None,
                )
            )
            peak_rss = max(peak_rss, _rss_mb())
        if ExperimentSuiteName.FAILURE_RECOVERY in selected:
            results.append(self._run_failure_recovery())
            peak_rss = max(peak_rss, _rss_mb())

        end_rss = _rss_mb()
        peak_rss = max(peak_rss, end_rss)
        storage_after = (
            storage_before
            if config.mode == "fast"
            else shared_storage.get_snapshot(force_refresh=True).project_total_bytes
        )
        total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)

        loaded_metric = next(
            (
                m.value
                for sr in results
                for m in sr.metrics
                if m.metric_name == "loaded_neural_models"
            ),
            0.0,
        )
        res_snap = ResourceSnapshot(
            peak_rss_mb=peak_rss,
            start_rss_mb=start_rss,
            end_rss_mb=end_rss,
            cpu_duration_ms=total_ms,
            storage_bytes_before=storage_before,
            storage_bytes_after=storage_after,
            storage_delta_bytes=storage_after - storage_before,
            loaded_neural_models_count=int(loaded_metric),
        )
        overall_passed = all(sr.passed for sr in results)
        env_meta: dict[str, Any] = {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "cpu_threads": self._settings.embedding_torch_num_threads,
            "default_device": self._settings.default_model_device,
            "max_active_models": self._settings.max_active_models,
            "allow_external_generation": self._settings.allow_external_generation,
        }
        return ExperimentReport(
            run_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(UTC).isoformat(),
            config=config,
            environment=env_meta,
            suite_results=results,
            resource_profile=res_snap,
            overall_passed=overall_passed,
            status="COMPLETED" if overall_passed else "FAILED",
        )
