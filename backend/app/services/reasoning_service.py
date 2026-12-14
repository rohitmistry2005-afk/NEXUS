"""Application service for Phase 13 cross-modal verification API & telemetry."""

from __future__ import annotations

import uuid
from typing import Any

from backend.app.core.config import Settings
from backend.app.database.models.reasoning_verification import ReasoningVerificationRecord
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_search import GraphSearchService
from backend.app.reasoning.cross_modal_correlator import CrossModalCorrelator
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier
from backend.app.reasoning.multimodal_contracts import (
    CrossModalVerificationReport,
    VerificationStatus,
)
from backend.app.reasoning.multimodal_synthesizer import MultimodalSynthesizer
from backend.app.reasoning.query_decomposer import QueryDecomposer
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.lexical_search import validate_retrieval_scope
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.services.search_service import SearchService
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.query_planner import QueryPlanner
from backend.app.structured.table_representation import build_table_semantic_summary


class ReasoningService:
    """Runs bounded KB-scoped cross-modal retrieval, correlation, & Decimal verification."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        search_service: SearchService,
        query_router: IntelligentQueryRouter,
        *,
        audio_search_service: AudioSearchService | None = None,
        video_search_service: VideoSearchService | None = None,
        graph_search_service: GraphSearchService | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._search = search_service
        self._router = query_router
        self._audio_search = audio_search_service
        self._video_search = video_search_service
        self._graph_search = graph_search_service or GraphSearchService(settings, db)
        self._decomposer = QueryDecomposer(settings)
        self._correlator = CrossModalCorrelator()
        self._verifier = CrossModalEvidenceVerifier(settings, correlator=self._correlator)
        self._synthesizer = MultimodalSynthesizer()

    def verify_claim(
        self,
        *,
        query: str,
        knowledge_base_id: str,
        source_ids: list[str] | None = None,
        retrieval_mode: str = "auto",
        top_k: int = 5,
        include_visual: bool = True,
        include_structured: bool = True,
        include_audio: bool = True,
        include_video: bool = True,
        include_graph: bool = True,
    ) -> dict[str, Any]:
        """Decompose, retrieve active modalities, verify cross-modally & persist summary."""
        validate_retrieval_scope(
            self._db,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=True,
            scope_label="cross-modal verification",
        )
        inventory = self._router.inspect_kb_inventory(knowledge_base_id)
        plan = self._decomposer.decompose(query=query, inventory=inventory)

        eff_mode = retrieval_mode.strip().lower() if retrieval_mode else "auto"
        if eff_mode == "auto":
            decision = self._router.route(
                query=query,
                knowledge_base_id=knowledge_base_id,
                include_visual_requested=include_visual,
                include_structured_requested=include_structured,
                include_audio_requested=include_audio,
                include_video_requested=include_video,
            )
            eff_mode = decision.effective_retrieval_mode

        text_cands: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        if inventory.has_text_chunks or inventory.has_visuals:
            # Prefer lexical when text chunks exist but haven't been dense-embedded yet,
            # or hybrid/lexical as routed; never fail if embeddings absent!
            hy_mode = eff_mode if eff_mode in ("hybrid", "dense", "lexical") else "hybrid"
            res = self._search.retrieve_for_rag(
                query=query,
                knowledge_base_id=knowledge_base_id,
                top_k=min(max(top_k, 4), 10),
                source_ids=source_ids,
                min_score=self._settings.rag_min_evidence_score,
                mode=hy_mode,  # type: ignore[arg-type]
            )
            for item in res.get("results") or []:
                if item.get("audio_asset_id") is not None or item.get("video_asset_id") is not None:
                    continue
                cid = str(item["chunk_id"])
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    text_cands.append(dict(item))

        if include_graph and self._settings.knowledge_graph_enabled:
            gq = self._graph_search.query(
                query=query,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                top_k=4,
            )
            for ge in gq.evidences:
                if ge.get("audio_asset_id") is not None or ge.get("video_asset_id") is not None:
                    continue
                cid = str(ge["chunk_id"])
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    text_cands.append(dict(ge))

        structured_cands: list[dict[str, Any]] = []
        if include_structured and inventory.has_tables:
            structured_cands = self._retrieve_tables(
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                query=query,
            )

        visual_cands: list[dict[str, Any]] = []
        if (
            include_visual
            and eff_mode != "lexical"
            and inventory.has_visuals
            and any(s.target_modality == "visual" for s in plan.sub_queries)
            and getattr(self._search, "_visual_retriever", None) is not None
        ):
            try:
                vr = self._search._visual_retriever.search_by_text(
                    query=query,
                    knowledge_base_id=knowledge_base_id,
                    source_ids=source_ids,
                    top_k=min(3, top_k),
                    require_kb_scope=True,
                )
                visual_cands = [
                    r
                    for r in (vr.get("results") or [])
                    if r.get("score", 0.0) >= self._settings.clip_min_similarity_score
                ]
            except Exception:
                visual_cands = []

        audio_cands: list[dict[str, Any]] = []
        if (
            include_audio
            and eff_mode != "lexical"
            and inventory.has_audio
            and self._audio_search is not None
        ):
            ar = self._audio_search.search(
                query=query,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                top_k=min(4, top_k),
                min_score=self._settings.rag_min_evidence_score,
                require_kb_scope=True,
            )
            audio_cands = list(ar.get("results") or [])

        v_speech: list[dict[str, Any]] = []
        v_ocr: list[dict[str, Any]] = []
        v_frames: list[dict[str, Any]] = []
        if (
            include_video
            and eff_mode != "lexical"
            and inventory.has_video
            and self._video_search is not None
        ):
            vr_res = self._video_search.search(
                query=query,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                modalities=["transcript", "ocr"],
                top_k=min(4, top_k),
                min_score=self._settings.rag_min_evidence_score,
                require_kb_scope=True,
            )
            v_speech = list(vr_res.get("transcript_results") or [])
            v_ocr = list(vr_res.get("ocr_results") or [])
            v_frames = list(vr_res.get("frame_results") or [])

        # Fallback: allow lexical search across active audio/video transcript chunks if unembedded
        if (
            (inventory.has_audio or inventory.has_video)
            and not audio_cands
            and not v_speech
            and not v_ocr
        ):
            lex_all = self._search.retrieve_for_rag(
                query=query,
                knowledge_base_id=knowledge_base_id,
                top_k=min(max(top_k, 4), 8),
                source_ids=source_ids,
                mode="lexical",
            )
            for cand in lex_all.get("results") or []:
                if cand.get("audio_asset_id") and not cand.get("video_asset_id") and include_audio:
                    audio_cands.append(dict(cand))
                elif cand.get("video_asset_id") and include_video:
                    if cand.get("modality") == "video_transcript":
                        v_speech.append(dict(cand))
                    else:
                        v_ocr.append(dict(cand))

        # Assign canonical E#/T#/V#/A#/S#/O#/F# IDs matching RAGEngine / ContextBuilder
        labeled_text = [{**c, "evidence_id": f"E{i}"} for i, c in enumerate(text_cands, start=1)]
        labeled_struct = [
            {**c, "evidence_id": f"T{i}"} for i, c in enumerate(structured_cands, start=1)
        ]
        labeled_vis = [{**c, "evidence_id": f"V{i}"} for i, c in enumerate(visual_cands, start=1)]
        labeled_aud = [{**c, "evidence_id": f"A{i}"} for i, c in enumerate(audio_cands, start=1)]
        labeled_vs = [{**c, "evidence_id": f"S{i}"} for i, c in enumerate(v_speech, start=1)]
        labeled_vo = [{**c, "evidence_id": f"O{i}"} for i, c in enumerate(v_ocr, start=1)]
        labeled_vf = [{**c, "evidence_id": f"F{i}"} for i, c in enumerate(v_frames, start=1)]

        ev_map: dict[str, dict[str, Any]] = {}
        for grp in (
            labeled_text,
            labeled_struct,
            labeled_vis,
            labeled_aud,
            labeled_vs,
            labeled_vo,
            labeled_vf,
        ):
            for row in grp:
                ev_map[str(row["evidence_id"])] = row

        norm_items = self._correlator.normalize_items(
            text_candidates=labeled_text,
            structured_candidates=labeled_struct,
            visual_candidates=labeled_vis,
            audio_candidates=labeled_aud,
            video_speech_candidates=labeled_vs,
            video_ocr_candidates=labeled_vo,
            video_frame_candidates=labeled_vf,
        )
        report: CrossModalVerificationReport = self._verifier.verify(
            plan=plan,
            items=norm_items,
        )
        synth = self._synthesizer.synthesize_local(question=query, report=report)

        verif_id = str(uuid.uuid4())
        with self._db.session_scope() as session:
            session.add(
                ReasoningVerificationRecord(
                    id=verif_id,
                    knowledge_base_id=knowledge_base_id,
                    generation_run_id=None,
                    verification_status=report.status.value,
                    confidence=float(report.confidence),
                    corroborated_count=len(report.corroborated_claims),
                    conflict_count=len(report.conflicts),
                    link_count=len(report.cross_modal_links),
                    modalities_covered_json=list(report.modalities_covered),
                    subqueries_count=len(report.sub_queries),
                    abstention_reason=report.abstention_reason,
                )
            )

        return {
            "query": query,
            "knowledge_base_id": knowledge_base_id,
            "verification_id": verif_id,
            "report": report.to_dict(),
            "synthesized_summary": synth.answer,
            "insufficient_evidence": (
                report.status == VerificationStatus.INSUFFICIENT or synth.insufficient_evidence
            ),
            "evidences": ev_map,
            "loaded_neural_models": report.loaded_neural_models,
        }

    def _retrieve_tables(
        self,
        *,
        knowledge_base_id: str,
        source_ids: list[str] | None,
        query: str,
    ) -> list[dict[str, Any]]:
        repo = StructuredRepository()
        planner = QueryPlanner()
        analytics = AnalyticsEngine(self._settings)
        out: list[dict[str, Any]] = []
        with self._db.session_scope() as session:
            tables = repo.list_tables_for_kb(
                session, knowledge_base_id=knowledge_base_id, source_ids=source_ids, limit=20
            )
            if not tables:
                return []
            q_low = query.lower()
            for tbl in tables[: self._settings.structured_max_tables_in_rag]:
                sample_objs, _ = repo.list_rows_for_table(
                    session, table_id=tbl.id, offset=0, limit=10
                )
                sample_rows = [
                    {
                        "row_index": r.row_index,
                        "raw_cells": r.raw_cells_json,
                        "typed_cells": r.typed_cells_json,
                    }
                    for r in sample_objs
                ]
                schema_cols = list(tbl.schema_json or [])
                header_tokens = {
                    str(c.get("normalized_name") or c.get("name") or "").lower().replace("_", " ")
                    for c in schema_cols
                }
                plan = planner.plan_deterministic(
                    question=query,
                    table_id=tbl.id,
                    schema_columns=schema_cols,
                    sample_rows=sample_rows,
                )
                row_batches = repo.iter_row_batches(
                    session,
                    table_id=tbl.id,
                    batch_size=self._settings.structured_query_batch_size,
                    max_rows=self._settings.structured_max_scan_rows,
                )
                exec_res = analytics.execute(
                    plan=plan,
                    table_meta={
                        "knowledge_base_id": tbl.knowledge_base_id,
                        "source_id": tbl.source_id,
                        "content_generation": tbl.content_generation,
                        "dataset_id": tbl.dataset_id,
                        "table_name": tbl.table_name,
                        "row_count": tbl.row_count,
                        "profile_summary": tbl.profile_summary_json or {},
                    },
                    schema_columns=schema_cols,
                    row_batches=row_batches,
                    total_row_hint=int(tbl.row_count),
                )
                if len(tables) > 1 and not any(tok and tok in q_low for tok in header_tokens):
                    # Still include top tables unless unrelated in multi-table KB
                    pass
                out.append(
                    {
                        "table_id": tbl.id,
                        "source_id": tbl.source_id,
                        "knowledge_base_id": tbl.knowledge_base_id,
                        "source_filename": tbl.table_name,
                        "table_name": tbl.table_name,
                        "schema_summary": build_table_semantic_summary(
                            table_name=tbl.table_name,
                            source_filename=tbl.table_name,
                            sheet_name=tbl.sheet_name,
                            page_number=tbl.source_page_number,
                            row_count=tbl.row_count,
                            columns=schema_cols,
                            sample_rows=sample_rows[:5],
                            title_caption=tbl.title_caption,
                        ),
                        "sample_rows": [r["raw_cells"] for r in sample_rows[:5]],
                        "query_plan": exec_res.validated_plan.model_dump(),
                        "computed_summary": exec_res.result_summary,
                        "computed_rows": exec_res.result_rows,
                    }
                )
        return out
