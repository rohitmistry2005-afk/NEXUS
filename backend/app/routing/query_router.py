"""Resource-aware & KB-inventory-aware ML intelligent query router."""

from __future__ import annotations

import time
from typing import Literal

from sqlalchemy import func, select

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationError
from backend.app.core.resource_guard import ResourceGuard, ResourceState
from backend.app.database.models.audio_asset import AudioAsset
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.source import Source
from backend.app.database.models.structured_data import StructuredTable
from backend.app.database.models.video_asset import VideoAsset
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.routing.complexity_estimator import ComplexityEstimator
from backend.app.routing.contracts import (
    KBInventorySnapshot,
    QueryIntent,
    RetrievalStrategy,
    RoutingDecision,
)
from backend.app.routing.intent_classifier import IntentClassifier

_INACTIVE_STATUSES = ("STALE", "DELETING", "FAILED", "CANCELLED")


class IntelligentQueryRouter:
    """Combines CPU intent ML, complexity, KB asset inventory, & ResourceGuard telemetry."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager | None = None,
        resource_guard: ResourceGuard | None = None,
        classifier: IntentClassifier | None = None,
        complexity_estimator: ComplexityEstimator | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._resource_guard = resource_guard
        self._classifier = classifier or IntentClassifier()
        self._complexity = complexity_estimator or ComplexityEstimator()

    @property
    def classifier(self) -> IntentClassifier:
        return self._classifier

    def warmup(self) -> dict[str, object]:
        """Pre-load verified JSON weights into RAM cleanly with 0 neural loads."""
        t0 = time.perf_counter()
        self._classifier.ensure_loaded()
        return {
            "classifier_version": "nexus-intent-clf-v1",
            "artifact_sha256": self._classifier.artifact_sha256,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def inspect_kb_inventory(self, knowledge_base_id: str | None) -> KBInventorySnapshot:
        """Query lightweight active asset counts for the target knowledge base."""
        if not knowledge_base_id or self._db is None:
            return KBInventorySnapshot(knowledge_base_id=knowledge_base_id, has_text_chunks=True)

        with self._db.session_scope() as session:
            active_src_ids = list(
                session.scalars(
                    select(Source.id).where(
                        Source.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                    )
                ).all()
            )
            if not active_src_ids:
                return KBInventorySnapshot(
                    knowledge_base_id=knowledge_base_id,
                    has_text_chunks=False,
                )

            # Plain/non-audio/non-video document text chunks matching current source generation
            text_chunk_count = int(
                session.scalar(
                    select(func.count(Chunk.id))
                    .join(Source, Source.id == Chunk.source_id)
                    .where(
                        Chunk.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                        Chunk.content_generation == Source.content_generation,
                        Chunk.audio_asset_id.is_(None),
                        Chunk.video_asset_id.is_(None),
                    )
                )
                or 0
            )
            table_count = int(
                session.scalar(
                    select(func.count(StructuredTable.id))
                    .join(Source, Source.id == StructuredTable.source_id)
                    .where(
                        StructuredTable.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                        StructuredTable.content_generation == Source.content_generation,
                        StructuredTable.processing_status.notin_(_INACTIVE_STATUSES),
                    )
                )
                or 0
            )
            visual_count = int(
                session.scalar(
                    select(func.count(VisualAsset.id))
                    .join(Source, Source.id == VisualAsset.source_id)
                    .where(
                        VisualAsset.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                        VisualAsset.content_generation == Source.content_generation,
                        VisualAsset.video_asset_id.is_(None),
                        VisualAsset.processing_status.notin_(_INACTIVE_STATUSES),
                    )
                )
                or 0
            )
            video_rows = list(
                session.execute(
                    select(VideoAsset.id, VideoAsset.source_id)
                    .join(Source, Source.id == VideoAsset.source_id)
                    .where(
                        VideoAsset.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                        VideoAsset.content_generation == Source.content_generation,
                        VideoAsset.processing_status.notin_(_INACTIVE_STATUSES),
                    )
                ).all()
            )
            video_source_ids = {str(r[1]) for r in video_rows}
            video_count = len(video_rows)

            audio_rows = list(
                session.execute(
                    select(AudioAsset.id, AudioAsset.source_id)
                    .join(Source, Source.id == AudioAsset.source_id)
                    .where(
                        AudioAsset.knowledge_base_id == knowledge_base_id,
                        Source.status != SourceStatus.DELETING.value,
                        AudioAsset.content_generation == Source.content_generation,
                        AudioAsset.processing_status.notin_(_INACTIVE_STATUSES),
                    )
                ).all()
            )
            audio_count = sum(1 for _aid, sid in audio_rows if str(sid) not in video_source_ids)

            return KBInventorySnapshot(
                knowledge_base_id=knowledge_base_id,
                has_text_chunks=text_chunk_count > 0,
                text_chunk_count=text_chunk_count,
                has_tables=table_count > 0,
                table_count=table_count,
                has_visuals=visual_count > 0,
                visual_count=visual_count,
                has_audio=audio_count > 0,
                audio_count=audio_count,
                has_video=video_count > 0,
                video_count=video_count,
            )

    def _check_resource_pressure(self) -> tuple[bool, str | None]:
        """Inspect live ResourceGuard memory/system limits without raising exceptions."""
        if not self._settings.routing_resource_fallback_enabled or self._resource_guard is None:
            return False, None
        ev = self._resource_guard.evaluate(is_heavy=True, check_concurrency=False)
        ram_decisions = [d for d in ev.decisions if d.reason_code.startswith("RAM_")]
        if ram_decisions:
            top = ram_decisions[0]
            return True, f"{ev.state.value}:{top.reason_code}"
        if not ev.allowed and ev.state in (ResourceState.RESTRICTED, ResourceState.CRITICAL):
            return True, f"{ev.state.value}:{ev.primary_reason_code}"
        return False, None

    def route(
        self,
        *,
        query: str,
        knowledge_base_id: str | None = None,
        explicit_retrieval_mode: str | None = None,
        requested_top_k: int | None = None,
        include_visual_requested: bool = True,
        include_structured_requested: bool = True,
        include_audio_requested: bool = True,
        include_video_requested: bool = True,
    ) -> RoutingDecision:
        """Compute an auditable, deterministic RoutingDecision before retrieval/inference."""
        started = time.perf_counter()
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError("Query for routing must be a non-empty string.")

        pred = self._classifier.predict(cleaned)
        feats = pred.features
        base_top_k = requested_top_k or self._settings.semantic_search_default_top_k
        default_mult = self._settings.hybrid_candidate_multiplier

        complexity, rec_top_k, rec_mult = self._complexity.estimate(
            intent=pred.intent,
            features=feats,
            secondary_intents=pred.secondary_intents,
            base_top_k=base_top_k,
            default_multiplier=default_mult,
        )
        if requested_top_k is not None:
            rec_top_k = requested_top_k

        inventory = self.inspect_kb_inventory(knowledge_base_id)
        has_kb_scope = knowledge_base_id is not None

        # Determine if this KB is exclusively single-modality media (prevents false exclusion)
        sole_audio_kb = (
            has_kb_scope and inventory.has_audio and not inventory.has_text_chunks
            and not inventory.has_video and not inventory.has_visuals and not inventory.has_tables
        )
        sole_video_kb = (
            has_kb_scope and inventory.has_video and not inventory.has_text_chunks
            and not inventory.has_audio and not inventory.has_visuals and not inventory.has_tables
        )
        sole_visual_kb = (
            has_kb_scope and inventory.has_visuals and not inventory.has_text_chunks
            and not inventory.has_audio and not inventory.has_video and not inventory.has_tables
        )

        # Base weights
        dense_w = float(self._settings.hybrid_dense_weight)
        bm25_w = float(self._settings.hybrid_bm25_weight)
        eff_mode: Literal["hybrid", "dense", "lexical"] = (
            "hybrid" if self._settings.hybrid_retrieval_enabled else "dense"
        )
        act_struct = False
        act_visual = False
        act_audio = False
        act_video = False
        low_conf_fb = False
        fallback_reason: str | None = None
        inv_adjusted = False
        inv_reason: str | None = None

        threshold = float(self._settings.routing_confidence_threshold)
        intent = pred.intent

        # 1. Low-confidence safety fallback
        if pred.confidence < threshold:
            low_conf_fb = True
            fallback_reason = (
                f"confidence_below_threshold:{pred.confidence:.4f}<{threshold:.2f}"
            )
            if has_kb_scope and inventory.has_multimodal_assets:
                strategy = RetrievalStrategy.MULTIMODAL_HYBRID
                target_modalities = ["document", "table", "visual", "audio", "video"]
                act_struct = inventory.has_tables and include_structured_requested
                act_visual = inventory.has_visuals and include_visual_requested
                act_audio = inventory.has_audio and include_audio_requested
                act_video = inventory.has_video and include_video_requested
            else:
                strategy = RetrievalStrategy.HYBRID
                target_modalities = ["document", "ocr", "table"]
        else:
            # 2. High-confidence intent-driven selection
            if intent == QueryIntent.EXACT_IDENTIFIER:
                strategy = RetrievalStrategy.HYBRID
                eff_mode = "hybrid" if self._settings.hybrid_retrieval_enabled else "lexical"
                bm25_w = max(bm25_w, 1.6)
                dense_w = min(dense_w, 0.7)
                target_modalities = ["document", "ocr", "table"]
                act_audio = (feats.has_audio_cue or sole_audio_kb) and (
                    not has_kb_scope or inventory.has_audio
                )
                act_video = (feats.has_video_cue or sole_video_kb) and (
                    not has_kb_scope or inventory.has_video
                )
            elif intent == QueryIntent.NUMERICAL_ANALYTICS:
                if has_kb_scope and not inventory.has_tables:
                    inv_adjusted = True
                    inv_reason = "kb_has_no_structured_tables"
                    strategy = RetrievalStrategy.HYBRID
                    target_modalities = ["document", "ocr"]
                else:
                    strategy = RetrievalStrategy.STRUCTURED_ANALYTICS
                    target_modalities = ["table", "document"]
                    act_struct = include_structured_requested
            elif intent == QueryIntent.VISUAL_SEARCH:
                if has_kb_scope and not inventory.has_visuals:
                    inv_adjusted = True
                    inv_reason = "kb_has_no_visual_assets"
                    strategy = RetrievalStrategy.HYBRID
                    target_modalities = ["document", "ocr"]
                else:
                    strategy = RetrievalStrategy.VISUAL_RETRIEVAL
                    target_modalities = ["visual", "ocr"]
                    act_visual = include_visual_requested
            elif intent == QueryIntent.AUDIO_TEMPORAL:
                if has_kb_scope and not inventory.has_audio and not inventory.has_video:
                    inv_adjusted = True
                    inv_reason = "kb_has_no_audio_assets"
                    strategy = RetrievalStrategy.HYBRID
                    target_modalities = ["document", "ocr"]
                else:
                    strategy = RetrievalStrategy.AUDIO_RETRIEVAL
                    target_modalities = ["audio_transcript"]
                    act_audio = include_audio_requested and (
                        not has_kb_scope or inventory.has_audio
                    )
                    act_video = (
                        include_video_requested
                        and has_kb_scope
                        and not inventory.has_audio
                        and inventory.has_video
                    )
            elif intent == QueryIntent.VIDEO_TEMPORAL:
                if has_kb_scope and not inventory.has_video:
                    inv_adjusted = True
                    inv_reason = "kb_has_no_video_assets"
                    if inventory.has_visuals and include_visual_requested:
                        strategy = RetrievalStrategy.VISUAL_RETRIEVAL
                        target_modalities = ["visual", "ocr"]
                        act_visual = True
                    elif inventory.has_audio and include_audio_requested:
                        strategy = RetrievalStrategy.AUDIO_RETRIEVAL
                        target_modalities = ["audio_transcript"]
                        act_audio = True
                    else:
                        strategy = RetrievalStrategy.HYBRID
                        target_modalities = ["document", "ocr"]
                else:
                    strategy = RetrievalStrategy.VIDEO_RETRIEVAL
                    target_modalities = ["video_transcript", "video_ocr", "video_frame"]
                    act_video = include_video_requested
            elif intent == QueryIntent.COMPARATIVE_SYNTHESIS:
                if not has_kb_scope or inventory.has_multimodal_assets:
                    strategy = RetrievalStrategy.MULTIMODAL_HYBRID
                    target_modalities = ["document", "table", "visual", "audio", "video"]
                    act_struct = include_structured_requested and (
                        not has_kb_scope or inventory.has_tables
                    )
                    act_visual = include_visual_requested and (
                        not has_kb_scope or inventory.has_visuals
                    )
                    act_audio = include_audio_requested and (
                        not has_kb_scope or inventory.has_audio
                    )
                    act_video = include_video_requested and (
                        not has_kb_scope or inventory.has_video
                    )
                else:
                    strategy = RetrievalStrategy.HYBRID
                    target_modalities = ["document", "ocr"]
            elif intent == QueryIntent.FACTUAL_LOOKUP:
                strategy = RetrievalStrategy.HYBRID
                bm25_w = max(bm25_w, 1.2)
                dense_w = max(dense_w, 1.0)
                target_modalities = ["document", "ocr", "table"]
                act_struct = include_structured_requested and (
                    not has_kb_scope or inventory.has_tables
                )
            else:
                # GENERAL_SEMANTIC
                strategy = RetrievalStrategy.HYBRID
                dense_w = max(dense_w, 1.2)
                bm25_w = min(bm25_w, 0.85)
                target_modalities = ["document", "ocr"]
                act_struct = (
                    include_structured_requested
                    and feats.has_math_or_aggregation
                    and (not has_kb_scope or inventory.has_tables)
                )

            # Activate cue-matching or single-modality media channels when assets exist in target KB
            if (
                (feats.has_visual_cue or sole_visual_kb)
                and include_visual_requested
                and (not has_kb_scope or inventory.has_visuals)
            ):
                act_visual = True
            if (
                (feats.has_audio_cue or sole_audio_kb)
                and include_audio_requested
                and (not has_kb_scope or inventory.has_audio)
            ):
                act_audio = True
            if (
                (feats.has_video_cue or sole_video_kb)
                and include_video_requested
                and (not has_kb_scope or inventory.has_video)
            ):
                act_video = True

        # Respect caller explicit modality opt-outs
        if not include_structured_requested:
            act_struct = False
        if not include_visual_requested:
            act_visual = False
        if not include_audio_requested:
            act_audio = False
        if not include_video_requested:
            act_video = False

        # 3. ResourceGuard pressure awareness & graceful degradation
        res_degraded = False
        deg_reason: str | None = None
        pressured, press_reason = self._check_resource_pressure()
        if pressured:
            res_degraded = True
            deg_reason = press_reason
            eff_mode = "lexical"
            # Preserve lightweight SQLite analytics when already structured, otherwise LEXICAL_ONLY
            if strategy != RetrievalStrategy.STRUCTURED_ANALYTICS:
                strategy = RetrievalStrategy.LEXICAL_ONLY
            act_visual = False
            act_audio = False
            act_video = False
            rec_top_k = min(rec_top_k, 3)
            rec_mult = 1
            target_modalities = ["document", "ocr", "table"]

        # 4. Explicit user retrieval_mode override precedence ("lexical", "dense", "hybrid")
        override_applied = False
        override_val: str | None = None
        if explicit_retrieval_mode is not None:
            norm_exp = explicit_retrieval_mode.strip().lower()
            if norm_exp in ("hybrid", "dense", "lexical"):
                override_applied = True
                override_val = norm_exp
                eff_mode = norm_exp  # type: ignore[assignment]
                if norm_exp == "lexical":
                    strategy = RetrievalStrategy.LEXICAL_ONLY
                    act_visual = False
                    act_audio = False
                    act_video = False
                elif norm_exp == "dense" and strategy in (
                    RetrievalStrategy.HYBRID,
                    RetrievalStrategy.LEXICAL_ONLY,
                ):
                    strategy = RetrievalStrategy.DENSE_ONLY

        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return RoutingDecision(
            predicted_intent=pred.intent,
            confidence=pred.confidence,
            secondary_intents=pred.secondary_intents,
            intent_probabilities=pred.probabilities,
            target_modalities=target_modalities,
            complexity=complexity,
            chosen_strategy=strategy,
            effective_retrieval_mode=eff_mode,
            recommended_top_k=rec_top_k,
            recommended_candidate_multiplier=rec_mult,
            recommended_dense_weight=dense_w,
            recommended_bm25_weight=bm25_w,
            activate_structured=act_struct,
            activate_visual=act_visual,
            activate_audio=act_audio,
            activate_video=act_video,
            low_confidence_fallback=low_conf_fb,
            override_applied=override_applied,
            override_mode=override_val,
            resource_degraded=res_degraded,
            degradation_reason=deg_reason,
            fallback_reason=fallback_reason,
            inventory_adjusted=inv_adjusted,
            inventory_adjustment_reason=inv_reason,
            kb_inventory=inventory.to_dict(),
            feature_breakdown=feats.to_dict(),
            classifier_version=pred.classifier_version,
            routing_latency_ms=total_ms,
        )
