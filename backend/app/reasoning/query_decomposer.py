"""Deterministic, inventory-aware cross-modal query decomposition (zero neural load)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.reasoning.multimodal_contracts import SubQueryStep
from backend.app.routing.contracts import KBInventorySnapshot

_MODALITY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "table",
        ("table", "spreadsheet", "csv", "xlsx", "tsv", "rows", "column", "ledger", "kpi", "budget"),
    ),
    (
        "document",
        ("pdf", "document", "report", "specification", "brief", "notes", "policy", "manual"),
    ),
    (
        "visual",
        ("image", "diagram", "flowchart", "screenshot", "figure", "slide", "chart", "png", "ocr"),
    ),
    (
        "audio",
        (
            "audio",
            "lecture",
            "podcast",
            "recording",
            "speaker",
            "spoken",
            "voicemail",
            "transcript",
        ),
    ),
    (
        "video",
        ("video", "footage", "keyframe", "frame", "clip", "on-screen", "screen", "mp4"),
    ),
    (
        "graph",
        ("depend", "connect", "path", "relationship", "indirectly", "chain", "link"),
    ),
)

_VERIFICATION_CUES = re.compile(
    r"\b(?:verify|corroborate|confirm|contradict|conflict|mismatch|disagree|"
    r"consistent|reconcile|compare|contrast|versus|vs|supports?|cross-check)\b",
    re.I,
)
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:;|\band\b|\bversus\b|\bvs\.?\b|\bwhile\b)\s*", re.I)


@dataclass(frozen=True)
class DecompositionPlan:
    is_cross_modal: bool
    requires_verification: bool
    sub_queries: list[SubQueryStep]
    requested_modalities: list[str]
    missing_modalities: list[str]
    entity_seeds: list[str]


class QueryDecomposer:
    """Decomposes comparative or verification queries cleanly within KB inventory bounds."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        entity_extractor: EntityExtractor | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._entity_extractor = entity_extractor or EntityExtractor()

    def decompose(
        self,
        *,
        query: str,
        inventory: KBInventorySnapshot | None = None,
    ) -> DecompositionPlan:
        cleaned = (query or "").strip()
        if not cleaned:
            return DecompositionPlan(
                is_cross_modal=False,
                requires_verification=False,
                sub_queries=[],
                requested_modalities=[],
                missing_modalities=[],
                entity_seeds=[],
            )

        low = cleaned.lower()
        seeds = self._entity_extractor.extract_query_candidates(cleaned)[:8]
        requires_verif = bool(_VERIFICATION_CUES.search(cleaned))

        mentioned_mods: list[str] = []
        for mod_name, kws in _MODALITY_CUES:
            if any(re.search(rf"\b{re.escape(k)}s?\b", low) for k in kws):
                mentioned_mods.append(mod_name)

        # Always include document/text when verification asks about claims without naming format
        if requires_verif and "document" not in mentioned_mods:
            mentioned_mods.insert(0, "document")

        if not mentioned_mods:
            mentioned_mods = ["document"]

        max_sub = max(1, int(self._settings.cross_modal_max_subqueries))
        clauses = [c.strip(" .?!") for c in _CLAUSE_SPLIT_RE.split(cleaned) if c.strip(" .?!")]
        if not clauses:
            clauses = [cleaned]

        def _is_available(mod: str) -> tuple[bool, str | None]:
            if inventory is None:
                return True, None
            if mod == "table" and not inventory.has_tables:
                return False, "kb_has_no_structured_tables"
            if mod == "visual" and not inventory.has_visuals:
                return False, "kb_has_no_visual_assets"
            if mod == "audio" and not inventory.has_audio:
                return False, "kb_has_no_audio_assets"
            if mod == "video" and not inventory.has_video:
                return False, "kb_has_no_video_assets"
            if mod == "document" and not inventory.has_text_chunks and not inventory.has_visuals:
                return False, "kb_has_no_text_chunks"
            return True, None

        steps: list[SubQueryStep] = []
        missing_mods: list[str] = []

        # Include inventory-present extra modalities on general verification queries
        candidate_mods = list(mentioned_mods)
        if requires_verif and inventory is not None:
            for extra_mod, avail in (
                ("table", inventory.has_tables),
                ("visual", inventory.has_visuals),
                ("audio", inventory.has_audio),
                ("video", inventory.has_video),
            ):
                if avail and extra_mod not in candidate_mods:
                    candidate_mods.append(extra_mod)

        for mod in candidate_mods:
            avail, skip_reason = _is_available(mod)
            if not avail:
                if mod in mentioned_mods:
                    missing_mods.append(mod)
                continue
            if len(steps) >= max_sub:
                break
            matching_clause = next(
                (
                    cl
                    for cl in clauses
                    if any(
                        kw in cl.lower()
                        for mod_k, kws in _MODALITY_CUES
                        if mod_k == mod
                        for kw in kws
                    )
                ),
                cleaned,
            )
            steps.append(
                SubQueryStep(
                    step_index=len(steps) + 1,
                    target_modality=mod,
                    sub_query=matching_clause,
                    entity_seeds=seeds,
                    priority=1 if mod in mentioned_mods else 2,
                    activated=True,
                    skipped_reason=None,
                )
            )

        is_cm = bool(len(mentioned_mods) >= 2 or requires_verif or len(steps) >= 2)
        return DecompositionPlan(
            is_cross_modal=is_cm,
            requires_verification=requires_verif,
            sub_queries=steps,
            requested_modalities=mentioned_mods,
            missing_modalities=missing_mods,
            entity_seeds=seeds,
        )
