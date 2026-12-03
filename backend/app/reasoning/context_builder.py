"""Strict context window budgeter assigning server-controlled E1..Ek identifiers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import ContextBudgetExceededError, ImageValidationError
from backend.app.providers.contracts import (
    PromptAudioEvidence,
    PromptEvidence,
    PromptStructuredEvidence,
    PromptVisualEvidence,
)
from backend.app.vision.image_preprocessor import ImagePreprocessor

_TOKEN_ESTIMATION_METHOD = "char_div_4_approx"
_MULTIMODAL_TOKEN_ESTIMATION_METHOD = "char_div_4_plus_visual_tiles"
_SCHEMA_OVERHEAD_TOKENS = 96
_EVIDENCE_METADATA_TOKENS = 24
_VISUAL_BASE_TOKENS = 85
_VISUAL_TILE_TOKENS = 220
_TURN_OVERHEAD_TOKENS = 8


@dataclass(frozen=True)
class BuiltContext:
    """Token-budgeted evidence bundle and bounded conversation turns ready for generation."""

    evidences: list[PromptEvidence]
    evidence_map: dict[str, dict[str, Any]]
    conversation_history: list[dict[str, str]]
    estimated_input_tokens: int
    total_context_chars: int
    token_estimation_method: str = _TOKEN_ESTIMATION_METHOD
    warnings: list[str] = field(default_factory=list)
    visual_evidences: list[PromptVisualEvidence] = field(default_factory=list)
    visual_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    visual_payload_bytes: int = 0
    structured_evidences: list[PromptStructuredEvidence] = field(default_factory=list)
    structured_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    structured_payload_bytes: int = 0
    audio_evidences: list[PromptAudioEvidence] = field(default_factory=list)
    audio_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    audio_payload_bytes: int = 0

    @property
    def combined_evidence_map(self) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = dict(self.evidence_map)
        for vid, vitem in self.visual_evidence_map.items():
            annotated = dict(vitem)
            annotated.setdefault(
                "text",
                vitem.get("ocr_text_preview")
                or vitem.get("nearby_text")
                or f"Visual asset {vitem.get('source_filename', vid)}",
            )
            annotated["modality"] = "visual"
            merged[vid] = annotated
        for tid, titem in self.structured_evidence_map.items():
            annotated = dict(titem)
            annotated.setdefault(
                "text",
                titem.get("schema_summary") or f"Structured table {titem.get('table_name', tid)}",
            )
            annotated["modality"] = "structured"
            merged[tid] = annotated
        for aid, aitem in self.audio_evidence_map.items():
            annotated = dict(aitem)
            annotated["modality"] = "audio_transcript"
            merged[aid] = annotated
        return merged


class ContextBuilder:
    """Assigns deterministic E1..Ek IDs and enforces strict token/char limits on ALL items."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _approx_tokens(text: str) -> int:
        cleaned = (text or "").strip()
        return max(1, (len(cleaned) + 3) // 4) if cleaned else 0

    def build(
        self,
        *,
        question: str,
        selected_candidates: list[dict[str, Any]],
        recent_messages: list[dict[str, str]],
        system_instructions: str,
        selected_visual_candidates: list[dict[str, Any]] | None = None,
        selected_structured_candidates: list[dict[str, Any]] | None = None,
        selected_audio_candidates: list[dict[str, Any]] | None = None,
    ) -> BuiltContext:
        budget = self._settings.generation_max_input_tokens
        max_chars = self._settings.rag_max_context_chars
        reserved_base = (
            self._approx_tokens(system_instructions)
            + self._approx_tokens(question)
            + _SCHEMA_OVERHEAD_TOKENS
        )
        if reserved_base >= budget:
            raise ContextBudgetExceededError(
                "Question and system overhead exceed configured input token budget.",
                details={
                    "estimated_overhead_tokens": reserved_base,
                    "budget_tokens": budget,
                    "token_estimation_method": _TOKEN_ESTIMATION_METHOD,
                },
            )

        used_tokens = reserved_base
        used_chars = 0
        warnings: list[str] = []

        # 1. Include bounded evidence passages strictly checking EVERY item including the first (E1)
        prompt_evidences: list[PromptEvidence] = []
        evidence_map: dict[str, dict[str, Any]] = {}
        next_idx = 1
        skipped_oversized = 0

        for item in selected_candidates:
            ev_text = str(item["text"])
            ev_tokens = self._approx_tokens(ev_text) + _EVIDENCE_METADATA_TOKENS
            ev_chars = len(ev_text)

            if (used_tokens + ev_tokens > budget) or (used_chars + ev_chars > max_chars):
                skipped_oversized += 1
                warnings.append(
                    f"Skipped evidence from '{item.get('source_filename')}' to stay within "
                    f"{budget} estimated input tokens / {max_chars} chars."
                )
                continue

            ev_id = f"E{next_idx}"
            next_idx += 1
            used_tokens += ev_tokens
            used_chars += ev_chars
            pe = PromptEvidence(
                evidence_id=ev_id,
                source_id=str(item["source_id"]),
                chunk_id=str(item["chunk_id"]),
                source_filename=str(item["source_filename"]),
                content_generation=int(item["content_generation"]),
                chunk_content_hash=str(item.get("chunk_content_hash") or ""),
                text=ev_text,
                score=float(item["score"]),
                page_number=item.get("page_number"),
                heading_path=list(item.get("heading_path") or []),
                line_start=item.get("line_start"),
                line_end=item.get("line_end"),
            )
            prompt_evidences.append(pe)
            evidence_map[ev_id] = item

        visual_cands = list(selected_visual_candidates or [])
        prompt_visual_evidences: list[PromptVisualEvidence] = []
        visual_evidence_map: dict[str, dict[str, Any]] = {}
        visual_payload_bytes = 0
        max_visual_items = self._settings.multimodal_max_visual_evidence
        max_payload_bytes = self._settings.multimodal_external_max_payload_bytes
        max_per_image_bytes = self._settings.multimodal_external_max_image_bytes
        preprocessor = ImagePreprocessor(self._settings)
        next_v_idx = 1

        for vitem in visual_cands[:max_visual_items]:
            deriv_rel = str(vitem.get("derivative_storage_reference") or "")
            try:
                deriv_path = preprocessor.verify_managed_derivative(
                    deriv_rel,
                    expected_sha256=vitem.get("derivative_sha256"),
                    expected_byte_size=vitem.get("derivative_byte_size"),
                )
            except ImageValidationError as exc:
                warnings.append(
                    f"Excluded visual evidence '{vitem.get('source_filename')}' ({exc.message})."
                )
                continue
            deriv_size = deriv_path.stat().st_size
            if deriv_size > max_per_image_bytes or (
                visual_payload_bytes + deriv_size > max_payload_bytes
            ):
                warnings.append(
                    f"Excluded oversized visual derivative '{vitem.get('source_filename')}' "
                    f"({deriv_size} bytes) to stay within visual payload ceiling."
                )
                continue

            # Scale image token estimate cleanly by derived bounded dimensions (<=768 px)
            raw_w = max(1, int(vitem.get("width") or 512))
            raw_h = max(1, int(vitem.get("height") or 512))
            max_side = self._settings.visual_derivative_max_side
            scale = min(1.0, max_side / float(max(raw_w, raw_h)))
            dw = max(1, int(round(raw_w * scale)))
            dh = max(1, int(round(raw_h * scale)))
            tiles = max(1, math.ceil(dw / 512.0)) * max(1, math.ceil(dh / 512.0))
            ocr_prev = (vitem.get("ocr_text_preview") or "").strip()
            v_tokens = (
                _VISUAL_BASE_TOKENS
                + (tiles * _VISUAL_TILE_TOKENS)
                + _EVIDENCE_METADATA_TOKENS
                + self._approx_tokens(ocr_prev)
            )
            if used_tokens + v_tokens > budget:
                warnings.append(
                    f"Skipped visual evidence '{vitem.get('source_filename')}' due to token budget."
                )
                continue

            vid = f"V{next_v_idx}"
            next_v_idx += 1
            used_tokens += v_tokens
            visual_payload_bytes += deriv_size
            pve = PromptVisualEvidence(
                evidence_id=vid,
                visual_asset_id=str(vitem["visual_asset_id"]),
                source_id=str(vitem["source_id"]),
                source_filename=str(vitem["source_filename"]),
                asset_type=str(vitem.get("asset_type") or "STANDALONE_IMAGE"),
                media_type="image/png",
                width=raw_w,
                height=raw_h,
                content_generation=int(vitem["content_generation"]),
                visual_index_generation=int(vitem["visual_index_generation"]),
                image_hash=str(vitem.get("image_hash") or ""),
                score=float(vitem["score"]),
                derivative_storage_reference=deriv_rel,
                page_number=vitem.get("page_number"),
                bounding_box=vitem.get("bounding_box"),
                coordinate_space=str(vitem.get("coordinate_space") or "IMAGE_PIXELS"),
                ocr_text_preview=ocr_prev or None,
                nearby_text=vitem.get("nearby_text"),
                model_revision=str(vitem.get("model_revision") or ""),
            )
            prompt_visual_evidences.append(pve)
            visual_evidence_map[vid] = vitem

        struct_cands = list(selected_structured_candidates or [])
        prompt_struct_evidences: list[PromptStructuredEvidence] = []
        struct_evidence_map: dict[str, dict[str, Any]] = {}
        struct_payload_bytes = 0
        max_struct_tables = self._settings.structured_max_tables_in_rag
        max_struct_bytes = self._settings.structured_external_max_payload_bytes
        next_t_idx = 1

        for titem in struct_cands[:max_struct_tables]:
            raw_sum = dict(titem.get("computed_summary") or {})
            prompt_sum = {
                k: v
                for k, v in raw_sum.items()
                if k not in ("null_policy", "lineage")
            }
            comp_payload = json.dumps(
                {
                    "schema_summary": titem.get("schema_summary"),
                    "computed_summary": prompt_sum,
                    "computed_rows": (titem.get("computed_rows") or [])[:15],
                    "sample_rows": (titem.get("sample_rows") or [])[:5],
                },
                ensure_ascii=False,
            )
            t_bytes = len(comp_payload.encode("utf-8"))
            t_tokens = self._approx_tokens(comp_payload) + _EVIDENCE_METADATA_TOKENS
            if used_tokens + t_tokens > budget:
                warnings.append(
                    f"Skipped structured table '{titem.get('table_name')}' due to token budget."
                )
                continue
            if struct_payload_bytes + t_bytes > max_struct_bytes:
                warnings.append(
                    f"Excluded structured table '{titem.get('table_name')}' to stay within "
                    f"{max_struct_bytes} byte structured payload cap."
                )
                continue
            tid = f"T{next_t_idx}"
            next_t_idx += 1
            used_tokens += t_tokens
            struct_payload_bytes += t_bytes
            pse = PromptStructuredEvidence(
                evidence_id=tid,
                table_id=str(titem["table_id"]),
                source_id=str(titem["source_id"]),
                source_filename=str(titem["source_filename"]),
                table_name=str(titem["table_name"]),
                content_generation=int(titem["content_generation"]),
                index_generation=int(titem.get("index_generation", titem["content_generation"])),
                row_count=int(titem.get("row_count") or 0),
                column_count=int(titem.get("column_count") or 0),
                score=float(titem.get("score") or 1.0),
                sheet_name=titem.get("sheet_name"),
                source_page_number=titem.get("source_page_number"),
                extraction_method=str(titem.get("extraction_method") or "CSV_PARSER"),
                schema_summary=str(titem.get("schema_summary") or ""),
                sample_rows=list(titem.get("sample_rows") or [])[:5],
                query_run_id=titem.get("query_run_id"),
                query_plan=titem.get("query_plan"),
                computed_summary=dict(titem.get("computed_summary") or {}),
                computed_rows=list(titem.get("computed_rows") or [])[:15],
                cell_citations=list(titem.get("cell_citations") or [])[:12],
            )
            prompt_struct_evidences.append(pse)
            struct_evidence_map[tid] = titem

        audio_cands = list(selected_audio_candidates or [])
        prompt_audio_evidences: list[PromptAudioEvidence] = []
        audio_evidence_map: dict[str, dict[str, Any]] = {}
        audio_payload_bytes = 0
        max_audio_items = self._settings.rag_max_audio_evidence
        max_audio_bytes = self._settings.audio_external_max_payload_bytes
        next_a_idx = 1

        for aitem in audio_cands[:max_audio_items]:
            atext = str(aitem.get("text") or "").strip()
            if not atext:
                continue
            apayload = json.dumps(
                {
                    "source_filename": aitem.get("source_filename"),
                    "display_range": aitem.get("display_range"),
                    "start_ms": aitem.get("start_ms"),
                    "end_ms": aitem.get("end_ms"),
                    "language": aitem.get("language"),
                    "text": atext,
                },
                ensure_ascii=False,
            )
            a_bytes = len(apayload.encode("utf-8"))
            a_tokens = self._approx_tokens(atext) + _EVIDENCE_METADATA_TOKENS
            a_chars = len(atext)
            if (used_tokens + a_tokens > budget) or (used_chars + a_chars > max_chars):
                warnings.append(
                    f"Skipped audio excerpt '{aitem.get('source_filename')}' "
                    f"({aitem.get('display_range')}) to respect token/char budget."
                )
                continue
            if audio_payload_bytes + a_bytes > max_audio_bytes:
                warnings.append(
                    f"Excluded audio excerpt '{aitem.get('source_filename')}' to stay within "
                    f"{max_audio_bytes} byte external audio transcript payload cap."
                )
                continue
            aid = f"A{next_a_idx}"
            next_a_idx += 1
            used_tokens += a_tokens
            used_chars += a_chars
            audio_payload_bytes += a_bytes
            pae = PromptAudioEvidence(
                evidence_id=aid,
                audio_asset_id=str(aitem["audio_asset_id"]),
                transcript_id=str(aitem["audio_transcript_id"]),
                source_id=str(aitem["source_id"]),
                chunk_id=aitem.get("chunk_id"),
                source_filename=str(aitem["source_filename"]),
                content_generation=int(aitem["content_generation"]),
                index_generation=int(
                    aitem.get("active_index_generation", aitem["content_generation"])
                ),
                content_hash=str(
                    aitem.get("chunk_content_hash") or aitem.get("audio_transcript_id") or ""
                ),
                start_ms=int(aitem.get("start_ms") or 0),
                end_ms=int(aitem.get("end_ms") or 0),
                display_range=str(aitem.get("display_range") or "00:00\u201300:00"),
                text=atext,
                score=float(aitem.get("score") or 0.0),
                segment_ids=list(aitem.get("audio_segment_ids") or []),
                language=aitem.get("language"),
                model_id=aitem.get("model_id"),
                model_revision=aitem.get("model_revision"),
                timing_provenance=aitem.get("timing_provenance"),
                processing_completeness=str(aitem.get("processing_completeness") or "FULL"),
            )
            prompt_audio_evidences.append(pae)
            audio_evidence_map[aid] = aitem

        token_method = (
            _MULTIMODAL_TOKEN_ESTIMATION_METHOD
            if prompt_visual_evidences
            else _TOKEN_ESTIMATION_METHOD
        )

        if (selected_candidates or visual_cands or struct_cands or audio_cands) and not (
            prompt_evidences
            or prompt_visual_evidences
            or prompt_struct_evidences
            or prompt_audio_evidences
        ):
            raise ContextBudgetExceededError(
                "All retrieved evidence passages exceed the configured input context budget.",
                details={
                    "candidates_count": len(selected_candidates),
                    "visual_candidates_count": len(visual_cands),
                    "budget_tokens": budget,
                    "max_context_chars": max_chars,
                    "estimated_base_tokens": reserved_base,
                    "token_estimation_method": token_method,
                },
            )

        # 2. Include bounded recent completed turns within remaining input token budget
        max_turns = self._settings.rag_max_conversation_turns
        candidate_turns = recent_messages[-max_turns:] if max_turns > 0 else []
        selected_turns: list[dict[str, str]] = []
        for turn in reversed(candidate_turns):
            turn_text = (turn.get("content") or "").strip()
            if not turn_text:
                continue
            turn_tokens = self._approx_tokens(turn_text) + _TURN_OVERHEAD_TOKENS
            if used_tokens + turn_tokens > budget:
                warnings.append("Truncated older conversation history to respect token budget.")
                break
            used_tokens += turn_tokens
            selected_turns.append({"role": turn["role"], "content": turn_text})
        selected_turns.reverse()

        return BuiltContext(
            evidences=prompt_evidences,
            evidence_map=evidence_map,
            conversation_history=selected_turns,
            estimated_input_tokens=used_tokens,
            total_context_chars=used_chars,
            token_estimation_method=token_method,
            warnings=list(dict.fromkeys(warnings)),
            visual_evidences=prompt_visual_evidences,
            visual_evidence_map=visual_evidence_map,
            visual_payload_bytes=visual_payload_bytes,
            structured_evidences=prompt_struct_evidences,
            structured_evidence_map=struct_evidence_map,
            structured_payload_bytes=struct_payload_bytes,
            audio_evidences=prompt_audio_evidences,
            audio_evidence_map=audio_evidence_map,
            audio_payload_bytes=audio_payload_bytes,
        )
