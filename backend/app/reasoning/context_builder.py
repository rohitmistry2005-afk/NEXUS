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
    PromptVideoFrameEvidence,
    PromptVideoOcrEvidence,
    PromptVideoSpeechEvidence,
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
    video_frame_evidences: list[PromptVideoFrameEvidence] = field(default_factory=list)
    video_frame_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    video_frame_payload_bytes: int = 0
    video_speech_evidences: list[PromptVideoSpeechEvidence] = field(default_factory=list)
    video_speech_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    video_ocr_evidences: list[PromptVideoOcrEvidence] = field(default_factory=list)
    video_ocr_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    video_text_payload_bytes: int = 0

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
        for fid, fitem in self.video_frame_evidence_map.items():
            annotated = dict(fitem)
            annotated.setdefault(
                "text",
                fitem.get("ocr_text_preview")
                or (
                    f"Video frame #{fitem.get('frame_index', 0)} at "
                    f"{fitem.get('display_timestamp')}"
                ),
            )
            annotated["modality"] = "video_frame"
            merged[fid] = annotated
        for sid, sitem in self.video_speech_evidence_map.items():
            annotated = dict(sitem)
            annotated["modality"] = "video_transcript"
            merged[sid] = annotated
        for oid, oitem in self.video_ocr_evidence_map.items():
            annotated = dict(oitem)
            annotated["modality"] = "video_ocr"
            merged[oid] = annotated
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
        selected_video_frame_candidates: list[dict[str, Any]] | None = None,
        selected_video_speech_candidates: list[dict[str, Any]] | None = None,
        selected_video_ocr_candidates: list[dict[str, Any]] | None = None,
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

        # Phase 9: Video Keyframes (F#), Video Speech (S#), and Video Frame OCR (O#)
        vf_cands = list(selected_video_frame_candidates or [])
        prompt_vframe_evidences: list[PromptVideoFrameEvidence] = []
        vframe_evidence_map: dict[str, dict[str, Any]] = {}
        vframe_payload_bytes = 0
        hard_cap = int(self._settings.multimodal_hard_max_visual_evidence)
        max_vf_items = min(
            int(self._settings.video_rag_max_frame_evidence),
            max(0, hard_cap - len(prompt_visual_evidences)),
        )
        next_f_idx = 1
        for fitem in vf_cands[:max_vf_items]:
            deriv_rel = str(fitem.get("derivative_storage_reference") or "")
            try:
                deriv_path = preprocessor.verify_managed_derivative(
                    deriv_rel,
                    expected_sha256=fitem.get("derivative_sha256"),
                    expected_byte_size=fitem.get("derivative_byte_size"),
                )
            except ImageValidationError as exc:
                warnings.append(
                    f"Excluded video frame '{fitem.get('source_filename')}' ({exc.message})."
                )
                continue
            deriv_size = deriv_path.stat().st_size
            if deriv_size > max_per_image_bytes or (
                visual_payload_bytes + vframe_payload_bytes + deriv_size > max_payload_bytes
            ):
                warnings.append(
                    f"Excluded video frame '{fitem.get('source_filename')}' ({deriv_size} bytes) "
                    "to stay within combined visual payload byte limit."
                )
                continue
            raw_w = max(1, int(fitem.get("width") or 512))
            raw_h = max(1, int(fitem.get("height") or 512))
            max_side = self._settings.visual_derivative_max_side
            scale = min(1.0, max_side / float(max(raw_w, raw_h)))
            dw = max(1, int(round(raw_w * scale)))
            dh = max(1, int(round(raw_h * scale)))
            tiles = max(1, math.ceil(dw / 512.0)) * max(1, math.ceil(dh / 512.0))
            ocr_prev = (fitem.get("ocr_text_preview") or "").strip()
            f_tokens = (
                _VISUAL_BASE_TOKENS
                + (tiles * _VISUAL_TILE_TOKENS)
                + _EVIDENCE_METADATA_TOKENS
                + self._approx_tokens(ocr_prev)
            )
            if used_tokens + f_tokens > budget:
                warnings.append(
                    f"Skipped video frame '{fitem.get('source_filename')}' due to token budget."
                )
                continue
            fid = f"F{next_f_idx}"
            next_f_idx += 1
            used_tokens += f_tokens
            vframe_payload_bytes += deriv_size
            ts_ms = int(fitem.get("timestamp_ms") or fitem.get("video_timestamp_ms") or 0)
            pvfe = PromptVideoFrameEvidence(
                evidence_id=fid,
                video_asset_id=str(fitem["video_asset_id"]),
                video_frame_id=str(fitem["video_frame_id"]),
                visual_asset_id=fitem.get("visual_asset_id"),
                source_id=str(fitem["source_id"]),
                source_filename=str(fitem["source_filename"]),
                frame_index=int(fitem.get("frame_index") or 0),
                timestamp_ms=ts_ms,
                display_timestamp=str(fitem.get("display_timestamp") or "00:00"),
                media_type="image/png",
                width=raw_w,
                height=raw_h,
                content_generation=int(fitem["content_generation"]),
                visual_index_generation=int(
                    fitem.get("visual_index_generation", fitem["content_generation"])
                ),
                image_hash=str(fitem.get("image_hash") or ""),
                score=float(fitem.get("score") or 0.0),
                derivative_storage_reference=deriv_rel,
                extraction_reason=str(fitem.get("extraction_reason") or "interval"),
                ocr_text_preview=ocr_prev[:400] if ocr_prev else None,
                timing_provenance=fitem.get("timing_provenance"),
                model_revision=str(fitem.get("model_revision") or ""),
            )
            prompt_vframe_evidences.append(pvfe)
            vframe_evidence_map[fid] = fitem

        vs_cands = list(selected_video_speech_candidates or [])
        prompt_vspeech_evidences: list[PromptVideoSpeechEvidence] = []
        vspeech_evidence_map: dict[str, dict[str, Any]] = {}
        video_text_payload_bytes = 0
        max_vs_items = int(self._settings.video_rag_max_speech_evidence)
        max_vtext_bytes = int(self._settings.video_external_max_payload_bytes)
        next_s_idx = 1
        for sitem in vs_cands[:max_vs_items]:
            stext = str(sitem.get("text") or "").strip()
            if not stext:
                continue
            spayload = json.dumps(
                {
                    "source_filename": sitem.get("source_filename"),
                    "display_range": sitem.get("display_range"),
                    "start_ms": sitem.get("start_ms"),
                    "end_ms": sitem.get("end_ms"),
                    "language": sitem.get("language"),
                    "text": stext,
                },
                ensure_ascii=False,
            )
            s_bytes = len(spayload.encode("utf-8"))
            s_tokens = self._approx_tokens(stext) + _EVIDENCE_METADATA_TOKENS
            if (used_tokens + s_tokens > budget) or (used_chars + len(stext) > max_chars):
                warnings.append("Skipped video speech excerpt to respect token/char budget.")
                continue
            if video_text_payload_bytes + s_bytes > max_vtext_bytes:
                warnings.append("Excluded video speech excerpt to respect video text byte limit.")
                continue
            sid = f"S{next_s_idx}"
            next_s_idx += 1
            used_tokens += s_tokens
            used_chars += len(stext)
            video_text_payload_bytes += s_bytes
            pvse = PromptVideoSpeechEvidence(
                evidence_id=sid,
                video_asset_id=str(sitem["video_asset_id"]),
                audio_asset_id=str(sitem["audio_asset_id"]),
                transcript_id=str(sitem["audio_transcript_id"]),
                source_id=str(sitem["source_id"]),
                chunk_id=sitem.get("chunk_id"),
                source_filename=str(sitem["source_filename"]),
                content_generation=int(sitem["content_generation"]),
                index_generation=int(
                    sitem.get("active_index_generation", sitem["content_generation"])
                ),
                content_hash=str(sitem.get("chunk_content_hash") or ""),
                start_ms=int(sitem.get("start_ms") or 0),
                end_ms=int(sitem.get("end_ms") or 0),
                display_range=str(sitem.get("display_range") or "00:00\u201300:00"),
                text=stext,
                score=float(sitem.get("score") or 0.0),
                segment_ids=list(sitem.get("audio_segment_ids") or []),
                language=sitem.get("language"),
                model_id=sitem.get("model_id"),
                model_revision=sitem.get("model_revision"),
                timing_provenance=sitem.get("timing_provenance"),
                processing_completeness=str(sitem.get("processing_completeness") or "COMPLETE"),
            )
            prompt_vspeech_evidences.append(pvse)
            vspeech_evidence_map[sid] = sitem

        vo_cands = list(selected_video_ocr_candidates or [])
        prompt_vocr_evidences: list[PromptVideoOcrEvidence] = []
        vocr_evidence_map: dict[str, dict[str, Any]] = {}
        max_vo_items = int(self._settings.video_rag_max_ocr_evidence)
        next_o_idx = 1
        for oitem in vo_cands[:max_vo_items]:
            otext = str(oitem.get("text") or "").strip()
            if not otext:
                continue
            opayload = json.dumps(
                {
                    "source_filename": oitem.get("source_filename"),
                    "display_timestamp": oitem.get("display_timestamp"),
                    "frame_index": oitem.get("frame_index"),
                    "text": otext,
                },
                ensure_ascii=False,
            )
            o_bytes = len(opayload.encode("utf-8"))
            o_tokens = self._approx_tokens(otext) + _EVIDENCE_METADATA_TOKENS
            if (used_tokens + o_tokens > budget) or (used_chars + len(otext) > max_chars):
                warnings.append("Skipped video OCR excerpt to respect token/char budget.")
                continue
            if video_text_payload_bytes + o_bytes > max_vtext_bytes:
                warnings.append("Excluded video OCR excerpt to respect video text byte limit.")
                continue
            oid = f"O{next_o_idx}"
            next_o_idx += 1
            used_tokens += o_tokens
            used_chars += len(otext)
            video_text_payload_bytes += o_bytes
            ts_ms = int(oitem.get("timestamp_ms") or oitem.get("video_timestamp_ms") or 0)
            pvoe = PromptVideoOcrEvidence(
                evidence_id=oid,
                video_asset_id=str(oitem["video_asset_id"]),
                video_frame_id=str(oitem["video_frame_id"]),
                frame_index=int(oitem.get("frame_index") or 0),
                source_id=str(oitem["source_id"]),
                chunk_id=oitem.get("chunk_id"),
                source_filename=str(oitem["source_filename"]),
                content_generation=int(oitem["content_generation"]),
                index_generation=int(
                    oitem.get("active_index_generation", oitem["content_generation"])
                ),
                content_hash=str(oitem.get("chunk_content_hash") or oitem["video_frame_id"]),
                timestamp_ms=ts_ms,
                display_timestamp=str(oitem.get("display_timestamp") or "00:00"),
                text=otext,
                score=float(oitem.get("score") or 0.0),
                visual_asset_id=oitem.get("visual_asset_id"),
                timing_provenance=oitem.get("timing_provenance"),
                processing_completeness=str(oitem.get("processing_completeness") or "COMPLETE"),
            )
            prompt_vocr_evidences.append(pvoe)
            vocr_evidence_map[oid] = oitem

        token_method = (
            _MULTIMODAL_TOKEN_ESTIMATION_METHOD
            if (prompt_visual_evidences or prompt_vframe_evidences)
            else _TOKEN_ESTIMATION_METHOD
        )

        if (
            selected_candidates
            or visual_cands
            or struct_cands
            or audio_cands
            or vf_cands
            or vs_cands
            or vo_cands
        ) and not (
            prompt_evidences
            or prompt_visual_evidences
            or prompt_struct_evidences
            or prompt_audio_evidences
            or prompt_vframe_evidences
            or prompt_vspeech_evidences
            or prompt_vocr_evidences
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
            video_frame_evidences=prompt_vframe_evidences,
            video_frame_evidence_map=vframe_evidence_map,
            video_frame_payload_bytes=vframe_payload_bytes,
            video_speech_evidences=prompt_vspeech_evidences,
            video_speech_evidence_map=vspeech_evidence_map,
            video_ocr_evidences=prompt_vocr_evidences,
            video_ocr_evidence_map=vocr_evidence_map,
            video_text_payload_bytes=video_text_payload_bytes,
        )
