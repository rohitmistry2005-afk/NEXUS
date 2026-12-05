"""Offline deterministic extractive fallback provider (zero external API or LLM weights)."""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import GenerationCancelledError
from backend.app.providers.base import GenerationProvider
from backend.app.providers.contracts import (
    GenerationRequest,
    GenerationResponse,
    ProviderAvailabilityStatus,
    StructuredClaim,
    StructuredGenerationPayload,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class LocalExtractiveProvider(GenerationProvider):
    """Produces transparent verbatim cited excerpts directly from validated retrieval evidence."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def provider_id(self) -> str:
        return "local"

    @property
    def is_external(self) -> bool:
        return False

    def validate_config(self) -> tuple[bool, str | None]:
        return True, None

    def get_availability(self) -> dict[str, Any]:
        return {
            "provider": self.provider_id,
            "is_external": False,
            "status": (
                ProviderAvailabilityStatus.AVAILABLE.value
                if self._settings.generation_enabled
                else ProviderAvailabilityStatus.DISABLED.value
            ),
            "model": None,
            "generation_mode": "extractive",
            "requires_api_key": False,
            "configured": True,
        }

    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> GenerationResponse:
        t0 = time.perf_counter()
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Local extractive generation was cancelled.")

        if (
            not request.evidences
            and not request.visual_evidences
            and not request.structured_evidences
            and not request.audio_evidences
            and not request.video_frame_evidences
            and not request.video_speech_evidences
            and not request.video_ocr_evidences
        ):
            payload = StructuredGenerationPayload(
                answer=(
                    "The selected knowledge base does not contain sufficient evidence "
                    "to answer this question reliably."
                ),
                claims=[],
                insufficient_evidence=True,
                limitations=["No eligible supporting passages were found."],
            )
            return GenerationResponse(
                content=payload.answer,
                structured_payload=payload,
                provider=self.provider_id,
                model_identifier=None,
                generation_mode="extractive",
                finish_reason="insufficient_evidence",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        q_terms = {t for t in _TOKEN_RE.findall(request.question.lower()) if len(t) > 2}
        lines: list[str] = []
        claims: list[StructuredClaim] = []
        seen_norm_excerpts: set[str] = set()

        for ev in request.evidences:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")

            excerpt = self._select_best_excerpt(ev.text, q_terms)
            norm_key = " ".join(excerpt.lower().split())
            if not excerpt or norm_key in seen_norm_excerpts:
                continue
            seen_norm_excerpts.add(norm_key)

            loc_parts = [ev.source_filename]
            if ev.page_number is not None:
                loc_parts.append(f"p. {ev.page_number}")
            elif ev.line_start is not None:
                line_label = (
                    f"L{ev.line_start}-{ev.line_end}"
                    if ev.line_end and ev.line_end != ev.line_start
                    else f"L{ev.line_start}"
                )
                loc_parts.append(line_label)
            loc_str = ", ".join(loc_parts)
            lines.append(f"[{ev.evidence_id}] ({loc_str}) {excerpt}")
            claims.append(StructuredClaim(text=excerpt[:1500], evidence_ids=[ev.evidence_id]))
            if len(claims) >= 3:
                break

        has_visual = False
        for ve in request.visual_evidences[:3]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")
            has_visual = True
            v_loc = f"{ve.source_filename}, {ve.asset_type}"
            if ve.page_number is not None:
                v_loc += f", p. {ve.page_number}"
            v_desc = f"Retrieved visual match (CLIP similarity {ve.score:.3f})"
            if ve.ocr_text_preview:
                v_desc += f"; OCR text: {ve.ocr_text_preview[:240]}"
            lines.append(f"[{ve.evidence_id}] ({v_loc}) {v_desc}")
            claims.append(StructuredClaim(text=v_desc[:1500], evidence_ids=[ve.evidence_id]))

        has_structured = False
        for te in request.structured_evidences[:3]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local structured generation was cancelled.")
            has_structured = True
            t_loc = f"{te.source_filename}, table '{te.table_name}'"
            if te.sheet_name:
                t_loc += f", sheet '{te.sheet_name}'"
            if te.source_page_number is not None:
                t_loc += f", p. {te.source_page_number}"
            summary = te.computed_summary or {}
            metrics = summary.get("exact_metrics") or summary.get("metrics") or {}
            comparison = summary.get("comparison") or {}
            groups = summary.get("groups") or []
            if comparison:
                abs_diff = (
                    comparison.get("exact_absolute_difference")
                    if comparison.get("exact_absolute_difference") is not None
                    else comparison.get("absolute_difference")
                )
                comp_desc = (
                    f"Comparison on {comparison.get('metric')}: "
                    f"group_a={comparison.get('group_a')}, group_b={comparison.get('group_b')}, "
                    f"abs_diff={abs_diff}, "
                    f"pct_diff={comparison.get('percent_difference')}%"
                )
            elif metrics:
                comp_desc = "Computed metrics: " + ", ".join(f"{k}={v}" for k, v in metrics.items())
            elif groups:
                comp_desc = "Grouped results: " + "; ".join(
                    ", ".join(f"{k}={v}" for k, v in g.items()) for g in groups[:5]
                )
            elif te.computed_rows:
                comp_desc = "Matched rows: " + "; ".join(
                    ", ".join(f"{k}={v}" for k, v in r.items() if k != "_row_index")
                    for r in te.computed_rows[:5]
                )
            else:
                comp_desc = te.schema_summary[:350]
            if te.cell_citations:
                cells_txt = ", ".join(
                    f"{c['ref_id']}=row{c['row_index']}.{c['column']}:{c['raw_value']}"
                    for c in te.cell_citations[:4]
                )
                comp_desc += f" (Cells: {cells_txt})"
            lines.append(f"[{te.evidence_id}] ({t_loc}) {comp_desc}")
            claims.append(StructuredClaim(text=comp_desc[:1500], evidence_ids=[te.evidence_id]))

        has_audio = False
        for ae in request.audio_evidences[:4]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")
            a_excerpt = self._select_best_excerpt(ae.text, q_terms) or ae.text[:500]
            if not a_excerpt:
                continue
            has_audio = True
            a_loc = f"{ae.source_filename}, {ae.display_range}"
            if ae.language:
                a_loc += f", lang={ae.language}"
            lines.append(f"[{ae.evidence_id}] ({a_loc}) {a_excerpt}")
            claims.append(StructuredClaim(text=a_excerpt[:1500], evidence_ids=[ae.evidence_id]))

        has_video = False
        for fe in request.video_frame_evidences[:3]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")
            has_video = True
            f_desc = (
                f"Sampled frame #{fe.frame_index} from {fe.source_filename} at "
                f"{fe.display_timestamp} ({fe.extraction_reason})"
            )
            if fe.ocr_text_preview:
                f_desc += f" — Frame OCR: {fe.ocr_text_preview[:240]}"
            lines.append(f"[{fe.evidence_id}] ({f_desc})")
            claims.append(StructuredClaim(text=f_desc[:1500], evidence_ids=[fe.evidence_id]))

        for se in request.video_speech_evidences[:4]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")
            s_excerpt = self._select_best_excerpt(se.text, q_terms) or se.text[:500]
            if not s_excerpt:
                continue
            has_video = True
            s_loc = f"{se.source_filename}, speech {se.display_range}"
            if se.language:
                s_loc += f", lang={se.language}"
            lines.append(f"[{se.evidence_id}] ({s_loc}) {s_excerpt}")
            claims.append(StructuredClaim(text=s_excerpt[:1500], evidence_ids=[se.evidence_id]))

        for oe in request.video_ocr_evidences[:4]:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Local extractive generation was cancelled.")
            o_excerpt = self._select_best_excerpt(oe.text, q_terms) or oe.text[:500]
            if not o_excerpt:
                continue
            has_video = True
            o_loc = f"{oe.source_filename}, frame #{oe.frame_index} at {oe.display_timestamp} OCR"
            lines.append(f"[{oe.evidence_id}] ({o_loc}) {o_excerpt}")
            claims.append(StructuredClaim(text=o_excerpt[:1500], evidence_ids=[oe.evidence_id]))

        if not claims:
            payload = StructuredGenerationPayload(
                answer=(
                    "The selected knowledge base does not contain sufficient evidence "
                    "to answer this question reliably."
                ),
                claims=[],
                insufficient_evidence=True,
                limitations=["Retrieved chunks contained no non-empty extractive statements."],
            )
            return GenerationResponse(
                content=payload.answer,
                structured_payload=payload,
                provider=self.provider_id,
                model_identifier=None,
                generation_mode="extractive",
                finish_reason="insufficient_evidence",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        gen_mode = (
            "structured_analysis"
            if has_structured
            else (
                "video_evidence_retrieval"
                if has_video
                else (
                    "visual_retrieval"
                    if has_visual
                    else ("audio_transcript_retrieval" if has_audio else "extractive")
                )
            )
        )
        limitations = [
            "Generated using local deterministic fallback without external LLM synthesis."
        ]
        if has_structured:
            limitations.append(
                "Numeric metrics computed deterministically by AnalyticsEngine in Python."
            )
        if has_visual:
            limitations.append(
                "Local mode returns CLIP-retrieved visual matches and OCR text without "
                "deep local VLM visual reasoning."
            )
        if has_audio:
            limitations.append(
                "Audio claims are grounded strictly to Whisper transcript segments and timestamps."
            )
        if has_video:
            limitations.append(
                "Video evidence reflects discrete sampled keyframes, Tesseract frame OCR, and "
                "Whisper speech transcripts rather than continuous local VLM video watching."
            )

        answer = "\n\n".join(lines)
        payload = StructuredGenerationPayload(
            answer=answer,
            claims=claims,
            insufficient_evidence=False,
            limitations=limitations,
        )
        return GenerationResponse(
            content=answer,
            structured_payload=payload,
            provider=self.provider_id,
            model_identifier=None,
            generation_mode=gen_mode,
            finish_reason="stop",
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _select_best_excerpt(self, chunk_text: str, q_terms: set[str]) -> str:
        """Select the highest-overlap verbatim sentences from chunk text within bounded length."""
        cleaned = " ".join(chunk_text.split())
        if len(cleaned) <= 450:
            return cleaned

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk_text) if s.strip()]
        if len(sentences) <= 1:
            return cleaned[:450]

        scored: list[tuple[int, int, str]] = []
        for idx, sent in enumerate(sentences):
            s_terms = set(_TOKEN_RE.findall(sent.lower()))
            overlap = len(q_terms & s_terms) if q_terms else 0
            scored.append((overlap, -idx, sent))

        scored.sort(reverse=True)
        chosen: list[tuple[int, str]] = []
        total_len = 0
        for _overlap, neg_idx, sent in scored:
            idx = -neg_idx
            if chosen and total_len + len(sent) + 1 > 500:
                break
            chosen.append((idx, sent))
            total_len += len(sent) + 1
            if len(chosen) >= 3:
                break

        chosen.sort(key=lambda item: item[0])
        return " ".join(item[1] for item in chosen).strip()
