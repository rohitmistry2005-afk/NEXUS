"""Cross-modal evidence correlator linking entity, temporal, and metric mentions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.reasoning.multimodal_contracts import CrossModalLink

_ID_OR_NUM_RE = re.compile(
    r"\b(?:CVE-\d{4}-\d{3,6}|[A-Z]{2,8}(?:[-_][A-Z0-9]{1,10})+|\d+(?:\.\d+)?%)\b"
)


@dataclass(frozen=True)
class NormalizedEvidenceItem:
    evidence_id: str
    source_id: str
    source_filename: str
    modality: str
    text: str
    entity_keys: set[str] = field(default_factory=set)
    identifier_tokens: set[str] = field(default_factory=set)
    start_ms: int | None = None
    end_ms: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class CrossModalCorrelator:
    """Aligns heterogeneous evidence across documents, tables, OCR/vision, audio, video & KG."""

    def __init__(
        self,
        *,
        entity_extractor: EntityExtractor | None = None,
        temporal_window_ms: int = 5000,
    ) -> None:
        self._extractor = entity_extractor or EntityExtractor()
        self._temporal_window_ms = max(500, int(temporal_window_ms))

    def normalize_items(
        self,
        *,
        text_candidates: list[dict[str, Any]] | None = None,
        structured_candidates: list[dict[str, Any]] | None = None,
        visual_candidates: list[dict[str, Any]] | None = None,
        audio_candidates: list[dict[str, Any]] | None = None,
        video_speech_candidates: list[dict[str, Any]] | None = None,
        video_ocr_candidates: list[dict[str, Any]] | None = None,
        video_frame_candidates: list[dict[str, Any]] | None = None,
    ) -> list[NormalizedEvidenceItem]:
        """Convert modality-specific candidate dicts into a uniform provenance list cleanly."""
        items: list[NormalizedEvidenceItem] = []

        def _extract_keys_and_ids(
            text: str, extra_entities: list[str] | None = None
        ) -> tuple[set[str], set[str]]:
            ents = {e.normalized_key for e in self._extractor.extract(text)}
            for ee in extra_entities or []:
                norm = str(ee).strip().lower()
                if norm:
                    ents.add(norm)
            ids = {m.group(0).lower() for m in _ID_OR_NUM_RE.finditer(text)}
            return ents, ids

        for idx, cand in enumerate(text_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"E{idx}")
            txt = str(cand.get("text") or "")
            mod = str(cand.get("modality") or ("ocr" if cand.get("ocr_required") else "document"))
            ents, ids = _extract_keys_and_ids(txt, cand.get("matched_entities"))
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality=mod,
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(structured_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"T{idx}")
            parts = [str(cand.get("schema_summary") or "")]
            comp_sum = cand.get("computed_summary") or {}
            if comp_sum:
                parts.append(str(comp_sum))
            for r in (cand.get("computed_rows") or [])[:10]:
                parts.append(str(r))
            for sr in (cand.get("sample_rows") or [])[:5]:
                parts.append(str(sr))
            txt = " | ".join(p for p in parts if p)
            ents, ids = _extract_keys_and_ids(txt)
            # Also index table name & column headers as soft entity keys
            tname = str(cand.get("table_name") or "").replace("_", " ").strip().lower()
            if tname:
                ents.add(tname)
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="table",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(visual_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"V{idx}")
            txt = " ".join(
                str(p) for p in (cand.get("ocr_text_preview"), cand.get("nearby_text")) if p
            )
            ents, ids = _extract_keys_and_ids(txt)
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="visual",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(audio_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"A{idx}")
            txt = str(cand.get("text") or "")
            ents, ids = _extract_keys_and_ids(txt)
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="audio_transcript",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    start_ms=cand.get("audio_start_ms"),
                    end_ms=cand.get("audio_end_ms"),
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(video_speech_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"S{idx}")
            txt = str(cand.get("text") or "")
            ents, ids = _extract_keys_and_ids(txt)
            t_ms = cand.get("audio_start_ms") or cand.get("video_timestamp_ms")
            e_ms = cand.get("audio_end_ms") or t_ms
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="video_transcript",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    start_ms=t_ms,
                    end_ms=e_ms,
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(video_ocr_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"O{idx}")
            txt = str(cand.get("text") or cand.get("ocr_text_preview") or "")
            ents, ids = _extract_keys_and_ids(txt)
            t_ms = cand.get("video_timestamp_ms")
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="video_ocr",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    start_ms=t_ms,
                    end_ms=t_ms,
                    raw=dict(cand),
                )
            )

        for idx, cand in enumerate(video_frame_candidates or [], start=1):
            ev_id = str(cand.get("evidence_id") or f"F{idx}")
            txt = " ".join(
                str(p) for p in (cand.get("ocr_text_preview"), cand.get("nearby_text")) if p
            )
            ents, ids = _extract_keys_and_ids(txt)
            t_ms = cand.get("video_timestamp_ms")
            items.append(
                NormalizedEvidenceItem(
                    evidence_id=ev_id,
                    source_id=str(cand.get("source_id") or ""),
                    source_filename=str(cand.get("source_filename") or ""),
                    modality="video_frame",
                    text=txt,
                    entity_keys=ents,
                    identifier_tokens=ids,
                    start_ms=t_ms,
                    end_ms=t_ms,
                    raw=dict(cand),
                )
            )

        return items

    def find_links(self, items: list[NormalizedEvidenceItem]) -> list[CrossModalLink]:
        """Compute entity, temporal & metric/ID links across distinct sources/modalities."""
        links: list[CrossModalLink] = []
        seen: set[tuple[str, str, str, str]] = set()

        for i in range(len(items)):
            a = items[i]
            for j in range(i + 1, len(items)):
                b = items[j]
                if a.source_id == b.source_id and a.modality == b.modality:
                    continue

                for shared_ent in sorted(a.entity_keys & b.entity_keys):
                    pair_key = ("entity", shared_ent, a.evidence_id, b.evidence_id)
                    if pair_key not in seen:
                        seen.add(pair_key)
                        links.append(
                            CrossModalLink(
                                link_type="entity",
                                shared_key=shared_ent,
                                side_a_evidence_id=a.evidence_id,
                                side_a_modality=a.modality,
                                side_a_source_id=a.source_id,
                                side_b_evidence_id=b.evidence_id,
                                side_b_modality=b.modality,
                                side_b_source_id=b.source_id,
                                score=0.9,
                            )
                        )

                for shared_id in sorted(a.identifier_tokens & b.identifier_tokens):
                    pair_key = ("metric", shared_id, a.evidence_id, b.evidence_id)
                    if pair_key not in seen:
                        seen.add(pair_key)
                        links.append(
                            CrossModalLink(
                                link_type="metric",
                                shared_key=shared_id,
                                side_a_evidence_id=a.evidence_id,
                                side_a_modality=a.modality,
                                side_a_source_id=a.source_id,
                                side_b_evidence_id=b.evidence_id,
                                side_b_modality=b.modality,
                                side_b_source_id=b.source_id,
                                score=0.95,
                            )
                        )

                if a.start_ms is not None and b.start_ms is not None:
                    a_end = a.end_ms if a.end_ms is not None else a.start_ms
                    b_end = b.end_ms if b.end_ms is not None else b.start_ms
                    dist = max(0, max(a.start_ms, b.start_ms) - min(a_end, b_end))
                    if dist <= self._temporal_window_ms:
                        pair_key = (
                            "temporal",
                            f"{min(a.start_ms, b.start_ms)}-{max(a_end, b_end)}ms",
                            a.evidence_id,
                            b.evidence_id,
                        )
                        if pair_key not in seen:
                            seen.add(pair_key)
                            links.append(
                                CrossModalLink(
                                    link_type="temporal",
                                    shared_key=pair_key[1],
                                    side_a_evidence_id=a.evidence_id,
                                    side_a_modality=a.modality,
                                    side_a_source_id=a.source_id,
                                    side_b_evidence_id=b.evidence_id,
                                    side_b_modality=b.modality,
                                    side_b_source_id=b.source_id,
                                    score=round(
                                        max(0.5, 1.0 - dist / (self._temporal_window_ms + 1)), 4
                                    ),
                                )
                            )
        return links[:100]
