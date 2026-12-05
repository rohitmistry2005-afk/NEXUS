"""Server-side citation construction, validation, and historical provenance checks."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.app.audio.contracts import format_timestamp_range
from backend.app.core.config import Settings
from backend.app.core.exceptions import CitationValidationError
from backend.app.providers.contracts import StructuredGenerationPayload

_INLINE_EID_RE = re.compile(r"\[?([EVTAFSO]\d+)\]?")


class CitationManager:
    """Validates model citation references strictly against selected SQLite evidence."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def extract_and_validate_ids(
        self,
        payload: StructuredGenerationPayload,
        evidence_map: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Extract unique cited IDs and reject any unknown or fabricated identifiers."""
        cited: list[str] = []
        seen: set[str] = set()
        invalid: list[str] = []

        for claim in payload.claims:
            for raw_eid in claim.evidence_ids:
                eid = str(raw_eid).strip().upper()
                if eid.startswith("[") and eid.endswith("]"):
                    eid = eid[1:-1]
                if eid not in evidence_map:
                    invalid.append(raw_eid)
                elif eid not in seen:
                    seen.add(eid)
                    cited.append(eid)

        # Also inspect inline [E#] / [V#] / [T#] / [A#] / [F#] / [S#] / [O#] tags
        for match in re.finditer(r"\[([EVTAFSO]\d+)\]", payload.answer):
            eid = match.group(1).upper()
            if eid not in evidence_map:
                invalid.append(eid)
            elif eid not in seen:
                seen.add(eid)
                cited.append(eid)

        if invalid:
            raise CitationValidationError(
                "Response referenced unverified or non-existent evidence identifiers.",
                details={"invalid_evidence_ids": sorted(set(invalid))},
            )
        return cited

    def build_citation_rows(
        self,
        *,
        message_id: str,
        conversation_id: str,
        knowledge_base_id: str,
        cited_evidence_ids: list[str],
        evidence_map: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Construct authoritative SQLite Citation dicts purely from hydrated evidence records."""
        max_excerpt = self._settings.rag_max_citation_excerpt_chars
        rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for eid in cited_evidence_ids:
            ev = evidence_map.get(eid)
            if ev is None:
                raise CitationValidationError(
                    f"Missing authoritative evidence record for '{eid}'.",
                    details={"evidence_id": eid},
                )
            if str(ev["knowledge_base_id"]) != str(knowledge_base_id):
                raise CitationValidationError(
                    "Cross-knowledge-base citation detected and rejected.",
                    details={"evidence_id": eid},
                )

            is_structured = (
                eid.startswith("T")
                or ev.get("modality") == "structured"
                or ("table_id" in ev and "chunk_id" not in ev and "visual_asset_id" not in ev)
            )
            if is_structured:
                tbl_id = str(ev["table_id"])
                dedup_key = ("structured", str(ev["source_id"]), tbl_id)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                comp_summary = ev.get("computed_summary") or {}
                comp_rows = ev.get("computed_rows") or []
                excerpt_src = (
                    json.dumps(comp_summary, ensure_ascii=False)
                    if comp_summary
                    else str(ev.get("schema_summary") or ev.get("table_name") or "Structured table")
                )
                cell_refs = list(ev.get("cell_citations") or [])[:20]
                location: dict[str, Any] = {
                    "table_name": ev.get("table_name"),
                    "sheet_name": ev.get("sheet_name"),
                    "page_number": ev.get("source_page_number"),
                    "extraction_method": ev.get("extraction_method"),
                    "row_count": ev.get("row_count"),
                    "column_count": ev.get("column_count"),
                    "computed_rows": comp_rows[:10],
                    "cell_references": cell_refs,
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": None,
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(ev.get("content_hash") or tbl_id),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": [],
                        "supporting_excerpt": excerpt_src[:max_excerpt],
                        "similarity_score": float(ev.get("score", 1.0)),
                        "availability_status": "AVAILABLE",
                        "modality": "structured",
                        "visual_asset_id": None,
                        "structured_table_id": tbl_id,
                        "structured_query_run_id": ev.get("query_run_id"),
                        "cell_references_json": cell_refs,
                        "extraction_method": ev.get("extraction_method"),
                        "coordinate_space": None,
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            is_video_frame = eid.startswith("F") or ev.get("modality") == "video_frame"
            if is_video_frame:
                va_id = str(ev["video_asset_id"])
                vf_id = str(ev["video_frame_id"])
                dedup_key = ("video_frame", str(ev["source_id"]), vf_id)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                ts_ms = int(ev.get("timestamp_ms") or ev.get("video_timestamp_ms") or 0)
                e_ms = int(ev.get("end_ms") or ts_ms)
                disp = str(ev.get("display_timestamp") or format_timestamp_range(ts_ms, ts_ms))
                ocr_prev = str(ev.get("ocr_text_preview") or "").strip()
                excerpt = (
                    ocr_prev[:max_excerpt]
                    if ocr_prev
                    else f"Sampled video frame #{ev.get('frame_index', 0)} at {disp}"
                )
                location = {
                    "video_asset_id": va_id,
                    "video_frame_id": vf_id,
                    "frame_index": ev.get("frame_index"),
                    "timestamp_ms": ts_ms,
                    "display_timestamp": disp,
                    "display_range": ev.get("display_range") or disp,
                    "extraction_reason": ev.get("extraction_reason"),
                    "derivative_storage_reference": ev.get("derivative_storage_reference"),
                    "thumbnail_storage_reference": ev.get("thumbnail_storage_reference"),
                    "timing_provenance": ev.get("timing_provenance"),
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": None,
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("visual_index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(ev.get("image_hash") or vf_id),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": [],
                        "supporting_excerpt": excerpt,
                        "similarity_score": float(ev.get("score", 0.0)),
                        "availability_status": "AVAILABLE",
                        "modality": "video_frame",
                        "visual_asset_id": ev.get("visual_asset_id"),
                        "video_asset_id": va_id,
                        "video_frame_id": vf_id,
                        "video_timestamp_ms": ts_ms,
                        "video_end_ms": e_ms,
                        "extraction_method": "PYAV_VIDEO_FRAME",
                        "coordinate_space": "IMAGE_PIXELS",
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            is_video_speech = eid.startswith("S") or ev.get("modality") == "video_transcript"
            if is_video_speech:
                va_id = str(ev["video_asset_id"])
                aa_id = str(ev["audio_asset_id"])
                chunk_or_seg = str(ev.get("chunk_id") or ev.get("audio_transcript_id") or "")
                dedup_key = ("video_transcript", str(ev["source_id"]), f"{va_id}:{chunk_or_seg}")
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                raw_text = str(ev.get("text") or "").strip()
                excerpt = raw_text[:max_excerpt] if len(raw_text) > max_excerpt else raw_text
                s_ms = int(ev.get("start_ms") or ev.get("audio_start_ms") or 0)
                e_ms = int(ev.get("end_ms") or ev.get("audio_end_ms") or s_ms)
                disp = str(ev.get("display_range") or format_timestamp_range(s_ms, e_ms))
                seg_ids = list(ev.get("audio_segment_ids") or [])
                location = {
                    "video_asset_id": va_id,
                    "audio_asset_id": aa_id,
                    "audio_transcript_id": ev.get("audio_transcript_id"),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "display_range": disp,
                    "language": ev.get("language"),
                    "timing_provenance": ev.get("timing_provenance"),
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": ev.get("chunk_id"),
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("active_index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(
                            ev.get("chunk_content_hash") or ev.get("audio_transcript_id") or ""
                        ),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": list(
                            ev.get("contributing_content_unit_ids") or []
                        ),
                        "supporting_excerpt": excerpt,
                        "similarity_score": float(ev.get("score", 0.0)),
                        "availability_status": "AVAILABLE",
                        "modality": "video_transcript",
                        "audio_asset_id": aa_id,
                        "audio_transcript_id": ev.get("audio_transcript_id"),
                        "audio_start_ms": s_ms,
                        "audio_end_ms": e_ms,
                        "audio_segment_ids_json": seg_ids,
                        "video_asset_id": va_id,
                        "video_timestamp_ms": s_ms,
                        "video_end_ms": e_ms,
                        "extraction_method": "WHISPER_VIDEO_ASR",
                        "coordinate_space": None,
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            is_video_ocr = eid.startswith("O") or ev.get("modality") == "video_ocr"
            if is_video_ocr:
                va_id = str(ev["video_asset_id"])
                vf_id = str(ev["video_frame_id"])
                dedup_key = ("video_ocr", str(ev["source_id"]), f"{vf_id}:{ev.get('chunk_id')}")
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                raw_text = str(ev.get("text") or "").strip()
                excerpt = raw_text[:max_excerpt] if len(raw_text) > max_excerpt else raw_text
                ts_ms = int(ev.get("timestamp_ms") or ev.get("video_timestamp_ms") or 0)
                e_ms = int(ev.get("end_ms") or ts_ms)
                disp = str(ev.get("display_timestamp") or format_timestamp_range(ts_ms, ts_ms))
                location = {
                    "video_asset_id": va_id,
                    "video_frame_id": vf_id,
                    "frame_index": ev.get("frame_index"),
                    "timestamp_ms": ts_ms,
                    "display_timestamp": disp,
                    "display_range": ev.get("display_range") or disp,
                    "timing_provenance": ev.get("timing_provenance"),
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": ev.get("chunk_id"),
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("active_index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(ev.get("chunk_content_hash") or vf_id),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": list(
                            ev.get("contributing_content_unit_ids") or []
                        ),
                        "supporting_excerpt": excerpt,
                        "similarity_score": float(ev.get("score", 0.0)),
                        "availability_status": "AVAILABLE",
                        "modality": "video_ocr",
                        "visual_asset_id": ev.get("visual_asset_id"),
                        "video_asset_id": va_id,
                        "video_frame_id": vf_id,
                        "video_timestamp_ms": ts_ms,
                        "video_end_ms": e_ms,
                        "extraction_method": "TESSERACT_VIDEO_OCR",
                        "coordinate_space": None,
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            is_audio = (
                eid.startswith("A")
                or ev.get("modality") == "audio_transcript"
                or ("audio_asset_id" in ev and ev.get("audio_asset_id") is not None)
            )
            if is_audio:
                audio_asset_id = str(ev["audio_asset_id"])
                chunk_or_seg = str(ev.get("chunk_id") or ev.get("audio_transcript_id") or "")
                dedup_key = (
                    "audio_transcript",
                    str(ev["source_id"]),
                    f"{audio_asset_id}:{chunk_or_seg}",
                )
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                raw_text = str(ev.get("text") or "").strip()
                excerpt = raw_text[:max_excerpt] if len(raw_text) > max_excerpt else raw_text
                s_ms = int(ev.get("start_ms") or ev.get("audio_start_ms") or 0)
                e_ms = int(ev.get("end_ms") or ev.get("audio_end_ms") or s_ms)
                disp = str(ev.get("display_range") or format_timestamp_range(s_ms, e_ms))
                seg_ids = list(ev.get("audio_segment_ids") or [])
                location = {
                    "audio_asset_id": audio_asset_id,
                    "audio_transcript_id": ev.get("audio_transcript_id"),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "display_range": disp,
                    "language": ev.get("language"),
                    "timing_provenance": ev.get("timing_provenance"),
                    "processing_completeness": ev.get("processing_completeness"),
                    "model_id": ev.get("model_id"),
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": ev.get("chunk_id"),
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("active_index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(
                            ev.get("chunk_content_hash") or ev.get("audio_transcript_id") or ""
                        ),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": list(
                            ev.get("contributing_content_unit_ids") or []
                        ),
                        "supporting_excerpt": excerpt,
                        "similarity_score": float(ev.get("score") or 0.0),
                        "availability_status": "AVAILABLE",
                        "modality": "audio_transcript",
                        "visual_asset_id": None,
                        "audio_asset_id": audio_asset_id,
                        "audio_transcript_id": ev.get("audio_transcript_id"),
                        "audio_start_ms": s_ms,
                        "audio_end_ms": e_ms,
                        "audio_segment_ids_json": seg_ids,
                        "extraction_method": (
                            ev.get("timing_provenance") or "whisper_segment_timestamps"
                        ),
                        "coordinate_space": "AUDIO_MS",
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            is_visual = (
                eid.startswith("V")
                or ev.get("modality") == "visual"
                or ("visual_asset_id" in ev and "chunk_id" not in ev)
            )
            if is_visual:
                asset_id = str(ev["visual_asset_id"])
                dedup_key = ("visual", str(ev["source_id"]), asset_id)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                ocr_prev = str(ev.get("ocr_text_preview") or ev.get("nearby_text") or "").strip()
                excerpt = (
                    ocr_prev[:max_excerpt]
                    if ocr_prev
                    else f"Visual evidence ({ev.get('asset_type', 'IMAGE')})"
                )
                location: dict[str, Any] = {
                    "asset_type": ev.get("asset_type"),
                    "page_number": ev.get("page_number"),
                    "occurrence_pages": list(ev.get("occurrence_pages") or []),
                    "occurrence_count": int(ev.get("occurrence_count") or 1),
                    "bounding_box": ev.get("bounding_box"),
                    "coordinate_space": ev.get("coordinate_space"),
                    "width": ev.get("width"),
                    "height": ev.get("height"),
                    "derivative_storage_reference": ev.get("derivative_storage_reference"),
                    "thumbnail_storage_reference": ev.get("thumbnail_storage_reference"),
                }
                rows.append(
                    {
                        "message_id": message_id,
                        "conversation_id": conversation_id,
                        "knowledge_base_id": knowledge_base_id,
                        "source_id": str(ev["source_id"]),
                        "chunk_id": None,
                        "evidence_identifier": eid,
                        "content_generation": int(ev["content_generation"]),
                        "index_generation": int(
                            ev.get("visual_index_generation", ev["content_generation"])
                        ),
                        "content_hash": str(ev.get("image_hash") or ""),
                        "source_filename": str(ev["source_filename"]),
                        "source_location_json": location,
                        "content_unit_references_json": [],
                        "supporting_excerpt": excerpt,
                        "similarity_score": float(ev["score"]),
                        "availability_status": "AVAILABLE",
                        "modality": "visual",
                        "visual_asset_id": asset_id,
                        "extraction_method": ev.get("asset_type"),
                        "coordinate_space": ev.get("coordinate_space"),
                        "model_revision": ev.get("model_revision"),
                    }
                )
                continue

            dedup_key = ("text", str(ev["source_id"]), str(ev["chunk_id"]))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            raw_text = str(ev["text"] or "").strip()
            excerpt = raw_text[:max_excerpt] if len(raw_text) > max_excerpt else raw_text

            location = {
                "file_extension": ev.get("file_extension"),
                "page_number": ev.get("page_number"),
                "paragraph_index": ev.get("paragraph_index"),
                "heading_path": list(ev.get("heading_path") or []),
                "line_start": ev.get("line_start"),
                "line_end": ev.get("line_end"),
                "normalized_start_offset": ev.get("normalized_start_offset"),
                "normalized_end_offset": ev.get("normalized_end_offset"),
            }
            chunk_meta = dict(ev.get("metadata_json") or ev.get("metadata") or {})
            ext_method = chunk_meta.get("extraction_method")
            rows.append(
                {
                    "message_id": message_id,
                    "conversation_id": conversation_id,
                    "knowledge_base_id": knowledge_base_id,
                    "source_id": str(ev["source_id"]),
                    "chunk_id": str(ev["chunk_id"]),
                    "evidence_identifier": eid,
                    "content_generation": int(ev["content_generation"]),
                    "index_generation": int(
                        ev.get("active_index_generation", ev["content_generation"])
                    ),
                    "content_hash": str(ev.get("chunk_content_hash") or ""),
                    "source_filename": str(ev["source_filename"]),
                    "source_location_json": location,
                    "content_unit_references_json": list(
                        ev.get("contributing_content_unit_ids") or []
                    ),
                    "supporting_excerpt": excerpt,
                    "similarity_score": float(ev["score"]),
                    "availability_status": "AVAILABLE",
                    "modality": "text",
                    "visual_asset_id": chunk_meta.get("visual_asset_id"),
                    "extraction_method": ext_method,
                    "coordinate_space": chunk_meta.get("coordinate_space"),
                    "model_revision": ev.get("model_revision"),
                }
            )
        return rows
