"""Server-side citation construction, validation, and historical provenance checks."""

from __future__ import annotations

import re
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import CitationValidationError
from backend.app.providers.contracts import StructuredGenerationPayload

_INLINE_EID_RE = re.compile(r"\[?(E\d+)\]?")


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

        # Also inspect inline [E#] tags in answer text
        for match in re.finditer(r"\[(E\d+)\]", payload.answer):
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
        seen_chunk_keys: set[tuple[str, str]] = set()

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

            dedup_key = (str(ev["source_id"]), str(ev["chunk_id"]))
            if dedup_key in seen_chunk_keys:
                continue
            seen_chunk_keys.add(dedup_key)

            raw_text = str(ev["text"] or "").strip()
            excerpt = raw_text[:max_excerpt] if len(raw_text) > max_excerpt else raw_text

            location: dict[str, Any] = {
                "file_extension": ev.get("file_extension"),
                "page_number": ev.get("page_number"),
                "paragraph_index": ev.get("paragraph_index"),
                "heading_path": list(ev.get("heading_path") or []),
                "line_start": ev.get("line_start"),
                "line_end": ev.get("line_end"),
                "normalized_start_offset": ev.get("normalized_start_offset"),
                "normalized_end_offset": ev.get("normalized_end_offset"),
            }
            rows.append(
                {
                    "message_id": message_id,
                    "conversation_id": conversation_id,
                    "knowledge_base_id": str(knowledge_base_id),
                    "source_id": str(ev["source_id"]),
                    "chunk_id": str(ev["chunk_id"]),
                    "evidence_identifier": eid,
                    "content_generation": int(ev["content_generation"]),
                    "index_generation": int(
                        ev.get("active_index_generation") or ev["content_generation"]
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
                }
            )
        return rows
