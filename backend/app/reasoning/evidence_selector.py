"""Bounded deduplicating evidence selector over validated SQLite retrieval results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings


def _word_shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _overlap_ratio(a: str, b: str) -> float:
    sa = _word_shingles(a)
    sb = _word_shingles(b)
    if not sa or not sb:
        return 0.0
    union = sa | sb
    return len(sa & sb) / len(union)


@dataclass(frozen=True)
class SelectionResult:
    selected: list[dict[str, Any]]
    dropped_duplicates: int = 0
    warnings: list[str] = field(default_factory=list)


class EvidenceSelector:
    """Selects diverse, non-duplicate, character-bounded passages for grounded generation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def select(
        self,
        candidates: list[dict[str, Any]],
        *,
        max_chunks: int | None = None,
    ) -> SelectionResult:
        cap = min(
            max_chunks or self._settings.rag_default_evidence_chunks,
            self._settings.rag_max_evidence_chunks,
        )
        max_chars = self._settings.rag_max_context_chars

        selected: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        seen_chunk_ids: set[str] = set()
        dropped = 0
        total_chars = 0
        warnings: list[str] = []

        for item in candidates:
            if len(selected) >= cap:
                break
            chunk_id = str(item["chunk_id"])
            content_hash = str(item.get("chunk_content_hash") or "")
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            if chunk_id in seen_chunk_ids or (content_hash and content_hash in seen_hashes):
                dropped += 1
                continue

            # Skip near-duplicate overlapping adjacent chunks from the same source
            if any(
                prev["source_id"] == item["source_id"]
                and _overlap_ratio(prev["text"], text) >= 0.85
                for prev in selected
            ):
                dropped += 1
                continue

            if selected and (total_chars + len(text) > max_chars):
                warnings.append(
                    f"Stopped selecting additional evidence after reaching {max_chars} chars cap."
                )
                break

            seen_chunk_ids.add(chunk_id)
            if content_hash:
                seen_hashes.add(content_hash)
            selected.append(item)
            total_chars += len(text)

            if item.get("ocr_required"):
                warnings.append(
                    f"Source '{item.get('source_filename')}' flagged partial/OCR-required pages."
                )
            elif item.get("extraction_completeness") == "PARTIAL":
                warnings.append(
                    f"Source '{item.get('source_filename')}' has PARTIAL extraction completeness."
                )

        # Deduplicate repeated source warnings cleanly
        unique_warnings = list(dict.fromkeys(warnings))
        return SelectionResult(
            selected=selected,
            dropped_duplicates=dropped,
            warnings=unique_warnings,
        )
