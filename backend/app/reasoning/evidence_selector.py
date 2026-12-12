"""Bounded deduplicating and compatibility-aware evidence selector."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings

_CONTENT_TERM_RE = re.compile(r"[a-z0-9]{3,}")
_QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "which",
        "where",
        "when",
        "how",
        "does",
        "are",
        "was",
        "were",
        "can",
        "into",
        "about",
        "many",
        "much",
        "used",
        "using",
        "use",
        "between",
        "under",
        "above",
        "have",
        "has",
        "had",
        "they",
        "their",
        "these",
        "those",
        "there",
        "explain",
        "describe",
        "tell",
        "list",
        "give",
        "show",
        "nexus",
    }
)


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


def _distinctive_terms(text: str) -> set[str]:
    return {t for t in _CONTENT_TERM_RE.findall((text or "").lower()) if t not in _QUERY_STOPWORDS}


@dataclass(frozen=True)
class SelectionResult:
    selected: list[dict[str, Any]]
    dropped_duplicates: int = 0
    dropped_oversized: int = 0
    dropped_weak_matches: int = 0
    warnings: list[str] = field(default_factory=list)


class EvidenceSelector:
    """Selects diverse, non-duplicate, char-bounded passages validated against query relevance."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def select(
        self,
        candidates: list[dict[str, Any]],
        *,
        max_chunks: int | None = None,
        question: str | None = None,
        require_compatibility: bool = False,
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
        dropped_oversized = 0
        dropped_weak = 0
        total_chars = 0
        warnings: list[str] = []

        q_terms = _distinctive_terms(question or "")
        q_digits = set(re.findall(r"\d+", question or ""))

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

            # Reject oversized individual passage unconditionally (even the first candidate)
            if len(text) > max_chars:
                dropped_oversized += 1
                warnings.append(
                    f"Excluded passage from '{item.get('source_filename')}' exceeding "
                    f"{max_chars} char context ceiling."
                )
                continue

            # Compatibility check: if similarity is moderate (<0.52) and query specifies >=2
            # distinctive technical terms, require lexical/numeric alignment to block false hits.
            # Verified multi-hop Knowledge Graph passages ("graph") bridge indirectly and are kept.
            score = max(float(item.get("dense_score") or 0.0), float(item.get("score") or 0.0))
            is_graph_bridge = (
                item.get("retrieval_mode") == "graph"
                or "graph" in (item.get("retrieval_channels") or [])
            ) and score >= 0.40
            if (
                require_compatibility
                and not is_graph_bridge
                and len(q_terms) >= 2
                and score < 0.52
            ):
                ev_text_lower = f"{item.get('source_filename', '')} {text}".lower()
                ev_terms = _distinctive_terms(ev_text_lower)
                ev_digits = set(re.findall(r"\d+", ev_text_lower))
                term_hits = len(q_terms & ev_terms)
                digit_conflict = bool(q_digits and ev_digits and not (q_digits & ev_digits))
                if term_hits == 0 or (digit_conflict and score < 0.45):
                    dropped_weak += 1
                    continue

            # Skip near-duplicate overlapping adjacent chunks from the same source
            if any(
                prev["source_id"] == item["source_id"]
                and _overlap_ratio(prev["text"], text) >= 0.85
                for prev in selected
            ):
                dropped += 1
                continue

            # Enforce cumulative char budget strictly for every item
            if total_chars + len(text) > max_chars:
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

        if dropped_weak > 0 and not selected:
            warnings.append(
                f"Rejected {dropped_weak} weak-similarity candidate(s) lacking query overlap."
            )

        unique_warnings = list(dict.fromkeys(warnings))
        return SelectionResult(
            selected=selected,
            dropped_duplicates=dropped,
            dropped_oversized=dropped_oversized,
            dropped_weak_matches=dropped_weak,
            warnings=unique_warnings,
        )
