"""Citation grounding validity and sentence coverage metrics."""

from __future__ import annotations

import re

_CITATION_PATTERN = re.compile(r"\[(E\d+)\]")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_cited_evidence_ids(answer_text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_PATTERN.findall(answer_text or ""):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def compute_citation_validity_rate(
    cited_ids: list[str], valid_evidence_ids: set[str]
) -> float:
    """Fraction of cited evidence markers that resolve to valid retrieved evidence."""
    if not cited_ids:
        return 1.0
    valid = sum(1 for cid in cited_ids if cid in valid_evidence_ids)
    return round(valid / len(cited_ids), 4)


def compute_citation_coverage(
    answer_text: str, valid_evidence_ids: set[str]
) -> float:
    """Fraction of substantive answer sentences containing at least one valid [En] marker."""
    if not answer_text or not answer_text.strip():
        return 0.0
    segments = [
        seg.strip()
        for seg in _SENTENCE_SPLIT_PATTERN.split(answer_text.strip())
        if len(seg.strip()) >= 12
    ]
    if not segments:
        segments = [answer_text.strip()]
    covered = 0
    for seg in segments:
        markers = _CITATION_PATTERN.findall(seg)
        if any(m in valid_evidence_ids for m in markers):
            covered += 1
    return round(covered / len(segments), 4)
