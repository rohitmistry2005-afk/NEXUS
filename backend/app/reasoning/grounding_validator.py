"""Deterministic structural grounding checks over generated responses and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from backend.app.providers.contracts import StructuredGenerationPayload

_QUOTED_SPAN_RE = re.compile(r'"([^"]{12,300})"')
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


class GroundingStatus(StrEnum):
    STRUCTURALLY_VALID = "STRUCTURALLY_VALID"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    INVALID_CITATIONS = "INVALID_CITATIONS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    VALIDATION_FAILED = "VALIDATION_FAILED"


@dataclass(frozen=True)
class GroundingResult:
    """Explicit structural grounding outcome (distinct from NLI semantic entailment)."""

    status: GroundingStatus
    valid_evidence_ids: list[str]
    invalid_evidence_ids: list[str]
    unverified_quotes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class GroundingValidator:
    """Validates structural citations, scope, quoted substrings, and claim coverage."""

    def validate(
        self,
        *,
        payload: StructuredGenerationPayload,
        evidence_map: dict[str, dict[str, Any]],
        knowledge_base_id: str,
    ) -> GroundingResult:
        if payload.insufficient_evidence:
            return GroundingResult(
                status=GroundingStatus.INSUFFICIENT_EVIDENCE,
                valid_evidence_ids=[],
                invalid_evidence_ids=[],
            )

        warnings: list[str] = []
        valid_ids: list[str] = []
        seen_valid: set[str] = set()
        invalid_ids: set[str] = set()
        claims_without_citations = 0

        for claim in payload.claims:
            if not claim.evidence_ids:
                claims_without_citations += 1
                continue
            for raw_eid in claim.evidence_ids:
                eid = str(raw_eid).strip().upper().strip("[]")
                ev = evidence_map.get(eid)
                if ev is None or str(ev["knowledge_base_id"]) != str(knowledge_base_id):
                    invalid_ids.add(raw_eid)
                elif eid not in seen_valid:
                    seen_valid.add(eid)
                    valid_ids.append(eid)

        for match in re.finditer(r"\[([EVTAFSO]\d+)\]", payload.answer):
            eid = match.group(1).upper()
            ev = evidence_map.get(eid)
            if ev is None or str(ev["knowledge_base_id"]) != str(knowledge_base_id):
                invalid_ids.add(eid)
            elif eid not in seen_valid:
                seen_valid.add(eid)
                valid_ids.append(eid)

        if invalid_ids:
            return GroundingResult(
                status=GroundingStatus.INVALID_CITATIONS,
                valid_evidence_ids=valid_ids,
                invalid_evidence_ids=sorted(invalid_ids),
                warnings=["Response cited nonexistent or out-of-scope evidence identifiers."],
            )

        if not valid_ids:
            return GroundingResult(
                status=GroundingStatus.VALIDATION_FAILED,
                valid_evidence_ids=[],
                invalid_evidence_ids=[],
                warnings=["Answer did not cite any valid supplied evidence identifier."],
            )

        # Verify verbatim quotes when the answer explicitly uses long double-quoted spans
        cited_texts_norm = " ".join(
            " ".join(str(evidence_map[eid].get("text") or "").lower().split()) for eid in valid_ids
        )
        unverified_quotes: list[str] = []
        for q_match in _QUOTED_SPAN_RE.finditer(payload.answer):
            q_norm = " ".join(q_match.group(1).lower().split())
            if q_norm not in cited_texts_norm:
                unverified_quotes.append(q_match.group(1)[:120])

        # Lightweight lexical consistency check (signalled only as warning, never as entailment)
        has_visual_citation = any(eid[:1] in ("V", "F") for eid in valid_ids)
        ans_words = set(_WORD_RE.findall(payload.answer.lower()))
        ev_words = set(_WORD_RE.findall(cited_texts_norm))
        if ans_words and ev_words and not has_visual_citation:
            overlap = len(ans_words & ev_words) / max(1, len(ans_words))
            if overlap < 0.15:
                warnings.append(
                    "Low lexical overlap detected between answer text and cited evidence; "
                    "verify claim alignment manually."
                )

        # Enforce sentence-level citation presence on synthesized prose sentences (>=20 chars);
        # allow multi-sentence verbatim evidence blocks explicitly prefixed with `[En|Vn] (source)`
        uncited_sentences = 0
        for line in payload.answer.strip().splitlines():
            trimmed = line.strip()
            if not trimmed:
                continue
            block_match = re.match(r"^\[([EVTAFSO]\d+)\]\s+\([^)]+\)", trimmed)
            if block_match and block_match.group(1).upper() in evidence_map:
                continue
            for seg in re.split(r"(?<=[.!?])\s+", trimmed):
                seg_clean = seg.strip()
                if len(seg_clean) < 20:
                    continue
                markers = [m.upper() for m in re.findall(r"\[([EVTAFSO]\d+)\]", seg_clean)]
                if not any(m in evidence_map for m in markers):
                    uncited_sentences += 1

        if claims_without_citations > 0 or unverified_quotes or uncited_sentences > 0:
            if claims_without_citations > 0:
                warnings.append(
                    f"{claims_without_citations} claim(s) lacked explicit evidence identifiers."
                )
            if uncited_sentences > 0:
                warnings.append(
                    f"{uncited_sentences} substantive sentence(s) lacked explicit citations."
                )
            if unverified_quotes:
                warnings.append(
                    f"{len(unverified_quotes)} quoted span(s) did not match cited chunk verbatim."
                )
            return GroundingResult(
                status=GroundingStatus.PARTIALLY_SUPPORTED,
                valid_evidence_ids=valid_ids,
                invalid_evidence_ids=[],
                unverified_quotes=unverified_quotes,
                warnings=warnings,
            )

        return GroundingResult(
            status=GroundingStatus.STRUCTURALLY_VALID,
            valid_evidence_ids=valid_ids,
            invalid_evidence_ids=[],
            warnings=warnings,
        )
