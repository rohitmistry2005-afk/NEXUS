"""Unified multimodal synthesizer preserving citations, conflict callouts, & privacy."""

from __future__ import annotations

from backend.app.providers.contracts import StructuredClaim, StructuredGenerationPayload
from backend.app.reasoning.multimodal_contracts import (
    CrossModalVerificationReport,
    VerificationStatus,
)


class MultimodalSynthesizer:
    """Produces verified local answers & sanitized external verification context notes."""

    def synthesize_local(
        self,
        *,
        question: str,
        report: CrossModalVerificationReport,
        base_payload: StructuredGenerationPayload | None = None,
    ) -> StructuredGenerationPayload:
        """Build deterministic citation-grounded answer surfacing corroboration or conflicts."""
        if report.status == VerificationStatus.INSUFFICIENT:
            detail = (
                f" Insufficient cross-modal evidence ({report.abstention_reason})."
                if report.abstention_reason
                else ""
            )
            return StructuredGenerationPayload(
                answer=(
                    "The selected knowledge base does not contain sufficient cross-modal "
                    f"evidence to verify this claim reliably.{detail}"
                ),
                claims=[],
                insufficient_evidence=True,
                limitations=[report.abstention_reason or "INSUFFICIENT_CROSS_MODAL_EVIDENCE"],
            )

        lines: list[str] = []
        claims_out: list[StructuredClaim] = []
        limitations: list[str] = []

        if report.status == VerificationStatus.CONFLICTING:
            lines.append(
                f"Cross-Modal Verification Status: CONFLICTING "
                f"({len(report.conflicts)} discrepancy across "
                f"{', '.join(report.modalities_covered)})."
            )
            for cf in report.conflicts[:5]:
                c_line = (
                    f"- Conflict [{cf.conflict_id}] ({cf.conflict_type.value}, {cf.severity}): "
                    f"{cf.side_a_modality} {cf.side_a_citation} reports {cf.side_a_value}, "
                    f"whereas {cf.side_b_modality} {cf.side_b_citation} reports {cf.side_b_value}."
                )
                lines.append(c_line)
                claims_out.append(
                    StructuredClaim(
                        text=c_line,
                        evidence_ids=[cf.side_a_evidence_id, cf.side_b_evidence_id],
                    )
                )
            limitations.append("Conflicting evidence detected across modalities; both sides cited.")
        elif report.status == VerificationStatus.CORROBORATED:
            lines.append(
                f"Cross-Modal Verification Status: CORROBORATED across "
                f"{', '.join(report.modalities_covered)}."
            )
        else:
            lines.append(
                f"Cross-Modal Verification Status: {report.status.value} "
                f"(covered: {', '.join(report.modalities_covered)})."
            )
            if report.missing_requested_modalities:
                limitations.append(
                    "Missing requested modalities: "
                    + ", ".join(report.missing_requested_modalities)
                )

        if report.corroborated_claims:
            for cc in report.corroborated_claims[:5]:
                cit_str = " ".join(f"[{eid}]" for eid in cc.evidence_ids[:4])
                stmt = f"- {cc.statement} {cit_str}".strip()
                lines.append(stmt)
                if cc.evidence_ids:
                    claims_out.append(
                        StructuredClaim(text=stmt, evidence_ids=list(cc.evidence_ids[:4]))
                    )

        if (
            base_payload is not None
            and base_payload.answer
            and not base_payload.insufficient_evidence
        ):
            lines.append(base_payload.answer)
            claims_out.extend(base_payload.claims)
            limitations.extend(base_payload.limitations)

        # Deduplicate claims preserving valid evidence citations
        if not claims_out and report.corroborated_claims:
            for cc in report.corroborated_claims[:3]:
                if cc.evidence_ids:
                    claims_out.append(
                        StructuredClaim(text=cc.statement, evidence_ids=list(cc.evidence_ids[:4]))
                    )

        return StructuredGenerationPayload(
            answer="\n".join(lines),
            claims=claims_out,
            insufficient_evidence=False,
            limitations=list(dict.fromkeys(limitations)),
        )

    def build_external_verification_brief(self, report: CrossModalVerificationReport) -> str:
        """Create a sanitized verification/conflict note for authorized Gemini synthesis."""
        parts = [
            f"VERIFICATION_STATUS={report.status.value}",
            f"MODALITIES={','.join(report.modalities_covered)}",
        ]
        for cf in report.conflicts[:4]:
            parts.append(
                f"CONFLICT {cf.conflict_id}: {cf.side_a_citation}={cf.side_a_value} vs "
                f"{cf.side_b_citation}={cf.side_b_value} ({cf.conflict_type.value})"
            )
        for cc in report.corroborated_claims[:4]:
            cits = ",".join(f"[{eid}]" for eid in cc.evidence_ids[:4])
            parts.append(f"CORROBORATED ({cits}): {cc.statement}")
        return "\n".join(parts)[:1800]
