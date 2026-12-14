"""Quantitative evaluation of Phase 13 cross-modal corroboration, conflicts & abstention."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.reasoning.cross_modal_correlator import NormalizedEvidenceItem  # noqa: E402
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier  # noqa: E402
from backend.app.reasoning.multimodal_contracts import (  # noqa: E402
    ConflictType,
    VerificationStatus,
)
from backend.app.reasoning.multimodal_synthesizer import MultimodalSynthesizer  # noqa: E402
from backend.app.reasoning.query_decomposer import QueryDecomposer  # noqa: E402
from backend.app.routing.contracts import KBInventorySnapshot  # noqa: E402


def _inv(*, tables: bool = True, audio: bool = True, video: bool = True) -> KBInventorySnapshot:
    return KBInventorySnapshot(
        knowledge_base_id="kb-eval",
        has_text_chunks=True,
        text_chunk_count=12,
        has_tables=tables,
        table_count=2 if tables else 0,
        has_visuals=True,
        visual_count=2,
        has_audio=audio,
        audio_count=1 if audio else 0,
        has_video=video,
        video_count=1 if video else 0,
    )


def main() -> int:
    settings = Settings(numerical_comparison_tolerance=Decimal("0.0001"))
    decomposer = QueryDecomposer(settings)
    verifier = CrossModalEvidenceVerifier(settings)
    synthesizer = MultimodalSynthesizer()

    cases: list[dict[str, object]] = [
        # --- Corroborated cases (expect CORROBORATED, 0 conflicts) ---
        {
            "id": "corr_doc_table",
            "expected_status": VerificationStatus.CORROBORATED,
            "query": "Verify Project Atlas uptime in the spreadsheet matches the PDF report.",
            "inv": _inv(),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="atlas.pdf",
                    modality="document",
                    text="Project Atlas uptime reached 99.5% and latency is 120.00000 ms.",
                    entity_keys={"project:project atlas"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="T1",
                    source_id="s2",
                    source_filename="atlas.csv",
                    modality="table",
                    text="uptime=99.5 latency=120.00005",
                    entity_keys={"project:project atlas"},
                    raw={
                        "computed_summary": {
                            "exact_metrics": {"uptime": "99.5", "latency": "120.00005"}
                        }
                    },
                ),
            ],
        },
        {
            "id": "corr_doc_ocr",
            "expected_status": VerificationStatus.CORROBORATED,
            "query": "Confirm the OCR diagram reports the same availability as the specification.",
            "inv": _inv(tables=False),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="spec.md",
                    modality="document",
                    text="Gateway Alpha availability is 99.95%.",
                    entity_keys={"technology:gateway alpha"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="E2",
                    source_id="s2",
                    source_filename="arch.png",
                    modality="ocr",
                    text="Gateway Alpha availability 99.95% active",
                    entity_keys={"technology:gateway alpha"},
                ),
            ],
        },
        {
            "id": "corr_audio_video_temporal",
            "expected_status": VerificationStatus.CORROBORATED,
            "query": "Verify the audio recording aligns with the video slide for Valve V9.",
            "inv": _inv(tables=False),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="A1",
                    source_id="s1",
                    source_filename="briefing.wav",
                    modality="audio_transcript",
                    text="Valve V9 pressure was 42.50 kPa during test.",
                    entity_keys={"technology:valve v9"},
                    start_ms=10000,
                    end_ms=15000,
                ),
                NormalizedEvidenceItem(
                    evidence_id="O1",
                    source_id="s2",
                    source_filename="briefing.mp4",
                    modality="video_ocr",
                    text="Valve V9 pressure 42.5 kPa",
                    entity_keys={"technology:valve v9"},
                    start_ms=11500,
                    end_ms=13000,
                ),
            ],
        },
        # --- Conflict cases (expect CONFLICTING) ---
        {
            "id": "conf_num_pct",
            "expected_status": VerificationStatus.CONFLICTING,
            "expected_conflict": ConflictType.NUMERICAL_MISMATCH,
            "query": "Verify whether the CSV error rate matches the report.",
            "inv": _inv(),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="orion.pdf",
                    modality="document",
                    text="Project Orion error rate is 2.5%.",
                    entity_keys={"project:project orion"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="T1",
                    source_id="s2",
                    source_filename="orion.csv",
                    modality="table",
                    text="error_rate=14.8",
                    entity_keys={"project:project orion"},
                    raw={"computed_summary": {"exact_metrics": {"error rate": "14.8"}}},
                ),
            ],
        },
        {
            "id": "conf_num_decimal_precision",
            "expected_status": VerificationStatus.CONFLICTING,
            "expected_conflict": ConflictType.NUMERICAL_MISMATCH,
            "query": "Verify spreadsheet precision metric against specification.",
            "inv": _inv(),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="spec.md",
                    modality="document",
                    text="Motor X drift is 0.0050.",
                    entity_keys={"motor x"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="T1",
                    source_id="s2",
                    source_filename="drift.csv",
                    modality="table",
                    text="drift=0.0125",
                    entity_keys={"motor x"},
                    raw={"computed_summary": {"exact_metrics": {"drift": "0.0125"}}},
                ),
            ],
        },
        {
            "id": "conf_factual_state",
            "expected_status": VerificationStatus.CONFLICTING,
            "expected_conflict": ConflictType.FACTUAL_CONFLICT,
            "query": "Confirm encryption status in video OCR against the policy document.",
            "inv": _inv(tables=False),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="policy.md",
                    modality="document",
                    text="Module Z status is enabled.",
                    entity_keys={"technology:module z"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="O1",
                    source_id="s2",
                    source_filename="audit.mp4",
                    modality="video_ocr",
                    text="Module Z status disabled",
                    entity_keys={"technology:module z"},
                    start_ms=2000,
                    end_ms=4000,
                ),
            ],
        },
        {
            "id": "conf_temporal_date",
            "expected_status": VerificationStatus.CONFLICTING,
            "expected_conflict": ConflictType.TEMPORAL_MISMATCH,
            "query": "Verify the milestone date across the PDF and audio recording.",
            "inv": _inv(tables=False),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="plan.md",
                    modality="document",
                    text="Project Atlas release date occurred on 2025-03-01.",
                    entity_keys={"project:project atlas"},
                ),
                NormalizedEvidenceItem(
                    evidence_id="A1",
                    source_id="s2",
                    source_filename="call.wav",
                    modality="audio_transcript",
                    text="Project Atlas launched on 2025-04-15.",
                    entity_keys={"project:project atlas"},
                    start_ms=1000,
                    end_ms=4000,
                ),
            ],
        },
        # --- Insufficient evidence abstention cases ---
        {
            "id": "abs_missing_audio_video",
            "expected_status": VerificationStatus.INSUFFICIENT,
            "query": "Compare the audio lecture with the video clip.",
            "inv": _inv(tables=False, audio=False, video=False),
            "items": [],
        },
        {
            "id": "abs_missing_table",
            "expected_status": VerificationStatus.INSUFFICIENT,
            "query": "Verify whether the CSV spreadsheet supports the budget report.",
            "inv": _inv(tables=False, audio=False, video=False),
            "items": [
                NormalizedEvidenceItem(
                    evidence_id="E1",
                    source_id="s1",
                    source_filename="budget.md",
                    modality="document",
                    text="Budget estimate is $50000.",
                    entity_keys=set(),
                ),
            ],
        },
    ]

    status_matches = 0
    tp_conf = fp_conf = fn_conf = 0
    abs_expected = abs_correct = 0
    cited_syntheses = total_non_abs = 0
    max_neural_loaded = 0

    for c in cases:
        plan = decomposer.decompose(query=str(c["query"]), inventory=c["inv"])  # type: ignore[arg-type]
        rep = verifier.verify(plan=plan, items=c["items"])  # type: ignore[arg-type]
        max_neural_loaded = max(max_neural_loaded, rep.loaded_neural_models)
        exp = c["expected_status"]
        if rep.status == exp:
            status_matches += 1

        exp_is_conf = exp == VerificationStatus.CONFLICTING
        pred_is_conf = rep.status == VerificationStatus.CONFLICTING
        if exp_is_conf and pred_is_conf:
            tp_conf += 1
        elif (not exp_is_conf) and pred_is_conf:
            fp_conf += 1
        elif exp_is_conf and (not pred_is_conf):
            fn_conf += 1

        if exp == VerificationStatus.INSUFFICIENT:
            abs_expected += 1
            if rep.status == VerificationStatus.INSUFFICIENT:
                abs_correct += 1
        else:
            total_non_abs += 1
            synth = synthesizer.synthesize_local(question=str(c["query"]), report=rep)
            if synth.claims and all(cl.evidence_ids for cl in synth.claims):
                cited_syntheses += 1

    precision = tp_conf / (tp_conf + fp_conf) if (tp_conf + fp_conf) else 1.0
    recall = tp_conf / (tp_conf + fn_conf) if (tp_conf + fn_conf) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "phase": "13",
        "total_cases": len(cases),
        "overall_status_accuracy": round(status_matches / len(cases), 4),
        "conflict_precision": round(precision, 4),
        "conflict_recall": round(recall, 4),
        "conflict_f1": round(f1, 4),
        "false_positive_conflicts": fp_conf,
        "abstention_accuracy": round(abs_correct / abs_expected, 4) if abs_expected else 1.0,
        "synthesis_citation_coverage": (
            round(cited_syntheses / total_non_abs, 4) if total_non_abs else 1.0
        ),
        "loaded_neural_models_during_eval": max_neural_loaded,
    }
    print(json.dumps(metrics, indent=2))
    return 0 if status_matches == len(cases) and fp_conf == 0 and max_neural_loaded == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
