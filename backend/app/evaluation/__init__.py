"""Deterministic retrieval, citation, RAG answer quality, and latency evaluation helpers."""

from backend.app.evaluation.citation_metrics import (
    compute_citation_coverage,
    compute_citation_validity_rate,
    extract_cited_evidence_ids,
)
from backend.app.evaluation.generation_benchmark import percentile, summarize_latencies
from backend.app.evaluation.ocr_metrics import (
    compute_cer,
    compute_wer,
    summarize_ocr_evaluation,
)
from backend.app.evaluation.rag_metrics import (
    compute_abstention_metrics,
    compute_answer_token_f1,
    compute_token_overlap_recall,
)
from backend.app.evaluation.retrieval_metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from backend.app.evaluation.visual_retrieval_metrics import evaluate_visual_queries

__all__ = [
    "compute_abstention_metrics",
    "compute_answer_token_f1",
    "compute_cer",
    "compute_citation_coverage",
    "compute_citation_validity_rate",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_token_overlap_recall",
    "compute_wer",
    "evaluate_visual_queries",
    "extract_cited_evidence_ids",
    "percentile",
    "summarize_latencies",
    "summarize_ocr_evaluation",
]
