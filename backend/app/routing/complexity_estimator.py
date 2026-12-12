"""Deterministic query complexity estimation tuning retrieval breadth and context budgets."""

from __future__ import annotations

from backend.app.routing.contracts import (
    ExtractedQueryFeatures,
    QueryComplexity,
    QueryIntent,
)


class ComplexityEstimator:
    """Estimates LOW / MEDIUM / HIGH complexity with recommended top_k and candidate_multiplier."""

    def estimate(
        self,
        *,
        intent: QueryIntent,
        features: ExtractedQueryFeatures,
        secondary_intents: list[tuple[str, float]],
        base_top_k: int = 5,
        default_multiplier: int = 3,
    ) -> tuple[QueryComplexity, int, int]:
        modality_signals = sum(
            (
                1 if features.has_math_or_aggregation else 0,
                1 if features.has_visual_cue else 0,
                1 if features.has_audio_cue else 0,
                1 if features.has_video_cue else 0,
                1 if features.has_exact_identifier else 0,
            )
        )
        strong_secondary = any(score >= 0.20 for _name, score in secondary_intents)

        if (
            intent == QueryIntent.COMPARATIVE_SYNTHESIS
            or features.has_comparative_cue
            or features.clause_count >= 3
            or modality_signals >= 2
            or features.token_count >= 20
        ):
            rec_top_k = min(20, max(base_top_k, 8))
            rec_mult = max(default_multiplier, 4)
            return QueryComplexity.HIGH, rec_top_k, rec_mult

        if (
            intent
            in (
                QueryIntent.NUMERICAL_ANALYTICS,
                QueryIntent.AUDIO_TEMPORAL,
                QueryIntent.VIDEO_TEMPORAL,
            )
            or features.clause_count == 2
            or features.token_count >= 9
            or strong_secondary
        ):
            rec_top_k = max(base_top_k, 5)
            rec_mult = max(default_multiplier, 3)
            return QueryComplexity.MEDIUM, rec_top_k, rec_mult

        rec_top_k = min(base_top_k, 5)
        rec_mult = (
            min(default_multiplier, 2)
            if intent == QueryIntent.EXACT_IDENTIFIER
            else default_multiplier
        )
        return QueryComplexity.LOW, rec_top_k, rec_mult
