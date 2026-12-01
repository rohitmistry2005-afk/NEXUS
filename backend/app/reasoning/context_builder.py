"""Strict context window budgeter assigning server-controlled E1..Ek identifiers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import ContextBudgetExceededError
from backend.app.providers.contracts import PromptEvidence

_TOKEN_ESTIMATION_METHOD = "char_div_4_approx"
_SCHEMA_OVERHEAD_TOKENS = 96
_EVIDENCE_METADATA_TOKENS = 24
_TURN_OVERHEAD_TOKENS = 8


@dataclass(frozen=True)
class BuiltContext:
    """Token-budgeted evidence bundle and bounded conversation turns ready for generation."""

    evidences: list[PromptEvidence]
    evidence_map: dict[str, dict[str, Any]]
    conversation_history: list[dict[str, str]]
    estimated_input_tokens: int
    total_context_chars: int
    token_estimation_method: str = _TOKEN_ESTIMATION_METHOD
    warnings: list[str] = field(default_factory=list)


class ContextBuilder:
    """Assigns deterministic E1..Ek IDs and enforces strict token/char limits on ALL items."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _approx_tokens(text: str) -> int:
        cleaned = (text or "").strip()
        return max(1, (len(cleaned) + 3) // 4) if cleaned else 0

    def build(
        self,
        *,
        question: str,
        selected_candidates: list[dict[str, Any]],
        recent_messages: list[dict[str, str]],
        system_instructions: str,
    ) -> BuiltContext:
        budget = self._settings.generation_max_input_tokens
        max_chars = self._settings.rag_max_context_chars
        reserved_base = (
            self._approx_tokens(system_instructions)
            + self._approx_tokens(question)
            + _SCHEMA_OVERHEAD_TOKENS
        )
        if reserved_base >= budget:
            raise ContextBudgetExceededError(
                "Question and system overhead exceed configured input token budget.",
                details={
                    "estimated_overhead_tokens": reserved_base,
                    "budget_tokens": budget,
                    "token_estimation_method": _TOKEN_ESTIMATION_METHOD,
                },
            )

        used_tokens = reserved_base
        used_chars = 0
        warnings: list[str] = []

        # 1. Include bounded evidence passages strictly checking EVERY item including the first (E1)
        prompt_evidences: list[PromptEvidence] = []
        evidence_map: dict[str, dict[str, Any]] = {}
        next_idx = 1
        skipped_oversized = 0

        for item in selected_candidates:
            ev_text = str(item["text"])
            ev_tokens = self._approx_tokens(ev_text) + _EVIDENCE_METADATA_TOKENS
            ev_chars = len(ev_text)

            if (used_tokens + ev_tokens > budget) or (used_chars + ev_chars > max_chars):
                skipped_oversized += 1
                warnings.append(
                    f"Skipped evidence from '{item.get('source_filename')}' to stay within "
                    f"{budget} estimated input tokens / {max_chars} chars."
                )
                continue

            ev_id = f"E{next_idx}"
            next_idx += 1
            used_tokens += ev_tokens
            used_chars += ev_chars
            pe = PromptEvidence(
                evidence_id=ev_id,
                source_id=str(item["source_id"]),
                chunk_id=str(item["chunk_id"]),
                source_filename=str(item["source_filename"]),
                content_generation=int(item["content_generation"]),
                chunk_content_hash=str(item.get("chunk_content_hash") or ""),
                text=ev_text,
                score=float(item["score"]),
                page_number=item.get("page_number"),
                heading_path=list(item.get("heading_path") or []),
                line_start=item.get("line_start"),
                line_end=item.get("line_end"),
            )
            prompt_evidences.append(pe)
            evidence_map[ev_id] = item

        if selected_candidates and not prompt_evidences:
            raise ContextBudgetExceededError(
                "All retrieved evidence passages exceed the configured input context budget.",
                details={
                    "candidates_count": len(selected_candidates),
                    "budget_tokens": budget,
                    "max_context_chars": max_chars,
                    "estimated_base_tokens": reserved_base,
                    "token_estimation_method": _TOKEN_ESTIMATION_METHOD,
                },
            )

        # 2. Include bounded recent completed turns within remaining input token budget
        max_turns = self._settings.rag_max_conversation_turns
        candidate_turns = recent_messages[-max_turns:] if max_turns > 0 else []
        selected_turns: list[dict[str, str]] = []
        for turn in reversed(candidate_turns):
            turn_text = (turn.get("content") or "").strip()
            if not turn_text:
                continue
            turn_tokens = self._approx_tokens(turn_text) + _TURN_OVERHEAD_TOKENS
            if used_tokens + turn_tokens > budget:
                warnings.append("Truncated older conversation history to respect token budget.")
                break
            used_tokens += turn_tokens
            selected_turns.append({"role": turn["role"], "content": turn_text})
        selected_turns.reverse()

        return BuiltContext(
            evidences=prompt_evidences,
            evidence_map=evidence_map,
            conversation_history=selected_turns,
            estimated_input_tokens=used_tokens,
            total_context_chars=used_chars,
            token_estimation_method=_TOKEN_ESTIMATION_METHOD,
            warnings=list(dict.fromkeys(warnings)),
        )
