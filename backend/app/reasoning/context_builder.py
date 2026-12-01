"""Context window budgeter assigning server-controlled E1..Ek identifiers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings
from backend.app.providers.contracts import PromptEvidence


@dataclass(frozen=True)
class BuiltContext:
    """Token-budgeted evidence bundle and bounded conversation turns ready for generation."""

    evidences: list[PromptEvidence]
    evidence_map: dict[str, dict[str, Any]]
    conversation_history: list[dict[str, str]]
    estimated_input_tokens: int
    warnings: list[str] = field(default_factory=list)


class ContextBuilder:
    """Assigns deterministic evidence IDs (E1..Ek) and enforces context size budgets."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _approx_tokens(text: str) -> int:
        cleaned = (text or "").strip()
        return max(1, len(cleaned) // 4) if cleaned else 0

    def build(
        self,
        *,
        question: str,
        selected_candidates: list[dict[str, Any]],
        recent_messages: list[dict[str, str]],
        system_instructions: str,
    ) -> BuiltContext:
        budget = self._settings.generation_max_input_tokens
        used_tokens = self._approx_tokens(system_instructions) + self._approx_tokens(question) + 64
        warnings: list[str] = []

        # 1. Include evidence passages first (preserving verbatim text; never slicing mid-meaning)
        prompt_evidences: list[PromptEvidence] = []
        evidence_map: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(selected_candidates, start=1):
            ev_id = f"E{idx}"
            ev_tokens = self._approx_tokens(item["text"]) + 24
            if prompt_evidences and (used_tokens + ev_tokens > budget):
                warnings.append(
                    f"Stopped adding evidence at {ev_id} to stay within {budget} input tokens."
                )
                break
            used_tokens += ev_tokens
            pe = PromptEvidence(
                evidence_id=ev_id,
                source_id=str(item["source_id"]),
                chunk_id=str(item["chunk_id"]),
                source_filename=str(item["source_filename"]),
                content_generation=int(item["content_generation"]),
                chunk_content_hash=str(item.get("chunk_content_hash") or ""),
                text=str(item["text"]),
                score=float(item["score"]),
                page_number=item.get("page_number"),
                heading_path=list(item.get("heading_path") or []),
                line_start=item.get("line_start"),
                line_end=item.get("line_end"),
            )
            prompt_evidences.append(pe)
            evidence_map[ev_id] = item

        # 2. Include bounded recent completed turns (up to rag_max_conversation_turns) within budget
        max_turns = self._settings.rag_max_conversation_turns
        candidate_turns = recent_messages[-max_turns:] if max_turns > 0 else []
        selected_turns: list[dict[str, str]] = []
        for turn in reversed(candidate_turns):
            turn_text = (turn.get("content") or "").strip()
            if not turn_text:
                continue
            turn_tokens = self._approx_tokens(turn_text) + 8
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
            warnings=warnings,
        )
