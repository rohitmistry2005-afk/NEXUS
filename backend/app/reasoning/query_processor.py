"""Question normalization, KB/conversation scoping, and follow-up query preparation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConversationScopeMismatchError,
    InvalidChatRequestError,
)
from backend.app.ml.text_encoder import TextEncoder

_DEICTIC_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|those|these|that|this|above|previous|former|latter|more details)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PreparedQuery:
    """Validated query preserving original technical text alongside retrieval query."""

    original_question: str
    retrieval_query: str
    used_followup_context: bool
    warnings: list[str]


class QueryProcessor:
    """Validates questions and builds bounded retrieval queries without altering code/numbers."""

    def __init__(self, settings: Settings, text_encoder: TextEncoder) -> None:
        self._settings = settings
        self._encoder = text_encoder

    def prepare(
        self,
        *,
        question: str,
        requested_kb_id: str,
        conversation_kb_id: str | None = None,
        recent_messages: list[dict[str, str]] | None = None,
    ) -> PreparedQuery:
        if conversation_kb_id is not None and conversation_kb_id != requested_kb_id:
            raise ConversationScopeMismatchError(
                "Conversation belongs to a different knowledge base.",
                details={
                    "conversation_knowledge_base_id": conversation_kb_id,
                    "requested_knowledge_base_id": requested_kb_id,
                },
            )

        normalized = unicodedata.normalize("NFC", question or "").strip()
        if not normalized:
            raise InvalidChatRequestError("Question cannot be empty or whitespace-only.")
        if len(normalized) > 2000:
            raise InvalidChatRequestError(
                "Question exceeds maximum length of 2000 characters.",
                details={"length": len(normalized), "max_length": 2000},
            )

        warnings: list[str] = []
        # Verify the standalone question itself fits MiniLM without silent truncation
        self._encoder.validate_token_lengths([normalized], context_role="query")

        retrieval_query = normalized
        used_followup = False

        # Augment short/deictic follow-ups with immediate prior user turn if within seq limit
        if recent_messages and (
            len(normalized.split()) <= 8 or _DEICTIC_FOLLOWUP_RE.search(normalized)
        ):
            prior_user_turns = [
                m["content"].strip()
                for m in recent_messages
                if m.get("role") == "user" and m.get("content", "").strip()
            ]
            if prior_user_turns:
                candidate_query = f"{prior_user_turns[-1]} {normalized}"
                try:
                    tok_count = self._encoder.count_tokens_with_special_tokens(candidate_query)
                    if tok_count <= self._encoder.max_sequence_length:
                        retrieval_query = candidate_query
                        used_followup = True
                    else:
                        warnings.append(
                            "Follow-up context omitted from retrieval query to respect "
                            "embedding sequence limit without truncation."
                        )
                except Exception:
                    warnings.append(
                        "Standalone question used because contextual query check could not run."
                    )

        return PreparedQuery(
            original_question=normalized,
            retrieval_query=retrieval_query,
            used_followup_context=used_followup,
            warnings=warnings,
        )
