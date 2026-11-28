"""Lightweight tokenizer loader and manager for token-aware chunking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from backend.app.core.config import Settings
from backend.app.core.exceptions import TokenizerUnavailableError

DEFAULT_TOKENIZER_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOKENIZER_SUBDIR = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class TokenizedText:
    ids: list[int]
    tokens: list[str]
    offsets: list[tuple[int, int]]


class TokenizerManager:
    """Manages project-local tokenizer loading and deterministic token counting."""

    def __init__(self, settings: Settings, *, allow_fallback: bool = False) -> None:
        self._settings = settings
        self._allow_fallback = allow_fallback
        self._tokenizer: Tokenizer | None = None
        self._provenance: dict[str, Any] = {}
        self._mode: str = "uninitialized"

    @property
    def tokenizer_dir(self) -> Path:
        return self._settings.resolved_tokenizer_dir / DEFAULT_TOKENIZER_SUBDIR

    @property
    def tokenizer_file(self) -> Path:
        return self.tokenizer_dir / "tokenizer.json"

    @property
    def provenance_file(self) -> Path:
        return self.tokenizer_dir / "provenance.json"

    def ensure_loaded(self) -> None:
        if self._mode != "uninitialized":
            return

        if self.tokenizer_file.exists():
            self._tokenizer = Tokenizer.from_file(str(self.tokenizer_file))
            # Disable truncation/padding so we inspect exact full token sequences safely
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
            if self.provenance_file.exists():
                self._provenance = json.loads(self.provenance_file.read_text(encoding="utf-8"))
            self._mode = "hf_tokenizers"
            return

        if self._allow_fallback:
            self._mode = "whitespace_approx_fallback"
            return

        raise TokenizerUnavailableError(
            "Required all-MiniLM-L6-v2 tokenizer.json artifact is missing.",
            details={"expected_path": str(self.tokenizer_file.name)},
        )

    @property
    def is_model_compatible(self) -> bool:
        self.ensure_loaded()
        return self._mode == "hf_tokenizers"

    @property
    def identifier(self) -> str:
        self.ensure_loaded()
        if self._mode == "hf_tokenizers":
            return str(self._provenance.get("repo", DEFAULT_TOKENIZER_ID))
        return "whitespace_approx_fallback"

    @property
    def version(self) -> str:
        self.ensure_loaded()
        if self._mode == "hf_tokenizers":
            return str(self._provenance.get("revision", "local"))[:16]
        return "fallback-1"

    def encode_with_offsets(self, text: str) -> TokenizedText:
        self.ensure_loaded()
        if not text:
            return TokenizedText(ids=[], tokens=[], offsets=[])

        if self._mode == "hf_tokenizers" and self._tokenizer is not None:
            enc = self._tokenizer.encode(text, add_special_tokens=False)
            return TokenizedText(
                ids=list(enc.ids),
                tokens=list(enc.tokens),
                offsets=[(int(s), int(e)) for s, e in enc.offsets],
            )

        # Explicitly flagged non-model-compatible fallback (only when allow_fallback=True)
        tokens: list[str] = []
        offsets: list[tuple[int, int]] = []
        idx = 0
        for part in text.split(" "):
            if part:
                start = text.find(part, idx)
                end = start + len(part)
                tokens.append(part)
                offsets.append((start, end))
                idx = end
        return TokenizedText(ids=list(range(len(tokens))), tokens=tokens, offsets=offsets)

    def count_tokens(self, text: str) -> int:
        return len(self.encode_with_offsets(text).ids)
