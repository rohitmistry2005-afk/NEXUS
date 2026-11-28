"""Lightweight tokenizer loader, checksum verifier, and manifest manager."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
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


@dataclass(frozen=True)
class TokenizerArtifactManifest:
    model_id: str
    repository_id: str
    revision: str
    relative_path: str
    expected_checksum: str
    actual_checksum: str
    file_size_bytes: int
    verification_status: str
    verified_at_utc: str


class TokenizerManager:
    """Manages project-local tokenizer loading, checksum verification, and token counting."""

    def __init__(self, settings: Settings, *, allow_fallback: bool = False) -> None:
        self._settings = settings
        self._allow_fallback = allow_fallback
        self._tokenizer: Tokenizer | None = None
        self._provenance: dict[str, Any] = {}
        self._manifest: TokenizerArtifactManifest | None = None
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
            raw_bytes = self.tokenizer_file.read_bytes()
            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            actual_size = len(raw_bytes)

            prov: dict[str, Any] = {}
            if self.provenance_file.exists():
                try:
                    prov = json.loads(self.provenance_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise TokenizerUnavailableError(
                        "Tokenizer provenance manifest is malformed.",
                        details={"error": exc.__class__.__name__},
                    ) from exc

            expected_sha = str(
                prov.get("expected_sha256")
                or prov.get("sha256")
                or self._settings.expected_tokenizer_sha256
            )
            expected_rev = str(
                prov.get("revision") or self._settings.expected_tokenizer_revision
            )
            expected_repo = str(prov.get("repo") or self._settings.expected_tokenizer_id)
            expected_size = prov.get("size_bytes")

            if expected_sha and actual_sha256 != expected_sha:
                raise TokenizerUnavailableError(
                    "Tokenizer artifact SHA-256 checksum verification failed.",
                    details={
                        "expected_sha256": expected_sha,
                        "actual_sha256": actual_sha256,
                    },
                )
            if expected_size is not None and int(expected_size) != actual_size:
                raise TokenizerUnavailableError(
                    "Tokenizer artifact file size mismatch.",
                    details={"expected_size": int(expected_size), "actual_size": actual_size},
                )
            if (
                self._settings.expected_tokenizer_sha256
                and actual_sha256 != self._settings.expected_tokenizer_sha256
            ):
                raise TokenizerUnavailableError(
                    "Tokenizer artifact checksum does not match configured approved baseline.",
                    details={"actual_sha256": actual_sha256},
                )

            try:
                self._tokenizer = Tokenizer.from_file(str(self.tokenizer_file))
                self._tokenizer.no_truncation()
                self._tokenizer.no_padding()
            except Exception as exc:
                raise TokenizerUnavailableError(
                    "Failed to load verified tokenizer.json artifact.",
                    details={"error": exc.__class__.__name__},
                ) from exc

            self._provenance = prov
            self._manifest = TokenizerArtifactManifest(
                model_id=str(prov.get("model_id", "all-MiniLM-L6-v2")),
                repository_id=expected_repo,
                revision=expected_rev,
                relative_path="tokenizers/all-MiniLM-L6-v2/tokenizer.json",
                expected_checksum=expected_sha,
                actual_checksum=actual_sha256,
                file_size_bytes=actual_size,
                verification_status="VERIFIED",
                verified_at_utc=datetime.now(UTC).isoformat(),
            )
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

    @property
    def full_revision(self) -> str:
        self.ensure_loaded()
        if self._mode == "hf_tokenizers":
            return str(self._provenance.get("revision", "local"))
        return "fallback-1"

    @property
    def checksum(self) -> str:
        self.ensure_loaded()
        if self._manifest is not None:
            return self._manifest.actual_checksum
        return "fallback-unverified"

    def get_manifest(self) -> TokenizerArtifactManifest | None:
        self.ensure_loaded()
        return self._manifest

    def verify_compatibility(
        self,
        *,
        expected_identifier: str,
        expected_revision: str,
        expected_checksum: str | None = None,
    ) -> bool:
        self.ensure_loaded()
        if not self.is_model_compatible or self._manifest is None:
            return False
        if self._manifest.repository_id != expected_identifier:
            return False
        if self._manifest.revision != expected_revision:
            return False
        return not (expected_checksum and self._manifest.actual_checksum != expected_checksum)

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

    def count_tokens_with_special_tokens(self, text: str) -> int:
        """Count tokens including model special tokens ([CLS], [SEP])."""
        self.ensure_loaded()
        if not text:
            return 0
        if self._mode == "hf_tokenizers" and self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=True).ids)
        return self.count_tokens(text) + 2
