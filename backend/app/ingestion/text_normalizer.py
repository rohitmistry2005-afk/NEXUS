"""Conservative text normalization preserving code, symbols, URLs, and provenance."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PDF_DEHYPHENATE_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(raw_text: str, *, preserve_formatting: bool = False) -> str:
    """Apply conservative Unicode and whitespace normalization without destructive stripping."""
    if not raw_text:
        return ""

    # Unicode NFC preserves canonical equivalence without breaking technical notation
    text = unicodedata.normalize("NFC", raw_text)
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and unsafe C0 control characters (keep \n and \t)
    text = _CONTROL_CHARS_RE.sub("", text)

    if preserve_formatting:
        # For code blocks / structured preformatted blocks, trim outer blank lines only
        return text.strip("\n")

    # Repair clear hyphenated line breaks typical in PDF extraction
    text = _PDF_DEHYPHENATE_RE.sub(r"\1\2", text)

    # Collapse repeated inline spaces/tabs per line while keeping paragraph breaks
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()
