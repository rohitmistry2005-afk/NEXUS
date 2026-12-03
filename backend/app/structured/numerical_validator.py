"""Verifies numerical figures in generated responses against computed analytical results."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])")


@dataclass(frozen=True)
class NumericalVerificationResult:
    valid: bool
    matched_values: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _collect_allowed_numbers(summary: dict[str, Any], rows: list[dict[str, Any]]) -> list[Decimal]:
    allowed: list[Decimal] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float, Decimal)):
            with contextlib.suppress(InvalidOperation):
                allowed.append(Decimal(str(obj)))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k == "_row_index":
                    continue
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(summary)
    _walk(rows)
    return allowed


class NumericalValidator:
    """Checks computed numerical claims against deterministic AnalyticsEngine output."""

    @staticmethod
    def verify_answer_numbers(
        *,
        answer: str,
        result_summary: dict[str, Any],
        result_rows: list[dict[str, Any]],
        ignore_small_integers_below: int = 10,
    ) -> NumericalVerificationResult:
        allowed = _collect_allowed_numbers(result_summary, result_rows)
        if not allowed:
            return NumericalVerificationResult(valid=True)

        # Strip [T#], [E#], [V#], [C#] citation tags before checking numeric claims
        cleaned = re.sub(r"\[(?:[ETVC])\d+\]", "", answer or "")
        matched: list[str] = []
        ungrounded: list[str] = []

        for raw_num in _NUMBER_RE.findall(cleaned):
            norm = raw_num.replace(",", "")
            try:
                dec = Decimal(norm)
            except InvalidOperation:
                continue
            if "." not in norm and abs(dec) < Decimal(ignore_small_integers_below):
                # Allow small structural counts / ordinals cleanly
                continue
            if any(abs(dec - ref) <= Decimal("0.05") for ref in allowed):
                matched.append(raw_num)
            else:
                ungrounded.append(raw_num)

        warnings: list[str] = []
        if ungrounded:
            warnings.append(
                f"Detected numerical token(s) {ungrounded} not matching exact computed "
                "analytical metrics."
            )
        return NumericalVerificationResult(
            valid=(len(ungrounded) == 0),
            matched_values=matched,
            ungrounded_numbers=ungrounded,
            warnings=warnings,
        )
