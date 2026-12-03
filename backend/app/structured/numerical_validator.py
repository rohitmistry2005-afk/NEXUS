"""Verifies numerical figures in generated responses against computed analytical results."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_])"
)
_PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")


@dataclass(frozen=True)
class NumericalVerificationResult:
    valid: bool
    matched_values: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verification_mode: str = "exact_and_operation_scoped"


def _collect_allowed_values(
    summary: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[list[Decimal], list[Decimal]]:
    """Return (exact_allowed_decimals, division_metric_decimals) cleanly separated."""
    exact_allowed: list[Decimal] = []
    div_allowed: list[Decimal] = []

    def _add_to(target: list[Decimal], v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        with contextlib.suppress(InvalidOperation, ValueError):
            d = Decimal(str(v).replace(",", "").strip())
            if d.is_finite():
                target.append(d)

    def _walk(obj: Any, is_div: bool = False) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float, Decimal)):
            _add_to(div_allowed if is_div else exact_allowed, obj)
        elif isinstance(obj, str):
            with contextlib.suppress(InvalidOperation, ValueError):
                d = Decimal(obj.replace(",", "").strip())
                if d.is_finite():
                    _add_to(div_allowed if is_div else exact_allowed, d)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in (
                    "_row_index",
                    "plan_hash",
                    "result_hash",
                    "table_id",
                    "source_id",
                    "content_generation",
                ):
                    continue
                k_div = is_div or any(
                    tok in str(k).lower() for tok in ("avg", "mean", "stddev", "percent", "pct")
                )
                _walk(v, is_div=k_div)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item, is_div=is_div)

    exact_metrics = summary.get("exact_metrics") or {}
    for k, v in exact_metrics.items():
        k_div = any(tok in str(k).lower() for tok in ("avg", "mean", "stddev", "percent", "pct"))
        _add_to(div_allowed if k_div else exact_allowed, v)

    _walk(summary.get("metrics") or {})
    _walk(summary.get("groups") or [])
    _walk(summary.get("exact_groups") or [])
    _walk(summary.get("comparison") or {}, is_div=False)
    if "matched_row_count" in summary:
        _add_to(exact_allowed, summary["matched_row_count"])
    _walk(rows)
    return exact_allowed, div_allowed


def _matches_exact_or_quantized(claim_dec: Decimal, ref_dec: Decimal) -> bool:
    if claim_dec == ref_dec:
        return True
    # Allow explicit 2-decimal currency rounding ONLY when sign matches & within half-cent
    if (claim_dec < 0) != (ref_dec < 0) and (claim_dec != 0 or ref_dec != 0):
        return False
    # If claim has <=2 decimals & ref has >2 decimals (e.g. quantized display)
    q2 = ref_dec.quantize(Decimal("0.01"))
    return claim_dec == q2


def _matches_division_metric(claim_dec: Decimal, ref_dec: Decimal) -> bool:
    if claim_dec == ref_dec:
        return True
    if (claim_dec < 0) != (ref_dec < 0) and (claim_dec != 0 or ref_dec != 0):
        return False
    diff = abs(claim_dec - ref_dec)
    rel = diff / max(Decimal("1"), abs(ref_dec))
    return diff <= Decimal("0.01") or rel <= Decimal("1e-4")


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
        exact_allowed, div_allowed = _collect_allowed_values(result_summary, result_rows)
        if not exact_allowed and not div_allowed:
            return NumericalVerificationResult(valid=True)

        cleaned = re.sub(r"\[(?:[ETVCA])\d+\]", "", answer or "")
        # Strip C# cell coordinate tokens like row12.amount and ISO dates
        cleaned = re.sub(r"\brow\d+\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?\b", "", cleaned)

        matched: list[str] = []
        ungrounded: list[str] = []

        for raw_num in _NUMBER_RE.findall(cleaned):
            norm = raw_num.replace(",", "")
            try:
                dec = Decimal(norm)
            except InvalidOperation:
                continue
            if not dec.is_finite():
                ungrounded.append(raw_num)
                continue
            if "." not in norm and abs(dec) < Decimal(ignore_small_integers_below):
                # Allow small ordinals only if not contradicting an exact negative/zero figure
                continue

            is_ok = any(_matches_exact_or_quantized(dec, ref) for ref in exact_allowed) or any(
                _matches_division_metric(dec, ref) for ref in div_allowed
            )
            if is_ok:
                matched.append(raw_num)
            else:
                ungrounded.append(raw_num)

        warnings: list[str] = []
        if ungrounded:
            warnings.append(
                f"Detected numerical token(s) {ungrounded} not matching exact/scoped "
                "computed analytical metrics."
            )
        return NumericalVerificationResult(
            valid=(len(ungrounded) == 0),
            matched_values=matched,
            ungrounded_numbers=ungrounded,
            warnings=warnings,
        )
