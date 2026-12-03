"""Deterministic column header canonicalization, strict Decimal/type inference, & ID safety."""

from __future__ import annotations

import contextlib
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from backend.app.structured.contracts import InferredColumnSpec, StructuredType

_CURRENCY_PREFIX_RE = re.compile(
    r"^(?:USD|EUR|GBP|INR|JPY|AUD|CAD|CHF|CNY|\$|€|£|¥|₹)\s*", re.IGNORECASE
)
_CURRENCY_SUFFIX_RE = re.compile(r"\s*(?:USD|EUR|GBP|INR|JPY|AUD|CAD)$", re.IGNORECASE)
_ID_HEADER_HINT_RE = re.compile(
    r"(?:^|_)(?:id|code|sku|zip|postal|pin|invoice|order|account|ssn|phone|ref|key)(?:$|_)",
    re.IGNORECASE,
)
_LEADING_ZERO_INT_RE = re.compile(r"^0\d+$")
_INT_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_PAREN_NEG_RE = re.compile(r"^\((.+)\)$")
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%m/%d/%Y", "%d-%b-%Y")
_DATETIME_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
)
_TRUE_TOKENS = frozenset({"true", "yes", "y"})
_FALSE_TOKENS = frozenset({"false", "no", "n"})
_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "-"})
_NON_FINITE_TOKENS = frozenset({"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


def slugify_identifier(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return (cleaned or fallback)[:64]


def canonicalize_headers(raw_headers: list[str]) -> list[tuple[str, str]]:
    """Return list of (raw_header, unique_canonical_name) without silent collisions."""
    used: dict[str, int] = {}
    out: list[tuple[str, str]] = []
    for idx, raw in enumerate(raw_headers):
        display = str(raw or "").strip() or f"col_{idx + 1}"
        base = slugify_identifier(display, f"col_{idx + 1}")
        cnt = used.get(base, 0) + 1
        used[base] = cnt
        canonical = base if cnt == 1 else f"{base}_{cnt}"
        out.append((display[:250], canonical))
    return out


def _is_null_str(val: str | None) -> bool:
    if val is None:
        return True
    return str(val).strip().lower() in _NULL_TOKENS


def _is_non_finite_token(val: str | None) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() in _NON_FINITE_TOKENS


def parse_typed_cell(raw_val: str | None, target_type: str) -> Any:
    """Parse a raw cell string according to inferred_type while preserving precision."""
    if _is_null_str(raw_val):
        return None
    s = str(raw_val).strip()

    if (
        target_type == StructuredType.IDENTIFIER.value
        or target_type == StructuredType.CATEGORICAL.value
        or target_type == StructuredType.TEXT.value
    ):
        return s

    if target_type == StructuredType.BOOLEAN.value:
        low = s.lower()
        if low in _TRUE_TOKENS:
            return True
        if low in _FALSE_TOKENS:
            return False
        return s

    if target_type == StructuredType.INTEGER.value:
        if _is_non_finite_token(s):
            return s
        try:
            return int(s.replace(",", ""))
        except ValueError:
            return s

    if target_type == StructuredType.FLOAT.value:
        if _is_non_finite_token(s):
            return s
        try:
            dec = Decimal(s.replace(",", ""))
            if not dec.is_finite():
                return s
            if abs(dec) > Decimal(9007199254740991) or Decimal(str(float(dec))) != dec:
                return format(dec.normalize(), "f") if "." in str(dec) else int(dec)
            return float(dec)
        except (InvalidOperation, ValueError):
            return s

    if target_type == StructuredType.DECIMAL_CURRENCY.value:
        parsed = try_parse_decimal_currency(s)
        # Keep exact Decimal string in JSON alongside numeric comparability cleanly
        return str(parsed) if parsed is not None else s

    if target_type == StructuredType.DATE.value:
        dt = try_parse_date(s)
        return dt.isoformat() if dt is not None else s

    if target_type == StructuredType.DATETIME.value:
        dtm = try_parse_datetime(s)
        return dtm.isoformat() if dtm is not None else s

    return s


def try_parse_decimal_currency(s: str) -> Decimal | None:
    text = s.strip()
    if not text:
        return None
    negative = False
    m_paren = _PAREN_NEG_RE.match(text)
    if m_paren:
        negative = True
        text = m_paren.group(1).strip()

    has_currency = bool(_CURRENCY_PREFIX_RE.search(text) or _CURRENCY_SUFFIX_RE.search(text))
    text = _CURRENCY_PREFIX_RE.sub("", text)
    text = _CURRENCY_SUFFIX_RE.sub("", text).strip()
    if negative and not text.startswith("-"):
        text = f"-{text}"
    text_no_comma = text.replace(",", "")
    if not has_currency and not _FLOAT_RE.match(text_no_comma):
        return None
    try:
        dec = Decimal(text_no_comma)
        return dec if dec.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def try_parse_date(s: str) -> date | None:
    text = s.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def try_parse_datetime(s: str) -> datetime | None:
    text = s.strip().rstrip("Z")
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def infer_column_type(
    raw_header: str, canonical_name: str, values: list[str | None]
) -> tuple[str, float, list[str]]:
    """Infer exact StructuredType with ID-preservation & currency/numeric safety."""
    notes: list[str] = []
    non_null = [str(v).strip() for v in values if not _is_null_str(v)]
    if not non_null:
        return StructuredType.NULL.value, 1.0, ["All values are null/empty."]

    total = len(non_null)
    has_leading_zero = any(_LEADING_ZERO_INT_RE.match(v) for v in non_null)
    id_hint = bool(_ID_HEADER_HINT_RE.search(canonical_name))

    if has_leading_zero:
        notes.append("Leading zeros detected; preserved as string identifier.")
        return StructuredType.IDENTIFIER.value, 0.95, notes

    # Check booleans
    bool_hits = sum(1 for v in non_null if v.lower() in (_TRUE_TOKENS | _FALSE_TOKENS))
    if bool_hits == total:
        return StructuredType.BOOLEAN.value, 1.0, notes

    # If column name hints identifier/code and values look ID-like (no currency symbols)
    has_currency_marker = any(
        _CURRENCY_PREFIX_RE.search(v) or _CURRENCY_SUFFIX_RE.search(v) for v in non_null
    )
    if id_hint and not has_currency_marker:
        return (
            StructuredType.IDENTIFIER.value,
            0.92,
            ["Identifier header hint preserved as string."],
        )

    # Check currency / decimal currency
    if has_currency_marker:
        cur_hits = sum(1 for v in non_null if try_parse_decimal_currency(v) is not None)
        if cur_hits / total >= 0.85:
            if cur_hits < total:
                notes.append(f"{total - cur_hits} non-numeric currency value(s) detected.")
            return StructuredType.DECIMAL_CURRENCY.value, round(cur_hits / total, 3), notes

    # Check integer
    int_hits = sum(1 for v in non_null if _INT_RE.match(v))
    if int_hits == total:
        return StructuredType.INTEGER.value, 1.0, notes

    # Check float / numeric (explicitly flag non-finite NaN/Inf tokens)
    num_hits = 0
    non_finite_hits = 0
    for v in non_null:
        if _is_non_finite_token(v):
            non_finite_hits += 1
            continue
        clean = v.replace(",", "")
        if _FLOAT_RE.match(clean):
            with contextlib.suppress(InvalidOperation):
                if Decimal(clean).is_finite():
                    num_hits += 1
    if non_finite_hits > 0:
        notes.append(f"{non_finite_hits} non-finite token(s) (NaN/Inf) detected.")
    if num_hits > 0 and (num_hits / total >= 0.85 or (num_hits + non_finite_hits) / total >= 0.85):
        if num_hits < total:
            notes.append(
                f"{total - num_hits} mixed or non-finite value(s) detected in numeric column."
            )
        return StructuredType.FLOAT.value, round(num_hits / total, 3), notes

    # Check datetime vs date
    dt_hits = sum(1 for v in non_null if try_parse_datetime(v) is not None)
    if dt_hits / total >= 0.9:
        return StructuredType.DATETIME.value, round(dt_hits / total, 3), notes
    d_hits = sum(1 for v in non_null if try_parse_date(v) is not None)
    if d_hits / total >= 0.9:
        return StructuredType.DATE.value, round(d_hits / total, 3), notes

    # Check alphanumeric code / identifier pattern
    distinct = len(set(non_null))
    if (
        distinct == total
        and total >= 3
        and all(" " not in v and len(v) <= 48 for v in non_null)
        and any(any(ch.isdigit() for ch in v) and any(ch.isalpha() for ch in v) for v in non_null)
    ):
        return StructuredType.IDENTIFIER.value, 0.85, notes

    # Categorical vs free text
    avg_len = sum(len(v) for v in non_null) / total
    if avg_len <= 48 and (distinct <= min(50, max(2, int(total * 0.6))) or total <= 10):
        return StructuredType.CATEGORICAL.value, 0.9, notes
    return StructuredType.TEXT.value, 0.85, notes


def summarize_column_spec(
    *,
    col_idx: int,
    raw_header: str,
    canonical_name: str,
    raw_values: list[str | None],
) -> InferredColumnSpec:
    inferred_type, conf, notes = infer_column_type(raw_header, canonical_name, raw_values)
    null_count = sum(1 for v in raw_values if _is_null_str(v))
    parsed_vals = [parse_typed_cell(v, inferred_type) for v in raw_values]
    non_null_parsed = [p for p in parsed_vals if p is not None]
    distinct_count = len({str(p) for p in non_null_parsed})

    min_v: str | None = None
    max_v: str | None = None
    mean_v: float | None = None
    sum_v: str | None = None

    if inferred_type in (StructuredType.INTEGER.value, StructuredType.FLOAT.value):
        nums: list[Decimal] = []
        for p in non_null_parsed:
            if isinstance(p, bool) or p is None:
                continue
            with contextlib.suppress(InvalidOperation, ValueError):
                d = Decimal(str(p))
                if d.is_finite():
                    nums.append(d)
        if nums:
            min_v = str(min(nums))
            max_v = str(max(nums))
            total_dec = sum(nums, Decimal(0))
            sum_v = str(total_dec)
            mean_dec = total_dec / Decimal(len(nums))
            mean_v = (
                float(round(mean_dec, 6)) if abs(mean_dec) <= Decimal(9007199254740991) else None
            )
    elif inferred_type == StructuredType.DECIMAL_CURRENCY.value:
        decs: list[Decimal] = []
        for p in non_null_parsed:
            if isinstance(p, bool) or p is None:
                continue
            with contextlib.suppress(InvalidOperation, ValueError):
                d = Decimal(str(p))
                if d.is_finite():
                    decs.append(d)
        if decs:
            min_v = str(min(decs))
            max_v = str(max(decs))
            total_dec = sum(decs, Decimal(0))
            sum_v = str(total_dec)
            mean_dec = total_dec / Decimal(len(decs))
            mean_v = (
                float(round(mean_dec, 6)) if abs(mean_dec) <= Decimal(9007199254740991) else None
            )
    elif (
        inferred_type in (StructuredType.DATE.value, StructuredType.DATETIME.value)
        and non_null_parsed
    ):
        strs = sorted(str(p) for p in non_null_parsed)
        min_v, max_v = strs[0], strs[-1]

    samples: list[Any] = []
    seen_s: set[str] = set()
    for p in non_null_parsed:
        sp = str(p)
        if sp not in seen_s:
            seen_s.add(sp)
            samples.append(p)
        if len(samples) >= 5:
            break

    return InferredColumnSpec(
        column_index=col_idx,
        raw_header=raw_header,
        canonical_name=canonical_name,
        inferred_type=inferred_type,
        nullable=null_count > 0,
        distinct_count=distinct_count,
        null_count=null_count,
        min_value=min_v,
        max_value=max_v,
        mean_value=mean_v,
        sum_value=sum_v,
        sample_values=samples,
        type_confidence=conf,
        quality_notes=notes,
    )
