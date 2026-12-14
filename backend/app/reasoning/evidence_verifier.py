"""Deterministic Decimal-preserving cross-modal evidence verification & conflict detection."""

from __future__ import annotations

import contextlib
import re
import time
from decimal import Decimal, InvalidOperation

from backend.app.core.config import Settings
from backend.app.reasoning.cross_modal_correlator import (
    CrossModalCorrelator,
    NormalizedEvidenceItem,
)
from backend.app.reasoning.multimodal_contracts import (
    ConflictType,
    CorroboratedClaim,
    CrossModalConflict,
    CrossModalVerificationReport,
    ExtractedMetricClaim,
    VerificationStatus,
)
from backend.app.reasoning.query_decomposer import DecompositionPlan

_LABELED_NUM_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{1,28}(?:\s+[A-Za-z][A-Za-z0-9_-]{1,24}){0,2})\s*"
    r"(?:is|was|are|were|equals|=|:|of|at|reached|reported|measured|dropped\s+to|rose\s+to)?\s*"
    r"([$]?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(%|percent|pct|ms|sec|seconds|kb|mb|gb|kpa|usd)?(?![A-Za-z0-9_-])",
    re.I,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_STOP_METRIC_WORDS = frozenset(
    {
        "phase",
        "section",
        "chapter",
        "page",
        "row",
        "column",
        "table",
        "step",
        "hop",
        "hops",
        "zone",
        "sector",
        "module",
        "engine",
        "valve",
        "version",
        "v",
        "cve",
        "err",
        "nx",
        "the",
        "this",
        "that",
        "and",
        "with",
        "from",
        "into",
        "after",
        "before",
    }
)

_STATE_GROUPS: tuple[tuple[str, str], ...] = (
    ("active", "inactive"),
    ("active", "standby"),
    ("active", "disabled"),
    ("enabled", "disabled"),
    ("open", "closed"),
    ("passed", "failed"),
    ("true", "false"),
    ("supported", "unsupported"),
    ("compliant", "non-compliant"),
    ("approved", "rejected"),
)
_OPPOSITE_MAP: dict[str, set[str]] = {}
for _a, _b in _STATE_GROUPS:
    _OPPOSITE_MAP.setdefault(_a, set()).add(_b)
    _OPPOSITE_MAP.setdefault(_b, set()).add(_a)

_STATE_WORD_RE = re.compile(
    r"\b(active|inactive|standby|enabled|disabled|open|closed|passed|failed|"
    r"true|false|supported|unsupported|compliant|non-compliant|approved|rejected)\b",
    re.I,
)


def _normalize_metric_label(
    raw_label: str,
    raw_unit: str = "",
    entity_tokens: set[str] | None = None,
) -> tuple[str, str]:
    cleaned = raw_label.lower().replace("_", " ").replace("-", " ")
    tokens = [
        t
        for t in cleaned.split()
        if t
        not in {
            "is",
            "was",
            "are",
            "were",
            "of",
            "at",
            "the",
            "a",
            "an",
            "in",
            "for",
            "to",
            "by",
            "on",
            "reported",
            "measured",
            "reached",
        }
    ]
    unit = raw_unit.lower().strip()
    if unit in ("pct", "percent"):
        unit = "%"
    elif unit == "seconds":
        unit = "sec"
    # Strip trailing unit hint words from label so `uptime_pct` matches `uptime 98%`
    if tokens and tokens[-1] in ("pct", "percent", "percentage"):
        tokens = tokens[:-1]
        unit = unit or "%"
    elif tokens and tokens[-1] in ("ms", "sec", "seconds", "kb", "mb", "gb", "kpa", "usd"):
        unit = unit or ("sec" if tokens[-1] == "seconds" else tokens[-1])
        tokens = tokens[:-1]
    if len(tokens) > 1 and tokens[0] in {"total", "overall", "reported", "measured", "estimated"}:
        tokens = tokens[1:]
    if entity_tokens:
        stripped = [t for t in tokens if t not in entity_tokens]
        if stripped:
            tokens = stripped
    if len(tokens) > 2:
        tokens = tokens[-2:]
    label = " ".join(tokens).strip()
    return label, unit


def _to_decimal(num_str: str) -> Decimal | None:
    clean = num_str.replace("$", "").replace(",", "").strip()
    if not clean:
        return None
    with contextlib.suppress(InvalidOperation, ValueError):
        d = Decimal(clean)
        if d.is_finite():
            return d
    return None


class CrossModalEvidenceVerifier:
    """Extracts & cross-checks claims across modalities using exact Decimal arithmetic."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        correlator: CrossModalCorrelator | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._correlator = correlator or CrossModalCorrelator()

    def extract_claims(self, item: NormalizedEvidenceItem) -> list[ExtractedMetricClaim]:
        claims: list[ExtractedMetricClaim] = []
        seen_keys: set[tuple[str, str]] = set()
        ent_list = sorted(item.entity_keys)

        def _add_claim(
            *,
            claim_key: str,
            metric_label: str,
            dec_val: Decimal | None,
            raw_val: str,
            unit: str,
            state_token: str | None = None,
            polarity: str = "AFFIRMATIVE",
            extra_ents: list[str] | None = None,
            snippet: str,
        ) -> None:
            sig = (claim_key, raw_val.lower())
            if sig in seen_keys:
                return
            seen_keys.add(sig)
            claims.append(
                ExtractedMetricClaim(
                    claim_key=claim_key,
                    metric_label=metric_label,
                    decimal_value=dec_val,
                    raw_value=raw_val,
                    unit=unit,
                    polarity=polarity,
                    state_token=state_token,
                    source_id=item.source_id,
                    source_filename=item.source_filename,
                    evidence_id=item.evidence_id,
                    modality=item.modality,
                    snippet=snippet[:300],
                    entity_keys=list(extra_ents if extra_ents is not None else ent_list),
                    timestamp_ms=item.start_ms,
                )
            )

        if item.modality == "table":
            comp_sum = item.raw.get("computed_summary") or {}
            qplan = item.raw.get("query_plan") or {}
            plan_col = str(qplan.get("metric_column") or qplan.get("target_column") or "").strip()
            exact_metrics = comp_sum.get("exact_metrics") or {}
            for mk, mv in exact_metrics.items():
                dec = _to_decimal(str(mv))
                if dec is not None:
                    lbl, u = _normalize_metric_label(str(mk))
                    if lbl:
                        _add_claim(
                            claim_key=f"metric:{lbl}",
                            metric_label=lbl,
                            dec_val=dec,
                            raw_val=str(mv),
                            unit=u,
                            snippet=f"{mk}={mv}",
                        )
                    if plan_col:
                        col_lbl, col_u = _normalize_metric_label(plan_col)
                        if col_lbl and col_lbl not in _STOP_METRIC_WORDS:
                            _add_claim(
                                claim_key=f"metric:{col_lbl}",
                                metric_label=col_lbl,
                                dec_val=dec,
                                raw_val=f"{dec}{col_u}",
                                unit=col_u,
                                snippet=f"{mk}({plan_col})={mv}",
                            )

            rows = list(item.raw.get("computed_rows") or []) + list(
                item.raw.get("sample_rows") or []
            )
            for row in rows[:20]:
                if not isinstance(row, dict):
                    continue
                row_ents = [
                    str(v).strip().lower()
                    for k, v in row.items()
                    if str(k) != "_row_index"
                    and isinstance(v, str)
                    and len(v.strip()) >= 2
                    and _to_decimal(v) is None
                ]
                merged_ents = list(dict.fromkeys([*ent_list, *row_ents]))
                for col_k, col_v in row.items():
                    if str(col_k) == "_row_index" or col_v is None:
                        continue
                    col_str = str(col_k).strip()
                    val_str = str(col_v).strip()
                    dec = _to_decimal(val_str.rstrip("%"))
                    if dec is not None:
                        lbl, u = _normalize_metric_label(
                            col_str, "%" if val_str.endswith("%") else ""
                        )
                        if lbl and lbl not in _STOP_METRIC_WORDS:
                            _add_claim(
                                claim_key=f"metric:{lbl}",
                                metric_label=lbl,
                                dec_val=dec,
                                raw_val=f"{dec}{u}",
                                unit=u,
                                extra_ents=merged_ents,
                                snippet=f"{col_str}={val_str}",
                            )
                    else:
                        sm = _STATE_WORD_RE.fullmatch(val_str)
                        if sm:
                            st = sm.group(1).lower()
                            target_ent = row_ents[0] if row_ents else col_str.lower()
                            _add_claim(
                                claim_key=f"state:{target_ent}",
                                metric_label=col_str.lower(),
                                dec_val=None,
                                raw_val=st,
                                unit="",
                                state_token=st,
                                extra_ents=merged_ents,
                                snippet=f"{col_str}={val_str}",
                            )
            return claims

        # Unstructured text / OCR / audio / video_transcript / video_ocr
        text = item.text or ""
        ent_words = {
            w
            for ek in ent_list
            for w in ek.split(":", 1)[-1].replace("-", " ").split()
            if len(w) >= 2
        }
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            sent_clean = sent.strip()
            if not sent_clean:
                continue
            for m in _LABELED_NUM_RE.finditer(sent_clean):
                raw_lbl = m.group(1)
                raw_num = m.group(2)
                raw_unit = m.group(3) or ("$" if raw_num.startswith("$") else "")
                lbl, unit = _normalize_metric_label(
                    raw_lbl, raw_unit, entity_tokens=ent_words
                )
                if not lbl or lbl in _STOP_METRIC_WORDS or len(lbl) < 2:
                    continue
                if lbl.split()[-1] in _STOP_METRIC_WORDS and not unit:
                    continue
                dec = _to_decimal(raw_num)
                if dec is None:
                    continue
                # Skip plain 4-digit years (e.g. "year 2026") for metric comparison
                if (
                    not unit
                    and dec >= Decimal("1900")
                    and dec <= Decimal("2100")
                    and lbl in {"in", "on", "year"}
                ):
                    continue
                _add_claim(
                    claim_key=f"metric:{lbl}",
                    metric_label=lbl,
                    dec_val=dec,
                    raw_val=f"{dec}{unit}",
                    unit=unit,
                    snippet=sent_clean,
                )

            for sm in _STATE_WORD_RE.finditer(sent_clean):
                st = sm.group(1).lower()
                # Bind state claim to closest named entity or first entity in sentence
                bound_key = (
                    ent_list[0].split(":", 1)[-1] if ent_list else "subject"
                )
                sent_low = sent_clean.lower()
                for ek in ent_list:
                    ek_surf = ek.split(":", 1)[-1]
                    if ek_surf in sent_low:
                        bound_key = ek_surf
                        break
                _add_claim(
                    claim_key=f"state:{bound_key}",
                    metric_label=bound_key,
                    dec_val=None,
                    raw_val=st,
                    unit="",
                    state_token=st,
                    snippet=sent_clean,
                )

            dates = _ISO_DATE_RE.findall(sent_clean)
            if dates and ent_list:
                sent_low = sent_clean.lower()
                bound_key = next(
                    (
                        ek.split(":", 1)[-1]
                        for ek in ent_list
                        if ek.split(":", 1)[-1] in sent_low
                        and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", ek.split(":", 1)[-1])
                    ),
                    None,
                )
                if bound_key:
                    _add_claim(
                        claim_key=f"date:{bound_key}",
                        metric_label=bound_key,
                        dec_val=None,
                        raw_val=dates[0],
                        unit="iso_date",
                        snippet=sent_clean,
                    )
        return claims

    def verify(
        self,
        *,
        plan: DecompositionPlan,
        items: list[NormalizedEvidenceItem],
    ) -> CrossModalVerificationReport:
        started = time.perf_counter()
        modalities_covered = sorted({it.modality for it in items if it.modality})
        links = self._correlator.find_links(items)

        all_claims: list[ExtractedMetricClaim] = []
        for it in items:
            all_claims.extend(self.extract_claims(it))

        claims_by_key: dict[str, list[ExtractedMetricClaim]] = {}
        for cl in all_claims:
            claims_by_key.setdefault(cl.claim_key, []).append(cl)

        tol = self._settings.numerical_comparison_tolerance
        conflicts: list[CrossModalConflict] = []
        corroborated: list[CorroboratedClaim] = []
        seen_conflict_sigs: set[tuple[str, str, str]] = set()

        for ckey, clist in claims_by_key.items():
            distinct_sides = {(c.source_id, c.modality) for c in clist}
            if len(distinct_sides) < 2:
                continue

            if ckey.startswith("metric:"):
                metric_vals = [c for c in clist if c.decimal_value is not None]
                if len(metric_vals) < 2:
                    continue
                agreed_group: list[ExtractedMetricClaim] = []
                conflict_found = False
                for i in range(len(metric_vals)):
                    ca = metric_vals[i]
                    for j in range(i + 1, len(metric_vals)):
                        cb = metric_vals[j]
                        if ca.source_id == cb.source_id and ca.modality == cb.modality:
                            continue
                        assert ca.decimal_value is not None and cb.decimal_value is not None
                        diff = abs(ca.decimal_value - cb.decimal_value)
                        # Require matching units unless one side is an empty structured numeric unit
                        units_compat = ca.unit == cb.unit or not ca.unit or not cb.unit
                        if not units_compat:
                            continue
                        if diff <= tol:
                            agreed_group.extend([ca, cb])
                        elif self._settings.conflict_detection_enabled:
                            conflict_found = True
                            pair_sig = tuple(sorted([ca.evidence_id, cb.evidence_id]))
                            full_sig = (ckey, pair_sig[0], pair_sig[1])
                            if full_sig not in seen_conflict_sigs:
                                seen_conflict_sigs.add(full_sig)
                                denom = max(
                                    abs(ca.decimal_value), abs(cb.decimal_value), Decimal("1")
                                )
                                rel_diff = diff / denom
                                sev = "HIGH" if rel_diff > Decimal("0.05") else "MEDIUM"
                                conflicts.append(
                                    CrossModalConflict(
                                        conflict_id=f"CF{len(conflicts) + 1}",
                                        claim_key=ckey,
                                        conflict_type=ConflictType.NUMERICAL_MISMATCH,
                                        severity=sev,
                                        side_a_modality=ca.modality,
                                        side_a_source_id=ca.source_id,
                                        side_a_evidence_id=ca.evidence_id,
                                        side_a_value=ca.raw_value,
                                        side_a_citation=f"[{ca.evidence_id}]",
                                        side_b_modality=cb.modality,
                                        side_b_source_id=cb.source_id,
                                        side_b_evidence_id=cb.evidence_id,
                                        side_b_value=cb.raw_value,
                                        side_b_citation=f"[{cb.evidence_id}]",
                                        explanation=(
                                            f"{ca.metric_label}: {ca.modality} [{ca.evidence_id}] "
                                            f"reports {ca.raw_value} vs {cb.modality} "
                                            f"[{cb.evidence_id}] reports {cb.raw_value}."
                                        ),
                                    )
                                )
                if agreed_group and not conflict_found:
                    ev_ids = list(dict.fromkeys(c.evidence_id for c in agreed_group))
                    src_ids = list(dict.fromkeys(c.source_id for c in agreed_group))
                    mods = list(dict.fromkeys(c.modality for c in agreed_group))
                    if len(src_ids) >= 2 or len(mods) >= 2:
                        corroborated.append(
                            CorroboratedClaim(
                                claim_key=ckey,
                                statement=(
                                    f"{agreed_group[0].metric_label} verified at "
                                    f"{agreed_group[0].raw_value} across {', '.join(mods)}."
                                ),
                                modalities=mods,
                                source_ids=src_ids,
                                evidence_ids=ev_ids,
                                agreed_value=agreed_group[0].raw_value,
                                confidence=0.95,
                            )
                        )

            elif ckey.startswith("state:"):
                for i in range(len(clist)):
                    ca = clist[i]
                    for j in range(i + 1, len(clist)):
                        cb = clist[j]
                        if ca.source_id == cb.source_id and ca.modality == cb.modality:
                            continue
                        sa = (ca.state_token or "").lower()
                        sb = (cb.state_token or "").lower()
                        if sa and sb and sb in _OPPOSITE_MAP.get(sa, set()):
                            if self._settings.conflict_detection_enabled:
                                pair_sig = tuple(sorted([ca.evidence_id, cb.evidence_id]))
                                full_sig = (ckey, pair_sig[0], pair_sig[1])
                                if full_sig not in seen_conflict_sigs:
                                    seen_conflict_sigs.add(full_sig)
                                    conflicts.append(
                                        CrossModalConflict(
                                            conflict_id=f"CF{len(conflicts) + 1}",
                                            claim_key=ckey,
                                            conflict_type=ConflictType.FACTUAL_CONFLICT,
                                            severity="HIGH",
                                            side_a_modality=ca.modality,
                                            side_a_source_id=ca.source_id,
                                            side_a_evidence_id=ca.evidence_id,
                                            side_a_value=sa,
                                            side_a_citation=f"[{ca.evidence_id}]",
                                            side_b_modality=cb.modality,
                                            side_b_source_id=cb.source_id,
                                            side_b_evidence_id=cb.evidence_id,
                                            side_b_value=sb,
                                            side_b_citation=f"[{cb.evidence_id}]",
                                            explanation=(
                                                f"Factual conflict on '{ca.metric_label}': "
                                                f"[{ca.evidence_id}] states '{sa}' while "
                                                f"[{cb.evidence_id}] states '{sb}'."
                                            ),
                                        )
                                    )
                        elif sa and sa == sb:
                            mods = list(dict.fromkeys([ca.modality, cb.modality]))
                            srcs = list(dict.fromkeys([ca.source_id, cb.source_id]))
                            evs = list(dict.fromkeys([ca.evidence_id, cb.evidence_id]))
                            corroborated.append(
                                CorroboratedClaim(
                                    claim_key=ckey,
                                    statement=f"'{ca.metric_label}' state '{sa}' corroborated.",
                                    modalities=mods,
                                    source_ids=srcs,
                                    evidence_ids=evs,
                                    agreed_value=sa,
                                    confidence=0.90,
                                )
                            )

            elif ckey.startswith("date:"):
                for i in range(len(clist)):
                    ca = clist[i]
                    for j in range(i + 1, len(clist)):
                        cb = clist[j]
                        if ca.source_id == cb.source_id and ca.modality == cb.modality:
                            continue
                        if (
                            ca.raw_value != cb.raw_value
                            and self._settings.conflict_detection_enabled
                        ):
                            pair_sig = tuple(sorted([ca.evidence_id, cb.evidence_id]))
                            full_sig = (ckey, pair_sig[0], pair_sig[1])
                            if full_sig not in seen_conflict_sigs:
                                seen_conflict_sigs.add(full_sig)
                                conflicts.append(
                                    CrossModalConflict(
                                        conflict_id=f"CF{len(conflicts) + 1}",
                                        claim_key=ckey,
                                        conflict_type=ConflictType.TEMPORAL_MISMATCH,
                                        severity="MEDIUM",
                                        side_a_modality=ca.modality,
                                        side_a_source_id=ca.source_id,
                                        side_a_evidence_id=ca.evidence_id,
                                        side_a_value=ca.raw_value,
                                        side_a_citation=f"[{ca.evidence_id}]",
                                        side_b_modality=cb.modality,
                                        side_b_source_id=cb.source_id,
                                        side_b_evidence_id=cb.evidence_id,
                                        side_b_value=cb.raw_value,
                                        side_b_citation=f"[{cb.evidence_id}]",
                                        explanation=(
                                            f"Date mismatch for '{ca.metric_label}': "
                                            f"[{ca.evidence_id}] gives {ca.raw_value} vs "
                                            f"[{cb.evidence_id}] gives {cb.raw_value}."
                                        ),
                                    )
                                )

        # Entity/metric cross-modal links with zero conflicts count toward corroboration
        if not conflicts and links:
            corrob_keys = {c.claim_key for c in corroborated}
            for lnk in links[:12]:
                k = f"{lnk.link_type}:{lnk.shared_key}"
                if k in corrob_keys:
                    continue
                corrob_keys.add(k)
                corroborated.append(
                    CorroboratedClaim(
                        claim_key=k,
                        statement=(
                            f"Shared {lnk.link_type} '{lnk.shared_key}' aligned across "
                            f"{lnk.side_a_modality} and {lnk.side_b_modality}."
                        ),
                        modalities=list(dict.fromkeys([lnk.side_a_modality, lnk.side_b_modality])),
                        source_ids=list(
                            dict.fromkeys([lnk.side_a_source_id, lnk.side_b_source_id])
                        ),
                        evidence_ids=list(
                            dict.fromkeys([lnk.side_a_evidence_id, lnk.side_b_evidence_id])
                        ),
                        agreed_value=lnk.shared_key,
                        confidence=lnk.score,
                    )
                )

        # Determine final VerificationStatus cleanly
        abstention_reason: str | None = None
        if not items:
            status = VerificationStatus.INSUFFICIENT
            confidence = 0.0
            abstention_reason = "NO_ELIGIBLE_CROSS_MODAL_EVIDENCE"
        elif conflicts:
            status = VerificationStatus.CONFLICTING
            confidence = 0.92
        elif plan.missing_modalities and not corroborated:
            status = VerificationStatus.INSUFFICIENT
            confidence = 0.25
            abstention_reason = "MISSING_CORROBORATING_MODALITIES:" + ",".join(
                plan.missing_modalities
            )
        elif corroborated and not plan.missing_modalities:
            status = VerificationStatus.CORROBORATED
            confidence = round(
                min(0.99, sum(c.confidence for c in corroborated) / len(corroborated)), 4
            )
        elif corroborated and plan.missing_modalities:
            status = VerificationStatus.PARTIALLY_SUPPORTED
            confidence = 0.65
        elif (
            plan.requires_verification
            and len({it.source_id for it in items}) < 2
            and len(modalities_covered) < 2
        ):
            status = VerificationStatus.INSUFFICIENT
            confidence = 0.30
            abstention_reason = "INSUFFICIENT_INDEPENDENT_SOURCES_FOR_VERIFICATION"
        else:
            status = VerificationStatus.PARTIALLY_SUPPORTED
            confidence = 0.60

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return CrossModalVerificationReport(
            status=status,
            confidence=confidence,
            sub_queries=list(plan.sub_queries),
            corroborated_claims=corroborated[:20],
            conflicts=conflicts[:20],
            cross_modal_links=links[:30],
            modalities_covered=modalities_covered,
            missing_requested_modalities=list(plan.missing_modalities),
            abstention_reason=abstention_reason,
            verification_ms=elapsed_ms,
            loaded_neural_models=0,
        )
