"""Deterministic baseline regression comparator for NEXUS Phase 14 benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from backend.app.evaluation.experiment_contracts import (
    MetricRecord,
    RegressionComparison,
    RegressionDelta,
)

# Minimum absolute latency change (ms) required before percentage regression flags noisy fast ops.
_MIN_LATENCY_REGRESSION_DELTA_MS = 5.0


def _to_metric_map(
    metrics: Sequence[MetricRecord | dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    mapped: dict[tuple[str, str], dict[str, Any]] = {}
    for item in metrics:
        if isinstance(item, MetricRecord):
            key = (item.suite.value, item.metric_name)
            mapped[key] = {
                "suite": item.suite.value,
                "metric_name": item.metric_name,
                "value": float(item.value),
                "unit": item.unit,
                "higher_is_better": bool(item.higher_is_better),
            }
        else:
            suite_val = str(item.get("suite") or item.get("suite_name") or "")
            name_val = str(item.get("metric_name") or "")
            val = float(item.get("value") if "value" in item else item.get("metric_value", 0.0))
            mapped[(suite_val, name_val)] = {
                "suite": suite_val,
                "metric_name": name_val,
                "value": val,
                "unit": str(item.get("unit") or "score"),
                "higher_is_better": bool(item.get("higher_is_better", True)),
            }
    return mapped


class BaselineComparator:
    """Compares candidate experiment metrics against a persisted baseline run."""

    def __init__(
        self,
        *,
        quality_tolerance: float = 0.02,
        latency_regression_pct: float = 25.0,
    ) -> None:
        self._quality_tol = max(0.0, float(quality_tolerance))
        self._latency_pct = max(0.0, float(latency_regression_pct))

    def compare(
        self,
        *,
        baseline_run_id: str,
        baseline_metrics: Sequence[MetricRecord | dict[str, Any]],
        candidate_run_id: str,
        candidate_metrics: Sequence[MetricRecord | dict[str, Any]],
    ) -> RegressionComparison:
        base_map = _to_metric_map(baseline_metrics)
        cand_map = _to_metric_map(candidate_metrics)

        regressed: list[RegressionDelta] = []
        improved: list[RegressionDelta] = []
        unchanged = 0

        for key in sorted(base_map.keys()):
            if key not in cand_map:
                continue
            b = base_map[key]
            c = cand_map[key]
            b_val = float(b["value"])
            c_val = float(c["value"])
            delta = c_val - b_val
            unit = str(c["unit"])
            higher_is_better = bool(b["higher_is_better"])
            pct = ((delta / b_val) * 100.0) if abs(b_val) > 1e-12 else None

            if higher_is_better:
                if delta < -self._quality_tol:
                    regressed.append(
                        RegressionDelta(
                            suite=b["suite"],
                            metric_name=b["metric_name"],
                            baseline_value=b_val,
                            candidate_value=c_val,
                            delta=delta,
                            pct_change=pct,
                            unit=unit,
                            higher_is_better=True,
                            status="REGRESSED",
                            reason=(
                                f"Dropped by {abs(delta):.4f} (exceeds tolerance "
                                f"{self._quality_tol:.4f})."
                            ),
                        )
                    )
                elif delta > 0.001:
                    improved.append(
                        RegressionDelta(
                            suite=b["suite"],
                            metric_name=b["metric_name"],
                            baseline_value=b_val,
                            candidate_value=c_val,
                            delta=delta,
                            pct_change=pct,
                            unit=unit,
                            higher_is_better=True,
                            status="IMPROVED",
                            reason=f"Improved by +{delta:.4f}.",
                        )
                    )
                else:
                    unchanged += 1
            else:
                # Lower is better (latency ms, error rate, leakage, etc.)
                if unit == "ms":
                    pct_inc = ((delta / max(b_val, 0.1)) * 100.0) if delta > 0 else 0.0
                    if delta > _MIN_LATENCY_REGRESSION_DELTA_MS and pct_inc > self._latency_pct:
                        regressed.append(
                            RegressionDelta(
                                suite=b["suite"],
                                metric_name=b["metric_name"],
                                baseline_value=b_val,
                                candidate_value=c_val,
                                delta=delta,
                                pct_change=pct_inc,
                                unit=unit,
                                higher_is_better=False,
                                status="REGRESSED",
                                reason=(
                                    f"Latency increased by +{pct_inc:.1f}% "
                                    f"(+{delta:.2f} ms > {self._latency_pct:.1f}% limit)."
                                ),
                            )
                        )
                    elif (
                        delta <= -_MIN_LATENCY_REGRESSION_DELTA_MS
                        and (abs(delta) / max(b_val, 0.1) * 100.0) > 10.0
                    ):
                        improved.append(
                            RegressionDelta(
                                suite=b["suite"],
                                metric_name=b["metric_name"],
                                baseline_value=b_val,
                                candidate_value=c_val,
                                delta=delta,
                                pct_change=pct,
                                unit=unit,
                                higher_is_better=False,
                                status="IMPROVED",
                                reason=f"Latency decreased by {delta:.2f} ms.",
                            )
                        )
                    else:
                        unchanged += 1
                else:
                    # Error rate / count / leakage (exact tolerance or zero-tolerance for count)
                    tol = 0.0 if unit in {"count", "models"} else self._quality_tol
                    if delta > tol:
                        regressed.append(
                            RegressionDelta(
                                suite=b["suite"],
                                metric_name=b["metric_name"],
                                baseline_value=b_val,
                                candidate_value=c_val,
                                delta=delta,
                                pct_change=pct,
                                unit=unit,
                                higher_is_better=False,
                                status="REGRESSED",
                                reason=f"Error/count metric increased by +{delta:.4f}.",
                            )
                        )
                    elif delta < -0.001:
                        improved.append(
                            RegressionDelta(
                                suite=b["suite"],
                                metric_name=b["metric_name"],
                                baseline_value=b_val,
                                candidate_value=c_val,
                                delta=delta,
                                pct_change=pct,
                                unit=unit,
                                higher_is_better=False,
                                status="IMPROVED",
                                reason=f"Error/count metric improved by {delta:.4f}.",
                            )
                        )
                    else:
                        unchanged += 1

        return RegressionComparison(
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            regressed_metrics=regressed,
            improved_metrics=improved,
            unchanged_count=unchanged,
            overall_passed=len(regressed) == 0,
        )
