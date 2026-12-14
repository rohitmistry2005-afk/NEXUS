"""Deterministic sanitized JSON and Markdown report generator for Phase 14 runs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from backend.app.evaluation.experiment_contracts import ExperimentReport

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'`<>]+")
_ABS_POSIX_PATH_RE = re.compile(r"(?:/Users/|/home/)[^\s\"'`<>]+")
_SECRET_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{16,}|sk-[0-9A-Za-z]{16,}|Bearer\s+[0-9A-Za-z._-]{12,})"
)


def sanitize_report_text(text: str) -> str:
    """Strip local filesystem roots and secret-like tokens before persistence/export."""
    cleaned = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    cleaned = _ABS_WIN_PATH_RE.sub("<LOCAL_PATH>", cleaned)
    cleaned = _ABS_POSIX_PATH_RE.sub("<LOCAL_PATH>", cleaned)
    return cleaned


class ExperimentReportGenerator:
    """Emits reproducible JSON and Markdown artifacts for ExperimentReport instances."""

    def render_json(self, report: ExperimentReport) -> str:
        raw = json.dumps(report.to_dict(), indent=2, sort_keys=True)
        return sanitize_report_text(raw)

    def render_markdown(self, report: ExperimentReport) -> str:
        lines: list[str] = [
            f"# NEXUS Experiment Report — `{report.config.run_name}`",
            "",
            f"- **Run ID:** `{report.run_id}`",
            f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
            f"- **Mode / Seed:** `{report.config.mode}` / `{report.config.seed}`",
            f"- **Config Hash:** `{report.config.config_hash}`",
            f"- **Git Commit:** `{report.config.git_commit_sha or 'unknown'}`",
            f"- **Overall Status:** `{report.status}` (`overall_passed={report.overall_passed}`)",
            "",
            "## Resource Profile",
            "",
            f"- **Start / Peak / End RSS:** {report.resource_profile.start_rss_mb:.2f} / "
            f"{report.resource_profile.peak_rss_mb:.2f} / "
            f"{report.resource_profile.end_rss_mb:.2f} MB",
            f"- **Total Duration:** {report.resource_profile.cpu_duration_ms:.2f} ms",
            f"- **Loaded Neural Models:** {report.resource_profile.loaded_neural_models_count}",
            "",
            "## Consolidated Suite Metrics",
            "",
            "| Suite | Metric | Value | Unit | Threshold | Passed | Duration (ms) |",
            "|---|---|---:|---|---:|---:|---:|",
        ]
        for sr in report.suite_results:
            for idx, m in enumerate(sr.metrics):
                thresh = f"{m.threshold}" if m.threshold is not None else "-"
                dur = f"{sr.duration_ms:.2f}" if idx == 0 else "-"
                lines.append(
                    f"| `{sr.suite_name.value}` | `{m.metric_name}` | `{m.value}` | "
                    f"`{m.unit}` | `{thresh}` | `{m.passed}` | `{dur}` |"
                )

        if report.regression_comparison is not None:
            rc = report.regression_comparison
            lines.extend(
                [
                    "",
                    "## Baseline Regression Comparison",
                    "",
                    f"- **Baseline Run:** `{rc.baseline_run_id}`",
                    f"- **Candidate Run:** `{rc.candidate_run_id}`",
                    f"- **Overall Passed:** `{rc.overall_passed}`",
                    f"- **Regressed:** {len(rc.regressed_metrics)} | "
                    f"**Improved:** {len(rc.improved_metrics)} | "
                    f"**Unchanged:** {rc.unchanged_count}",
                ]
            )
            if rc.regressed_metrics:
                lines.append("")
                for reg in rc.regressed_metrics:
                    lines.append(
                        f"- REGRESSED `{reg.suite}.{reg.metric_name}`: "
                        f"{reg.baseline_value} -> {reg.candidate_value} ({reg.reason})"
                    )
        return sanitize_report_text("\n".join(lines) + "\n")

    def write_artifacts(self, report: ExperimentReport, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", report.config.run_name)
        json_path = output_dir / f"{safe_name}_{report.run_id[:8]}.json"
        md_path = output_dir / f"{safe_name}_{report.run_id[:8]}.md"
        json_path.write_text(self.render_json(report), encoding="utf-8")
        md_path.write_text(self.render_markdown(report), encoding="utf-8")
        return json_path, md_path
