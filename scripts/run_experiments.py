"""Unified reproducible CLI runner for NEXUS Phase 14 Experiments & Benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.database.session import DatabaseManager  # noqa: E402
from backend.app.evaluation.experiment_contracts import ExperimentSuiteName  # noqa: E402
from backend.app.services.evaluation_service import EvaluationService  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run seed-locked NEXUS experiments and persist results."
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "full"),
        default="fast",
        help="Execution mode ('fast' uses 0 heavy neural model loads).",
    )
    parser.add_argument(
        "--suites",
        nargs="*",
        default=None,
        help="Optional subset of ExperimentSuiteName values.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--run-name",
        type=str,
        default="nexus-phase14-suite",
        help="Human-readable experiment run name.",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Mark this run as the active SQLite baseline.",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Compare metrics against the existing baseline run.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="storage/experiments",
        help="Git-ignored directory where JSON and Markdown reports are written.",
    )
    args = parser.parse_args(argv)

    selected_suites = [ExperimentSuiteName(s.upper()) for s in args.suites] if args.suites else None
    settings = Settings().model_copy(
        update={
            "allow_external_generation": False,
            "allow_external_visual_generation": False,
            "allow_external_structured_generation": False,
            "allow_external_audio_transcript_generation": False,
            "allow_external_video_generation": False,
        }
    )
    settings.ensure_storage_directories()
    db = DatabaseManager(settings)
    svc = EvaluationService(settings=settings, db=db, project_root=PROJECT_ROOT)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    report = svc.execute_and_persist(
        run_name=args.run_name,
        mode=args.mode,
        seed=args.seed,
        suites=selected_suites,
        save_baseline=bool(args.save_baseline),
        compare_baseline=bool(args.compare_baseline),
        output_dir=out_dir,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
