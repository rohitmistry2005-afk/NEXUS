"""Inspect NEXUS project storage, quotas, phase budget, and stale cache candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402


def main() -> int:
    settings = get_settings()
    storage = StorageManager(settings)
    guard = ResourceGuard(settings, storage)

    snapshot = storage.get_snapshot(force_refresh=True).to_dict()
    evaluation = guard.get_resource_report(force_refresh=False)
    stale = storage.detect_stale_files()

    output = {
        "storage": snapshot,
        "resource_state": evaluation["state"],
        "phase_budget_exceeded": evaluation["phase_budget_exceeded"],
        "thresholds": evaluation["thresholds"],
        "stale_candidates_count": len(stale),
        "stale_candidates": stale,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
