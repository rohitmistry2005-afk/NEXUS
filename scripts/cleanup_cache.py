"""Controlled NEXUS temporary and stale cache cleanup script (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely clean expired NEXUS temporary/cache files (dry-run by default)."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete expired temporary/cache files. Without this flag, runs in dry-run.",
    )
    parser.add_argument(
        "--ttl-hours",
        type=int,
        default=None,
        help="Override temporary file expiration age in hours.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    storage = StorageManager(settings)
    report = storage.cleanup_expired(dry_run=not args.execute, tmp_ttl_hours=args.ttl_hours)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
