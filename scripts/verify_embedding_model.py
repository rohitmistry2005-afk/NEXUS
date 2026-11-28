"""Verify integrity and offline availability of the local Phase 4 embedding model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.ml.model_download import verify_local_embedding_model  # noqa: E402


def main() -> int:
    settings = get_settings()
    result = verify_local_embedding_model(settings)
    print(
        json.dumps(
            {
                "verified": result.verified,
                "status": result.status,
                "model_dir": str(result.model_dir),
                "manifest_path": str(result.manifest_path),
                "file_count": result.file_count,
                "total_size_bytes": result.total_size_bytes,
                "model_weights_sha256": result.model_weights_sha256,
                "tokenizer_sha256": result.tokenizer_sha256,
                "reason": result.reason,
            },
            indent=2,
        )
    )
    return 0 if result.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
