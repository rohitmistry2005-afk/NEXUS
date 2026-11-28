"""Security helpers: path traversal prevention, reparse-point checks, and sanitization."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

from backend.app.core.exceptions import UnsafeStoragePathError

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def is_symlink_or_reparse_point(path: Path) -> bool:
    """Return True if path is a symlink, Windows junction, or reparse point."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True

    if stat.S_ISLNK(st.st_mode):
        return True

    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(file_attrs & reparse_flag)


def validate_no_reparse_ancestors(base_dir: Path, target_path: Path) -> None:
    """Verify no directory component from base_dir down to target_path is a link/junction."""
    resolved_base = base_dir.resolve()
    if is_symlink_or_reparse_point(base_dir):
        raise UnsafeStoragePathError(
            "Base storage directory cannot be a symbolic link or reparse point."
        )

    rel = target_path.relative_to(resolved_base)
    current = resolved_base
    for part in rel.parts:
        current = current / part
        if current.exists() and is_symlink_or_reparse_point(current):
            raise UnsafeStoragePathError(
                "Target path traverses a symbolic link or reparse point.",
                details={"component": part},
            )


def resolve_safe_path(base_dir: Path, candidate: str | Path) -> Path:
    """Resolve a relative candidate path strictly inside base_dir.

    Rejects:
    - Empty paths, null bytes, UNC paths, drive-qualified or absolute paths.
    - Path traversal (`..`) escaping base_dir.
    - Existing symlinks, Windows junctions, or reparse points along the path.
    """
    raw = str(candidate)
    if not raw or not raw.strip():
        raise UnsafeStoragePathError("Path cannot be empty.")
    if "\x00" in raw:
        raise UnsafeStoragePathError("Path contains null bytes.")

    normalized_raw = raw.replace("\\", "/")
    if (
        normalized_raw.startswith("/")
        or normalized_raw.startswith("//")
        or _WINDOWS_DRIVE_RE.match(normalized_raw)
    ):
        raise UnsafeStoragePathError("Absolute or drive-qualified paths are not allowed.")

    candidate_path = Path(normalized_raw)
    if candidate_path.is_absolute() or ".." in candidate_path.parts:
        raise UnsafeStoragePathError("Path traversal or absolute path is not allowed.")

    base_resolved = base_dir.resolve()
    if is_symlink_or_reparse_point(base_dir):
        raise UnsafeStoragePathError(
            "Base directory cannot be a symbolic link or reparse point."
        )

    # Walk each segment before full resolution to detect intermediate links
    current = base_resolved
    for part in candidate_path.parts:
        if part in ("", "."):
            continue
        current = current / part
        if os.path.lexists(current) and is_symlink_or_reparse_point(current):
            raise UnsafeStoragePathError(
                "Path cannot traverse symbolic links, junctions, or reparse points.",
                details={"component": part},
            )

    resolved_target = current.resolve()
    if not resolved_target.is_relative_to(base_resolved):
        raise UnsafeStoragePathError("Resolved path escapes base directory.")

    return resolved_target


def sanitize_filename(filename: str, max_length: int = 128) -> str:
    """Sanitize a caller-supplied filename for safe metadata or relative naming."""
    leaf = Path(filename.replace("\\", "/")).name.strip()
    cleaned = _FILENAME_SAFE_RE.sub("_", leaf).strip("._")
    if not cleaned:
        cleaned = "file"
    return cleaned[:max_length]
