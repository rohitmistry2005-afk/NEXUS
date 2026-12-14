"""Security helpers: path traversal prevention, reparse-point checks, and sanitization."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

from backend.app.core.exceptions import UnsafeStoragePathError

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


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


def _validate_path_segment(segment: str) -> None:
    if any(ord(ch) < 32 for ch in segment):
        raise UnsafeStoragePathError("Path contains control characters.")
    if ":" in segment:
        raise UnsafeStoragePathError(
            "Colons and Windows alternate data stream syntax are not allowed."
        )
    if segment != "." and (segment.endswith(" ") or segment.endswith(".")):
        raise UnsafeStoragePathError("Path segment cannot end with trailing spaces or dots.")
    stem = segment.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise UnsafeStoragePathError(
            "Reserved Windows device names are not allowed in paths.",
            details={"component": segment},
        )


def resolve_safe_path(base_dir: Path, candidate: str | Path) -> Path:
    """Resolve a relative candidate path strictly inside base_dir.

    Rejects:
    - Empty paths, control chars, null bytes, UNC paths, drive-qualified or absolute paths.
    - Windows alternate data streams (`:`) and reserved device names (`CON`, `NUL`, etc.).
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
        or ":" in normalized_raw
    ):
        raise UnsafeStoragePathError(
            "Absolute paths, drive prefixes, and alternate data streams are not allowed."
        )

    candidate_path = Path(normalized_raw)
    if candidate_path.is_absolute() or ".." in candidate_path.parts:
        raise UnsafeStoragePathError("Path traversal or absolute path is not allowed.")

    base_resolved = base_dir.resolve()
    if is_symlink_or_reparse_point(base_dir):
        raise UnsafeStoragePathError("Base directory cannot be a symbolic link or reparse point.")

    # Walk each segment before full resolution to validate names and detect intermediate links
    current = base_resolved
    for part in candidate_path.parts:
        if part in ("", "."):
            continue
        _validate_path_segment(part)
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
    cleaned = _FILENAME_SAFE_RE.sub("_", leaf).strip("._ ")
    if not cleaned:
        cleaned = "file"
    stem = cleaned.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        cleaned = f"file_{cleaned}"
    return cleaned[:max_length]


def validate_upload_filename_safety(filename: str) -> str:
    """Strictly reject path traversal, UNC/drive paths, null bytes, or control chars in uploads."""
    if not filename or not filename.strip():
        raise UnsafeStoragePathError("Uploaded filename cannot be empty.")
    if "\x00" in filename or any(ord(ch) < 32 for ch in filename):
        raise UnsafeStoragePathError("Uploaded filename contains invalid control or null bytes.")
    normalized = filename.replace("\\", "/")
    if (
        "/" in normalized
        or ".." in normalized
        or ":" in normalized
        or _WINDOWS_DRIVE_RE.match(normalized)
    ):
        raise UnsafeStoragePathError(
            "Uploaded filename must not contain path separators, traversal, or drive prefixes."
        )
    leaf = normalized.strip()
    if leaf.endswith(".") or leaf.endswith(" "):
        raise UnsafeStoragePathError("Uploaded filename cannot end with trailing dots or spaces.")
    stem = leaf.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise UnsafeStoragePathError(
            "Reserved Windows device names are not allowed as uploaded filenames.",
            details={"filename": leaf[:64]},
        )
    return sanitize_filename(leaf)
