"""Hardware and environment inspection utility for NEXUS (Phase 0)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover - fallback when run outside venv
    psutil = None  # type: ignore[assignment]

try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover
    dotenv_values = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BYTES_PER_GB = 1024**3
BYTES_PER_MB = 1024**2

TRACKED_ENV_VARS = (
    "NEXUS_ENV",
    "NEXUS_HOST",
    "NEXUS_PORT",
    "NEXUS_STORAGE_DIR",
    "NEXUS_DATABASE_PATH",
    "NEXUS_MODEL_CACHE_DIR",
    "NEXUS_TMP_DIR",
    "NEXUS_LOG_DIR",
    "HF_HOME",
    "TORCH_HOME",
    "NEXUS_ALLOW_MODEL_DOWNLOADS",
)


def _bytes_to_gb(num_bytes: int) -> float:
    return round(num_bytes / BYTES_PER_GB, 3)


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / BYTES_PER_MB, 3)


def get_directory_size(root: Path) -> dict[str, Any]:
    """Compute directory size safely without following symlinks/reparse points."""
    total_bytes = 0
    file_count = 0
    errors = 0

    if not root.exists():
        return {"exists": False, "size_bytes": 0, "size_mb": 0.0, "size_gb": 0.0, "file_count": 0}

    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                    except OSError:
                        errors += 1
        except OSError:
            errors += 1

    return {
        "exists": True,
        "size_bytes": total_bytes,
        "size_mb": _bytes_to_mb(total_bytes),
        "size_gb": _bytes_to_gb(total_bytes),
        "file_count": file_count,
        "scan_errors": errors,
    }


def get_disk_report(target_path: Path) -> dict[str, Any]:
    """Report disk usage for a path using shutil.disk_usage."""
    try:
        usage = shutil.disk_usage(target_path)
        return {
            "available": True,
            "path": str(target_path),
            "total_bytes": usage.total,
            "total_gb": _bytes_to_gb(usage.total),
            "used_bytes": usage.used,
            "used_gb": _bytes_to_gb(usage.used),
            "free_bytes": usage.free,
            "free_gb": _bytes_to_gb(usage.free),
            "used_percent": round((usage.used / usage.total) * 100.0, 2) if usage.total else 0.0,
        }
    except OSError as exc:
        return {
            "available": False,
            "path": str(target_path),
            "error": str(exc),
        }


def get_ram_report() -> dict[str, Any]:
    """Report physical RAM capacity and utilization via psutil when available."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        return {
            "provider": "psutil",
            "total_bytes": vm.total,
            "total_gb": _bytes_to_gb(vm.total),
            "available_bytes": vm.available,
            "available_gb": _bytes_to_gb(vm.available),
            "used_bytes": vm.used,
            "used_gb": _bytes_to_gb(vm.used),
            "percent_used": round(float(vm.percent), 2),
        }
    return {
        "provider": "unavailable",
        "error": "psutil not installed in current Python interpreter",
    }


def get_cpu_report() -> dict[str, Any]:
    """Report physical and logical CPU core counts."""
    logical = os.cpu_count()
    physical = psutil.cpu_count(logical=False) if psutil is not None else None
    return {
        "architecture": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cores": logical,
        "physical_cores": physical,
    }


def get_gpu_report(timeout_seconds: float = 5.0) -> dict[str, Any]:
    """Inspect GPU availability using nvidia-smi with a bounded timeout."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {
            "available": False,
            "detection_method": "nvidia-smi",
            "reason": "nvidia-smi executable not found",
            "devices": [],
        }

    cmd = [
        nvidia_smi,
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "available": False,
            "detection_method": "nvidia-smi",
            "reason": f"nvidia-smi execution failed: {exc.__class__.__name__}",
            "devices": [],
        }

    if proc.returncode != 0:
        return {
            "available": False,
            "detection_method": "nvidia-smi",
            "reason": f"nvidia-smi exited with code {proc.returncode}",
            "devices": [],
        }

    devices: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            total_mib = _safe_float(parts[1])
            free_mib = _safe_float(parts[2])
            devices.append(
                {
                    "name": parts[0],
                    "vram_total_mib": total_mib,
                    "vram_free_mib": free_mib,
                    "vram_total_gb": (
                        round(total_mib / 1024.0, 3) if total_mib is not None else None
                    ),
                    "driver_version": parts[3] if len(parts) > 3 else None,
                }
            )

    return {
        "available": len(devices) > 0,
        "detection_method": "nvidia-smi",
        "devices": devices,
    }


def _safe_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def get_git_report(project_root: Path, timeout_seconds: float = 5.0) -> dict[str, Any]:
    """Check Git installation and repository status."""
    git_exe = shutil.which("git")
    if not git_exe:
        return {
            "installed": False,
            "version": None,
            "is_repository": (project_root / ".git").exists(),
        }

    version_str: str | None = None
    try:
        proc = subprocess.run(
            [git_exe, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode == 0:
            version_str = proc.stdout.strip()
    except (subprocess.TimeoutExpired, OSError):
        version_str = None

    return {
        "installed": True,
        "version": version_str,
        "is_repository": (project_root / ".git").exists(),
    }


def get_virtualenv_report(project_root: Path) -> dict[str, Any]:
    """Check active virtual environment and project .venv status."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    venv_dir = project_root / ".venv"
    venv_python_win = venv_dir / "Scripts" / "python.exe"
    venv_python_posix = venv_dir / "bin" / "python"
    venv_python = (
        venv_python_win
        if venv_python_win.exists()
        else (venv_python_posix if venv_python_posix.exists() else None)
    )
    return {
        "active": in_venv,
        "sys_prefix": sys.prefix,
        "base_prefix": getattr(sys, "base_prefix", sys.prefix),
        "project_venv_exists": venv_dir.exists(),
        "project_venv_python_exists": venv_python is not None,
    }


def get_env_var_status(project_root: Path) -> dict[str, Any]:
    """Report presence of required/expected environment variables without leaking secrets."""
    env_file = project_root / ".env"
    dotenv_map: dict[str, str | None] = {}
    if env_file.exists() and dotenv_values is not None:
        dotenv_map = dotenv_values(env_file)

    variables: dict[str, dict[str, Any]] = {}
    for var in TRACKED_ENV_VARS:
        in_process = var in os.environ and os.environ[var] != ""
        in_dotenv = var in dotenv_map and bool(dotenv_map[var])
        variables[var] = {
            "configured": in_process or in_dotenv,
            "source": "process" if in_process else ("dotenv" if in_dotenv else "default"),
        }

    return {
        "env_file_exists": env_file.exists(),
        "env_example_exists": (project_root / ".env.example").exists(),
        "variables": variables,
    }


def collect_environment_report(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Collect the complete sanitized environment and hardware baseline report."""
    project_root = project_root.resolve()
    project_drive_root = Path(project_root.anchor) if project_root.anchor else project_root
    c_drive_path = Path("C:\\") if os.name == "nt" else Path("/")

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "architecture": platform.architecture()[0],
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "cpu": get_cpu_report(),
        "ram": get_ram_report(),
        "storage": {
            "project_drive": get_disk_report(project_drive_root),
            "c_drive": get_disk_report(c_drive_path),
            "project_directory": {
                "name": project_root.name,
                **get_directory_size(project_root),
            },
        },
        "gpu": get_gpu_report(),
        "git": get_git_report(project_root),
        "virtualenv": get_virtualenv_report(project_root),
        "environment_variables": get_env_var_status(project_root),
    }


def write_environment_report(
    output_path: Path, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Generate and persist the environment baseline JSON report."""
    report = collect_environment_report(project_root=project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect hardware and environment for NEXUS.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "environment_baseline.json",
        help="Path to write the JSON baseline report.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print report to stdout without writing a file.",
    )
    args = parser.parse_args(argv)

    if args.no_write:
        report = collect_environment_report(PROJECT_ROOT)
    else:
        report = write_environment_report(args.output, PROJECT_ROOT)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
