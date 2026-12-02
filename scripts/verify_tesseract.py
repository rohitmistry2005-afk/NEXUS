"""Verify Tesseract OCR executable, language data, pytesseract, and synthetic OCR execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytesseract
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    exe = settings.resolved_tesseract_executable
    if not exe.is_file():
        print(
            json.dumps(
                {
                    "verified": False,
                    "status": "NOT_FOUND",
                    "executable_path": str(exe),
                },
                indent=2,
            )
        )
        return 1

    tessdata_dir = exe.parent / "tessdata"
    env = dict(os.environ)
    if tessdata_dir.is_dir():
        env["TESSDATA_PREFIX"] = str(tessdata_dir)

    ver_proc = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    langs_proc = subprocess.run(
        [str(exe), "--list-langs"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    langs = [
        line.strip()
        for line in langs_proc.stdout.splitlines()
        if line.strip() and not line.lower().startswith("list of")
    ]

    # Run real pytesseract OCR against an in-memory synthetic high-contrast image
    pytesseract.pytesseract.tesseract_cmd = str(exe)
    img = Image.new("RGB", (760, 180), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    draw.text((28, 64), "NEXUS OCR VERIFY 2026", fill=(0, 0, 0), font=font)
    extracted = pytesseract.image_to_string(
        img,
        lang=settings.ocr_language,
        timeout=settings.ocr_page_timeout_seconds,
    ).strip()

    install_bytes = sum(
        f.stat().st_size for f in exe.parent.rglob("*") if f.is_file()
    )
    version_line = (
        ver_proc.stdout.splitlines()[0].strip() if ver_proc.stdout.splitlines() else ""
    )

    ok = (
        ver_proc.returncode == 0
        and settings.ocr_language in langs
        and "NEXUS" in extracted.upper()
    )
    print(
        json.dumps(
            {
                "verified": ok,
                "status": "VERIFIED" if ok else "FAILED",
                "executable_path": str(exe),
                "tessdata_dir": str(tessdata_dir),
                "version": version_line,
                "languages": langs,
                "english_installed": settings.ocr_language in langs,
                "install_size_bytes": install_bytes,
                "synthetic_ocr_expected": "NEXUS OCR VERIFY 2026",
                "synthetic_ocr_extracted": extracted,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
