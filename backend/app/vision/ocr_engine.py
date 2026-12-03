"""Tesseract OCR execution engine with reading order, coordinate mapping, and safety guards."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Any

import pytesseract
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    GenerationCancelledError,
    OcrProcessingError,
    OcrUnavailableError,
)
from backend.app.vision.contracts import CoordinateSpace, OcrOutput
from backend.app.vision.ocr_preprocessor import OcrPreprocessor


class TesseractOcrEngine:
    """Executes NEXUS-owned pytesseract OCR calls against configured Tesseract binary."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._preprocessor = OcrPreprocessor()
        self._lock = threading.Lock()

    def get_availability(self) -> dict[str, Any]:
        from backend.app.core.security import is_symlink_or_reparse_point

        exe = self._settings.resolved_tesseract_executable
        if not self._settings.ocr_enabled:
            return {
                "available": False,
                "status": "DISABLED",
                "engine": self._settings.ocr_engine,
                "executable_path": str(exe),
                "reason": "OCR disabled via NEXUS_OCR_ENABLED=false.",
            }
        if is_symlink_or_reparse_point(exe):
            return {
                "available": False,
                "status": "UNSAFE_EXECUTABLE",
                "engine": self._settings.ocr_engine,
                "executable_path": str(exe),
                "reason": "Configured Tesseract executable is an unsafe symlink/reparse point.",
            }
        if not exe.is_file():
            return {
                "available": False,
                "status": "MISSING_EXECUTABLE",
                "engine": self._settings.ocr_engine,
                "executable_path": str(exe),
                "reason": f"Tesseract executable not found at '{exe}'.",
            }
        tessdata = exe.parent / "tessdata"
        env = dict(os.environ)
        if tessdata.is_dir():
            env["TESSDATA_PREFIX"] = str(tessdata)
        try:
            ver = subprocess.run(
                [str(exe), "--version"],
                capture_output=True,
                text=True,
                env=env,
                timeout=10,
            )
            langs_p = subprocess.run(
                [str(exe), "--list-langs"],
                capture_output=True,
                text=True,
                env=env,
                timeout=10,
            )
            version_line = (
                ver.stdout.splitlines()[0].strip() if ver.stdout.splitlines() else "unknown"
            )
            langs = [
                ln.strip()
                for ln in langs_p.stdout.splitlines()
                if ln.strip() and not ln.lower().startswith("list of")
            ]
            lang_ok = self._settings.ocr_language in langs
            return {
                "available": bool(ver.returncode == 0 and lang_ok),
                "status": "AVAILABLE" if (ver.returncode == 0 and lang_ok) else "UNCONFIGURED",
                "engine": "tesseract",
                "version": version_line,
                "executable_path": str(exe),
                "tessdata_dir": str(tessdata),
                "configured_language": self._settings.ocr_language,
                "languages": langs,
                "english_ready": lang_ok,
            }
        except Exception as exc:
            return {
                "available": False,
                "status": "UNAVAILABLE",
                "engine": "tesseract",
                "executable_path": str(exe),
                "reason": str(exc),
            }

    def _require_executable(self) -> tuple[str, str | None, str]:
        avail = self.get_availability()
        if not avail.get("available"):
            raise OcrUnavailableError(
                avail.get("reason") or "Tesseract OCR engine is unavailable.",
                details={
                    "status": avail.get("status"),
                    "executable_path": avail.get("executable_path"),
                },
            )
        exe = str(avail["executable_path"])
        tessdata = avail.get("tessdata_dir")
        version = str(avail.get("version") or "tesseract")
        return exe, str(tessdata) if tessdata else None, version

    def extract(
        self,
        rgb_image: Image.Image,
        *,
        strategy: str = "auto",
        lang: str | None = None,
        target_space: str = CoordinateSpace.IMAGE_PIXELS.value,
        pdf_page_size: tuple[float, float] | None = None,
        timeout_seconds: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> OcrOutput:
        """Run preprocessed OCR extraction returning reading-order lines & original coordinates."""
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("OCR extraction cancelled prior to start.")

        exe, tessdata_dir, version = self._require_executable()
        ocr_lang = (lang or self._settings.ocr_language).strip() or "eng"
        timeout_s = timeout_seconds or self._settings.ocr_page_timeout_seconds

        t0 = time.perf_counter()
        prep = self._preprocessor.prepare(rgb_image, strategy=strategy)

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("OCR extraction cancelled prior to Tesseract call.")

        orig_tess_prefix = os.environ.get("TESSDATA_PREFIX")
        with self._lock:
            pytesseract.pytesseract.tesseract_cmd = exe
            if tessdata_dir:
                os.environ["TESSDATA_PREFIX"] = tessdata_dir
            try:
                data = pytesseract.image_to_data(
                    prep.image,
                    lang=ocr_lang,
                    output_type=pytesseract.Output.DICT,
                    timeout=timeout_s,
                )
            except pytesseract.TesseractError as exc:
                raise OcrProcessingError(
                    f"Tesseract failed during OCR extraction: {exc}",
                    details={"engine": exe, "language": ocr_lang},
                ) from exc
            except RuntimeError as exc:
                raise OcrProcessingError(
                    f"OCR page processing timed out after {timeout_s}s.",
                    details={"timeout_seconds": timeout_s},
                ) from exc
            finally:
                if orig_tess_prefix is None:
                    os.environ.pop("TESSDATA_PREFIX", None)
                else:
                    os.environ["TESSDATA_PREFIX"] = orig_tess_prefix

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("OCR extraction cancelled after Tesseract call.")

        # Transform coordinates back to original image pixels or PDF points
        coord_scale_x = prep.scale_x
        coord_scale_y = prep.scale_y
        if (
            target_space == CoordinateSpace.PDF_POINTS.value
            and pdf_page_size is not None
            and prep.original_width > 0
            and prep.original_height > 0
        ):
            coord_scale_x *= pdf_page_size[0] / float(prep.original_width)
            coord_scale_y *= pdf_page_size[1] / float(prep.original_height)

        word_boxes: list[dict[str, Any]] = []
        confs: list[float] = []
        lines_grouped: dict[tuple[int, int, int], list[str]] = {}

        n_items = len(data.get("text", []))
        for idx in range(n_items):
            word = str(data["text"][idx] or "").strip()
            if not word:
                continue
            raw_conf = float(data["conf"][idx]) if str(data["conf"][idx]) != "-1" else None
            x0 = round(float(data["left"][idx]) * coord_scale_x, 2)
            y0 = round(float(data["top"][idx]) * coord_scale_y, 2)
            w = float(data["width"][idx]) * coord_scale_x
            h = float(data["height"][idx]) * coord_scale_y
            x1 = round(x0 + max(0.0, w), 2)
            y1 = round(y0 + max(0.0, h), 2)

            blk = int(data["block_num"][idx])
            par = int(data["par_num"][idx])
            ln = int(data["line_num"][idx])
            lines_grouped.setdefault((blk, par, ln), []).append(word)

            if raw_conf is not None and raw_conf >= 0.0:
                confs.append(raw_conf)
            if len(word_boxes) < 400:  # cap JSON box payload cleanly
                word_boxes.append(
                    {
                        "text": word,
                        "confidence": round(raw_conf, 2) if raw_conf is not None else None,
                        "bbox": [x0, y0, x1, y1],
                        "block_num": blk,
                        "line_num": ln,
                    }
                )

        ordered_lines = [
            " ".join(tokens)
            for _k, tokens in sorted(lines_grouped.items(), key=lambda item: item[0])
            if tokens
        ]
        extracted_text = "\n".join(ordered_lines).strip()
        mean_conf = round(sum(confs) / len(confs), 2) if confs else None
        low_conf_words = sum(1 for c in confs if c < 60.0)
        low_conf_warning = bool(mean_conf is not None and mean_conf < 65.0)
        warnings: list[str] = []
        if low_conf_warning:
            warnings.append(
                f"Low mean Tesseract confidence ({mean_conf:.1f}/100); review OCR text carefully."
            )
        if not extracted_text:
            warnings.append("Tesseract detected no readable text on this image.")

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OcrOutput(
            extracted_text=extracted_text,
            mean_confidence=mean_conf,
            low_confidence_warning=low_conf_warning,
            confidence_metadata={
                "mean_confidence": mean_conf,
                "min_confidence": round(min(confs), 2) if confs else None,
                "max_confidence": round(max(confs), 2) if confs else None,
                "word_count": len(confs),
                "low_confidence_word_count": low_conf_words,
                "confidence_note": (
                    "Tesseract engine confidence heuristic (0-100), not calibrated probability."
                ),
            },
            word_boxes=word_boxes,
            processing_configuration={
                "strategy": prep.strategy,
                "applied_transforms": prep.applied_transforms,
                "preprocessing_version": prep.preprocessing_version,
                "coordinate_space": target_space,
                "scale_x": round(coord_scale_x, 4),
                "scale_y": round(coord_scale_y, 4),
                "source_dimensions": [prep.original_width, prep.original_height],
                "processed_dimensions": [prep.processed_width, prep.processed_height],
            },
            ocr_engine="tesseract",
            ocr_version=version,
            ocr_language=ocr_lang,
            processing_duration_ms=duration_ms,
            status="COMPLETED" if extracted_text else "EMPTY",
            warnings=warnings,
        )
