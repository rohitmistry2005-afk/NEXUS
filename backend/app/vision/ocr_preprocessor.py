"""Configurable OCR preprocessing strategies with exact inverse coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

PREPROCESSING_VERSION = "ocr-prep-v1.0"


@dataclass(frozen=True)
class PreprocessedOcrImage:
    """Processed image prepared for Tesseract alongside coordinate scale back to original."""

    image: Image.Image
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float  # original_x = processed_x * scale_x
    scale_y: float  # original_y = processed_y * scale_y
    strategy: str
    applied_transforms: list[str]
    preprocessing_version: str = PREPROCESSING_VERSION


class OcrPreprocessor:
    """Applies controlled grayscale, autocontrast, bounded scaling, and adaptive thresholding."""

    @staticmethod
    def _otsu_threshold(gray_arr: np.ndarray) -> int:
        hist, _ = np.histogram(gray_arr.ravel(), bins=256, range=(0, 256))
        total = gray_arr.size
        if total == 0:
            return 128
        sum_total = float(np.dot(np.arange(256), hist))
        sum_bg = 0.0
        w_bg = 0
        max_var = -1.0
        best_t = 128
        for t in range(256):
            w_bg += int(hist[t])
            if w_bg == 0:
                continue
            w_fg = total - w_bg
            if w_fg == 0:
                break
            sum_bg += t * float(hist[t])
            m_bg = sum_bg / w_bg
            m_fg = (sum_total - sum_bg) / w_fg
            between = float(w_bg) * float(w_fg) * (m_bg - m_fg) ** 2
            if between > max_var:
                max_var = between
                best_t = t
        return best_t

    def prepare(
        self,
        rgb_image: Image.Image,
        *,
        strategy: str = "auto",
        max_ocr_side: int = 2400,
        min_upscale_side: int = 500,
    ) -> PreprocessedOcrImage:
        """Prepare high-resolution grayscale/normalized image retaining exact coordinate scale."""
        orig_w, orig_h = rgb_image.size
        transforms: list[str] = []
        work = rgb_image

        longest = max(orig_w, orig_h)
        if longest < min_upscale_side and longest > 0:
            factor = min(2.0, float(min_upscale_side) / float(longest))
            target_w = max(1, int(round(orig_w * factor)))
            target_h = max(1, int(round(orig_h * factor)))
            work = work.resize((target_w, target_h), Image.Resampling.LANCZOS)
            transforms.append(f"upscale_lanczos({factor:.2f}x)")
        elif longest > max_ocr_side:
            factor = float(max_ocr_side) / float(longest)
            target_w = max(1, int(round(orig_w * factor)))
            target_h = max(1, int(round(orig_h * factor)))
            work = work.resize((target_w, target_h), Image.Resampling.LANCZOS)
            transforms.append(f"downscale_lanczos({factor:.2f}x)")

        norm_strategy = (strategy or "auto").strip().lower()
        if norm_strategy != "none":
            work = ImageOps.grayscale(work)
            transforms.append("grayscale")

            arr = np.asarray(work, dtype=np.uint8)
            contrast_span = int(arr.max()) - int(arr.min()) if arr.size else 0

            if norm_strategy in ("low_contrast", "threshold") or (
                norm_strategy == "auto" and contrast_span < 140
            ):
                work = ImageOps.autocontrast(work, cutoff=1)
                transforms.append("autocontrast(cutoff=1)")
                work = work.filter(ImageFilter.MedianFilter(size=3))
                transforms.append("median_denoise(3)")
                if norm_strategy == "threshold":
                    t_val = self._otsu_threshold(np.asarray(work, dtype=np.uint8))
                    bin_arr = np.where(np.asarray(work) >= t_val, 255, 0).astype(np.uint8)
                    work = Image.fromarray(bin_arr, mode="L")
                    transforms.append(f"otsu_threshold({t_val})")
            elif norm_strategy in ("document", "auto"):
                work = ImageOps.autocontrast(work, cutoff=0)
                transforms.append("autocontrast(cutoff=0)")

        proc_w, proc_h = work.size
        scale_x = float(orig_w) / float(max(1, proc_w))
        scale_y = float(orig_h) / float(max(1, proc_h))

        return PreprocessedOcrImage(
            image=work,
            original_width=orig_w,
            original_height=orig_h,
            processed_width=proc_w,
            processed_height=proc_h,
            scale_x=scale_x,
            scale_y=scale_y,
            strategy=norm_strategy,
            applied_transforms=transforms,
        )
