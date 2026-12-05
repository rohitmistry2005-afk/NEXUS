"""Deterministic bounded adaptive uniform + scene-change video frame sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SamplingDecision:
    """Decision returned per decoded low-res preview frame."""

    should_keep: bool
    reason: str  # initial | interval | scene_change | tail | skip
    scene_score: float


class AdaptiveFrameSampler:
    """Schedules bounded frame retention covering full video duration without front-loading."""

    def __init__(
        self,
        *,
        declared_duration_ms: int,
        max_retained_frames: int,
        target_interval_seconds: float,
        scene_diff_threshold: float,
        min_scene_gap_ms: int = 1200,
    ) -> None:
        self._max_frames = max(4, int(max_retained_frames))
        self._target_interval_ms = max(250, int(round(target_interval_seconds * 1000.0)))
        self._scene_threshold = float(scene_diff_threshold)
        self._min_scene_gap_ms = max(200, int(min_scene_gap_ms))

        # Reserve ~75% slots for full-duration uniform anchors, remaining for sharp scene changes
        self._uniform_budget = max(3, int(round(self._max_frames * 0.75)))
        if declared_duration_ms > 0:
            denom = float(max(1, self._uniform_budget - 1))
            adaptive_ms = int(math.ceil(declared_duration_ms / denom))
            self._effective_interval_ms = max(self._target_interval_ms, adaptive_ms)
        else:
            self._effective_interval_ms = self._target_interval_ms

        self._prev_thumb: np.ndarray | None = None
        self._next_interval_ms: int | None = None
        self._last_kept_ms: int | None = None
        self._last_scene_kept_ms: int | None = None
        self._kept_count = 0
        self._scene_kept_count = 0
        self._scene_budget = max(1, self._max_frames - self._uniform_budget)

    @property
    def effective_interval_ms(self) -> int:
        return self._effective_interval_ms

    def policy_summary(self) -> dict[str, Any]:
        return {
            "strategy": "adaptive_uniform_plus_scene_diff",
            "max_retained_frames": self._max_frames,
            "uniform_slot_budget": self._uniform_budget,
            "scene_slot_budget": self._scene_budget,
            "effective_interval_ms": self._effective_interval_ms,
            "scene_diff_threshold": self._scene_threshold,
            "retained_count": self._kept_count,
            "scene_triggers": self._scene_kept_count,
        }

    def evaluate_frame(
        self,
        *,
        timestamp_ms: int,
        thumb_gray: np.ndarray,
        is_first_decoded: bool,
    ) -> SamplingDecision:
        """Compute lightweight scene diff (64x36 gray) & decide whether to persist full frame."""
        scene_score = 0.0
        if self._prev_thumb is not None and self._prev_thumb.shape == thumb_gray.shape:
            diff = np.abs(
                thumb_gray.astype(np.float32) - self._prev_thumb.astype(np.float32)
            )
            scene_score = float(np.mean(diff) / 255.0)
        self._prev_thumb = thumb_gray

        if is_first_decoded or self._last_kept_ms is None:
            self._next_interval_ms = timestamp_ms + self._effective_interval_ms
            self._last_kept_ms = timestamp_ms
            self._kept_count += 1
            return SamplingDecision(should_keep=True, reason="initial", scene_score=1.0)

        if self._kept_count >= self._max_frames:
            return SamplingDecision(
                should_keep=False, reason="skip", scene_score=round(scene_score, 4)
            )

        # Scheduled full-duration uniform anchor
        if self._next_interval_ms is not None and timestamp_ms >= self._next_interval_ms:
            while self._next_interval_ms <= timestamp_ms:
                self._next_interval_ms += self._effective_interval_ms
            self._last_kept_ms = timestamp_ms
            self._kept_count += 1
            return SamplingDecision(
                should_keep=True, reason="interval", scene_score=round(scene_score, 4)
            )

        # Significant visual transition outside minimum debounce window
        since_kept = timestamp_ms - self._last_kept_ms
        since_scene = (
            (timestamp_ms - self._last_scene_kept_ms)
            if self._last_scene_kept_ms is not None
            else since_kept
        )
        if (
            scene_score >= self._scene_threshold
            and since_kept >= self._min_scene_gap_ms
            and since_scene >= self._min_scene_gap_ms
            and self._scene_kept_count < self._scene_budget
        ):
            self._last_kept_ms = timestamp_ms
            self._last_scene_kept_ms = timestamp_ms
            self._kept_count += 1
            self._scene_kept_count += 1
            return SamplingDecision(
                should_keep=True, reason="scene_change", scene_score=round(scene_score, 4)
            )

        return SamplingDecision(should_keep=False, reason="skip", scene_score=round(scene_score, 4))

    def can_keep_tail_frame(self, timestamp_ms: int) -> bool:
        """Keep the final decoded video frame if distinct enough and budget allows."""
        if self._kept_count >= self._max_frames or self._last_kept_ms is None:
            return False
        if (timestamp_ms - self._last_kept_ms) < 500:
            return False
        self._last_kept_ms = timestamp_ms
        self._kept_count += 1
        return True
