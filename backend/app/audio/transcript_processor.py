"""Transcript text normalization, repetition guard, & multi-window overlap reconciliation."""

from __future__ import annotations

import re
import unicodedata

from backend.app.audio.contracts import TranscriptSegmentDraft

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE_RE = re.compile(r"\s+")


def normalize_transcript_text(raw: str) -> str:
    """Apply conservative Unicode NFC & whitespace cleanup preserving spoken terms/numbers."""
    cleaned = unicodedata.normalize("NFC", raw or "")
    cleaned = _CTRL_RE.sub("", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def is_repetitive_hallucination(text: str) -> bool:
    """Detect degenerate identical multi-loop Whisper decoding hallucinations."""
    norm = normalize_transcript_text(text).lower()
    if not norm:
        return True
    words = norm.split()
    if len(words) < 8:
        return False
    # Check single token dominance (>= 85% identical token in >= 10 tokens)
    if len(words) >= 10:
        from collections import Counter

        most_cnt = Counter(words).most_common(1)[0][1]
        if most_cnt / float(len(words)) >= 0.85:
            return True
    # Check repeating 2-4 word n-gram repeated >= 5 consecutive times
    for n in (1, 2, 3, 4):
        if len(words) < n * 5:
            continue
        streak = 1
        prev = tuple(words[:n])
        for i in range(n, len(words) - n + 1, n):
            cur = tuple(words[i : i + n])
            if cur == prev:
                streak += 1
                if streak >= 5:
                    return True
            else:
                streak = 1
                prev = cur
    return False


def reconcile_window_segments(
    segments: list[TranscriptSegmentDraft],
    *,
    max_duration_ms: int,
) -> list[TranscriptSegmentDraft]:
    """Ensure strictly valid timestamps, deduplicate boundary overlaps, & re-index sequentially."""
    if not segments:
        return []

    max_ms = max(1, int(max_duration_ms))
    accepted: list[TranscriptSegmentDraft] = []

    for seg in segments:
        norm = normalize_transcript_text(seg.original_text)
        if not norm:
            continue
        s_ms = max(0, min(int(seg.start_ms), max_ms - 1))
        e_ms = max(s_ms + 1, min(int(seg.end_ms), max_ms))

        # Check overlap seam strictly when adjacent windows overlap in playback time
        if accepted:
            prev = accepted[-1]
            cur_meta = seg.timing_metadata or {}
            prev_meta = prev.timing_metadata or {}
            same_window = (
                cur_meta.get("window_index") is not None
                and cur_meta.get("window_index") == prev_meta.get("window_index")
            )
            cur_win_start = cur_meta.get("window_start_ms")
            cur_overlap_ms = int(cur_meta.get("overlap_prefix_ms") or 0)
            in_overlap_zone = (
                s_ms < prev.end_ms
                or (
                    not same_window
                    and cur_win_start is not None
                    and cur_overlap_ms > 0
                    and s_ms <= (int(cur_win_start) + cur_overlap_ms + 500)
                    and (s_ms - prev.end_ms) <= 1000
                )
            )
            if not same_window and in_overlap_zone:
                prev_words = prev.normalized_text.lower().split()
                cur_words = norm.lower().split()
                # Exact duplicate only dropped across genuine overlap zone
                if norm.lower() == prev.normalized_text.lower() and s_ms < prev.end_ms:
                    continue
                # Conservative suffix-prefix overlap (at least 3 matching words)
                overlap_k = 0
                max_k = min(len(prev_words), len(cur_words), 12)
                for k in range(max_k, 2, -1):
                    if prev_words[-k:] == cur_words[:k]:
                        overlap_k = k
                        break
                if overlap_k > 0:
                    orig_words = seg.original_text.strip().split()
                    trimmed_orig = " ".join(orig_words[overlap_k:]).strip()
                    trimmed_norm = normalize_transcript_text(trimmed_orig)
                    if not trimmed_norm:
                        continue
                    s_ms = max(s_ms, prev.end_ms)
                    e_ms = max(s_ms + 1, e_ms)
                    seg = TranscriptSegmentDraft(
                        segment_index=seg.segment_index,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        original_text=trimmed_orig,
                        normalized_text=trimmed_norm,
                        language=seg.language,
                        timing_metadata={**seg.timing_metadata, "overlap_trimmed_words": overlap_k},
                        confidence_metadata=seg.confidence_metadata,
                        warnings=list(seg.warnings),
                    )
                    norm = trimmed_norm

        accepted.append(
            TranscriptSegmentDraft(
                segment_index=len(accepted),
                start_ms=s_ms,
                end_ms=e_ms,
                original_text=seg.original_text.strip(),
                normalized_text=norm,
                language=seg.language,
                timing_metadata=seg.timing_metadata,
                confidence_metadata=seg.confidence_metadata,
                warnings=list(seg.warnings),
            )
        )
    return accepted
