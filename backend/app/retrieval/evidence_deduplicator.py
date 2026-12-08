"""Modality-aware evidence deduplication preserving cross-modal corroboration."""

from __future__ import annotations

from typing import Any

from backend.app.reasoning.evidence_selector import _overlap_ratio


def _temporal_bounds(item: dict[str, Any]) -> tuple[str | None, int | None, int | None]:
    mod = str(item.get("modality") or "document").lower()
    if mod == "audio_transcript":
        asset = item.get("audio_asset_id")
        s_ms = item.get("audio_start_ms")
        e_ms = item.get("audio_end_ms")
        return (
            str(asset) if asset else None,
            int(s_ms) if s_ms is not None else None,
            int(e_ms) if e_ms is not None else None,
        )
    if mod == "video_transcript":
        asset = item.get("video_asset_id")
        s_ms = (
            item.get("audio_start_ms")
            if item.get("audio_start_ms") is not None
            else item.get("video_timestamp_ms")
        )
        e_ms = item.get("audio_end_ms") if item.get("audio_end_ms") is not None else s_ms
        return (
            str(asset) if asset else None,
            int(s_ms) if s_ms is not None else None,
            int(e_ms) if e_ms is not None else None,
        )
    return None, None, None


def _temporal_overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = min(a_end, b_end) - max(a_start, b_start)
    if inter <= 0:
        return 0.0
    len_a = max(1, a_end - a_start)
    len_b = max(1, b_end - b_start)
    return inter / float(min(len_a, len_b))


class ModalityAwareDeduplicator:
    """Suppresses intra-modality near-duplicates while keeping cross-modal corroboration intact."""

    def __init__(
        self,
        *,
        text_overlap_threshold: float = 0.82,
        temporal_overlap_ratio: float = 0.65,
    ) -> None:
        self._text_thresh = float(text_overlap_threshold)
        self._temporal_thresh = float(temporal_overlap_ratio)

    def deduplicate(self, candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        seen_chunk_ids: set[str] = set()
        seen_hashes_per_mod: set[tuple[str, str, str]] = set()
        dropped = 0

        for item in candidates:
            cid = str(item.get("chunk_id") or "")
            sid = str(item.get("source_id") or "")
            mod = str(item.get("modality") or "document").lower()
            chash = str(item.get("chunk_content_hash") or "")
            txt = str(item.get("text") or "").strip()

            if cid and cid in seen_chunk_ids:
                dropped += 1
                continue
            if chash and (sid, mod, chash) in seen_hashes_per_mod:
                dropped += 1
                continue

            # Only compare against items in the SAME (source_id, modality)
            is_dup = False
            asset_id, s_ms, e_ms = _temporal_bounds(item)
            for prev in kept:
                if str(prev.get("source_id") or "") != sid:
                    continue
                if str(prev.get("modality") or "document").lower() != mod:
                    # Keep distinct cross-modal evidence (e.g., video_transcript vs video_ocr)
                    continue

                prev_txt = str(prev.get("text") or "").strip()
                txt_sim = _overlap_ratio(txt, prev_txt) if (txt and prev_txt) else 0.0
                if txt_sim >= self._text_thresh:
                    is_dup = True
                    break

                # Temporal window overlap check for repeated/windowed transcript segments
                p_asset, p_start, p_end = _temporal_bounds(prev)
                if (
                    asset_id is not None
                    and p_asset == asset_id
                    and s_ms is not None
                    and e_ms is not None
                    and p_start is not None
                    and p_end is not None
                ):
                    t_ratio = _temporal_overlap_ratio(s_ms, e_ms, p_start, p_end)
                    if t_ratio >= self._temporal_thresh and (
                        txt_sim >= 0.35 or t_ratio >= 0.9
                    ):
                        is_dup = True
                        break

            if is_dup:
                dropped += 1
                continue

            if cid:
                seen_chunk_ids.add(cid)
            if chash:
                seen_hashes_per_mod.add((sid, mod, chash))
            kept.append(dict(item))

        for pos, row in enumerate(kept, start=1):
            row["rank"] = pos
        return kept, dropped
