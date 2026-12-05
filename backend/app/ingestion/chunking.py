"""Deterministic, structure-preserving, token-aware chunking engine."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.core.exceptions import ExtractionLimitExceededError
from backend.app.ingestion.contracts import ChunkRecord, ExtractedContentUnit
from backend.app.ingestion.tokenizer_manager import TokenizerManager

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?:\n+)")


@dataclass(frozen=True)
class _UnitSpan:
    unit: ExtractedContentUnit
    start_offset: int
    end_offset: int


@dataclass(frozen=True)
class _AtomicSegment:
    text: str
    start_offset: int
    end_offset: int
    unit: ExtractedContentUnit
    token_count: int


class TokenAwareChunker:
    """Produces deterministic token-bounded chunks with complete ContentUnit provenance."""

    strategy_name = "structure_token_window"
    chunking_version = "1.0"

    def __init__(self, settings: Settings, tokenizer_manager: TokenizerManager) -> None:
        self._settings = settings
        self._tokenizer = tokenizer_manager

    def chunk_units(
        self,
        units: list[ExtractedContentUnit],
        *,
        cancellation_check: Callable[[], None] | None = None,
    ) -> list[ChunkRecord]:
        if not units:
            return []

        self._tokenizer.ensure_loaded()
        target_tokens = self._settings.chunk_target_tokens
        overlap_tokens = min(self._settings.chunk_overlap_tokens, max(0, target_tokens - 1))

        # Build canonical normalized document stream & unit offset spans
        unit_spans: list[_UnitSpan] = []
        segments: list[_AtomicSegment] = []
        cursor = 0

        for idx, unit in enumerate(units):
            if cancellation_check is not None and idx % 20 == 0:
                cancellation_check()
            text = unit.normalized_text.strip()
            if not text:
                continue
            if cursor > 0:
                cursor += 2  # separator "\n\n" in canonical normalized stream
            u_start = cursor
            u_end = u_start + len(text)
            cursor = u_end
            unit_spans.append(_UnitSpan(unit=unit, start_offset=u_start, end_offset=u_end))

            # Keep intact if unit fits target_tokens; otherwise split by sentence or token window
            unit_tokens = self._tokenizer.count_tokens(text)
            if unit_tokens <= target_tokens:
                segments.append(
                    _AtomicSegment(
                        text=text,
                        start_offset=u_start,
                        end_offset=u_end,
                        unit=unit,
                        token_count=max(1, unit_tokens),
                    )
                )
            else:
                segments.extend(
                    self._split_oversized_unit(
                        unit=unit,
                        text=text,
                        base_offset=u_start,
                        target_tokens=target_tokens,
                        overlap_tokens=overlap_tokens,
                        cancellation_check=cancellation_check,
                    )
                )

        if not segments:
            return []

        chunks: list[ChunkRecord] = []
        window: list[_AtomicSegment] = []

        def _emit_window(segs: list[_AtomicSegment]) -> None:
            if not segs:
                return
            combined_text = "\n\n".join(s.text for s in segs)
            exact_tokens = self._tokenizer.count_tokens(combined_text)
            if exact_tokens <= 0:
                return
            start_off = segs[0].start_offset
            end_off = segs[-1].end_offset
            contributing: list[int] = []
            for s in segs:
                if s.unit.sequence_index not in contributing:
                    contributing.append(s.unit.sequence_index)
            primary_unit = segs[0].unit
            pages = sorted({s.unit.page_number for s in segs if s.unit.page_number is not None})
            content_hash = hashlib.sha256(combined_text.encode("utf-8")).hexdigest()

            if len(chunks) >= self._settings.max_chunks_per_source:
                raise ExtractionLimitExceededError(
                    "Generated chunk count exceeds per-source limit.",
                    details={"max_chunks": self._settings.max_chunks_per_source},
                )

            ocr_unit = next(
                (s.unit for s in segs if s.unit.metadata.get("extraction_method") == "ocr"),
                None,
            )
            chunk_meta = {
                "model_compatible": self._tokenizer.is_model_compatible,
                "page_numbers": pages,
                "unit_types": [s.unit.unit_type for s in segs],
            }
            if ocr_unit is not None:
                chunk_meta["extraction_method"] = "ocr"
                for key in (
                    "ocr_engine",
                    "ocr_version",
                    "ocr_language",
                    "mean_confidence",
                    "visual_asset_id",
                    "coordinate_space",
                ):
                    if key in ocr_unit.metadata and ocr_unit.metadata[key] is not None:
                        chunk_meta[key] = ocr_unit.metadata[key]
                if ocr_unit.bounding_box is not None:
                    chunk_meta["bounding_box"] = list(ocr_unit.bounding_box)

            audio_units = [
                s.unit for s in segs if s.unit.metadata.get("audio_asset_id") is not None
            ]
            if audio_units:
                first_au = audio_units[0]
                chunk_meta["modality"] = str(
                    first_au.metadata.get("modality") or "audio_transcript"
                )
                chunk_meta["audio_asset_id"] = first_au.metadata.get("audio_asset_id")
                chunk_meta["audio_transcript_id"] = first_au.metadata.get("audio_transcript_id")
                starts = [
                    int(u.metadata["audio_start_ms"])
                    for u in audio_units
                    if u.metadata.get("audio_start_ms") is not None
                ]
                ends = [
                    int(u.metadata["audio_end_ms"])
                    for u in audio_units
                    if u.metadata.get("audio_end_ms") is not None
                ]
                if starts:
                    chunk_meta["audio_start_ms"] = min(starts)
                if ends:
                    chunk_meta["audio_end_ms"] = max(ends)
                chunk_meta["audio_segment_ids"] = list(
                    dict.fromkeys(
                        str(u.metadata["audio_segment_id"])
                        for u in audio_units
                        if u.metadata.get("audio_segment_id") is not None
                    )
                )
                chunk_meta["segment_indices"] = list(
                    dict.fromkeys(
                        int(u.metadata["segment_index"])
                        for u in audio_units
                        if u.metadata.get("segment_index") is not None
                    )
                )
                for key in ("language", "model_id", "model_revision", "timing_provenance"):
                    if first_au.metadata.get(key) is not None:
                        chunk_meta[key] = first_au.metadata[key]

            video_units = [
                s.unit for s in segs if s.unit.metadata.get("video_asset_id") is not None
            ]
            if video_units:
                first_vu = video_units[0]
                v_mod = str(first_vu.metadata.get("modality") or "")
                if v_mod in ("video_ocr", "video_transcript"):
                    chunk_meta["modality"] = v_mod
                chunk_meta["video_asset_id"] = first_vu.metadata.get("video_asset_id")
                if first_vu.metadata.get("video_frame_id") is not None:
                    chunk_meta["video_frame_id"] = first_vu.metadata.get("video_frame_id")
                if first_vu.metadata.get("frame_index") is not None:
                    chunk_meta["frame_index"] = int(first_vu.metadata["frame_index"])
                v_ts_list = [
                    int(u.metadata["video_timestamp_ms"])
                    for u in video_units
                    if u.metadata.get("video_timestamp_ms") is not None
                ]
                if v_ts_list:
                    chunk_meta["video_timestamp_ms"] = min(v_ts_list)
                elif chunk_meta.get("audio_start_ms") is not None:
                    chunk_meta["video_timestamp_ms"] = int(chunk_meta["audio_start_ms"])
                for key in ("visual_asset_id", "timing_provenance"):
                    if first_vu.metadata.get(key) is not None:
                        chunk_meta[key] = first_vu.metadata[key]

            chunks.append(
                ChunkRecord(
                    sequence_index=len(chunks),
                    text=combined_text,
                    token_count=exact_tokens,
                    tokenizer_identifier=self._tokenizer.identifier,
                    tokenizer_version=self._tokenizer.version,
                    chunking_strategy=self.strategy_name,
                    chunking_version=self.chunking_version,
                    normalized_start_offset=start_off,
                    normalized_end_offset=end_off,
                    content_hash=content_hash,
                    page_number=primary_unit.page_number,
                    heading_path=list(primary_unit.heading_path),
                    primary_unit_sequence=primary_unit.sequence_index,
                    contributing_unit_sequences=contributing,
                    metadata=chunk_meta,
                )
            )

        for seg in segments:
            if cancellation_check is not None:
                cancellation_check()

            if not window:
                window = [seg]
                continue

            prev_u = window[-1].unit
            cur_mod = seg.unit.metadata.get("modality")
            prev_mod = prev_u.metadata.get("modality")
            cur_vf = seg.unit.metadata.get("video_frame_id")
            prev_vf = prev_u.metadata.get("video_frame_id")
            boundary_break = (
                cur_mod in ("video_ocr", "video_transcript")
                or prev_mod in ("video_ocr", "video_transcript")
            ) and (cur_mod != prev_mod or (cur_mod == "video_ocr" and cur_vf != prev_vf))

            # Check actual token count when joining with separator
            candidate_text = "\n\n".join([*(s.text for s in window), seg.text])
            candidate_tokens = self._tokenizer.count_tokens(candidate_text)
            if not boundary_break and candidate_tokens <= target_tokens:
                window.append(seg)
            else:
                _emit_window(window)
                # Build bounded overlap tail strictly <= overlap_tokens (never cross video boundary)
                tail: list[_AtomicSegment] = []
                if overlap_tokens > 0 and not boundary_break:
                    for prev_seg in reversed(window):
                        if prev_seg.token_count > overlap_tokens:
                            break
                        trial = [prev_seg, *tail]
                        trial_tokens = self._tokenizer.count_tokens(
                            "\n\n".join(s.text for s in trial)
                        )
                        if trial_tokens <= overlap_tokens and (
                            self._tokenizer.count_tokens(
                                "\n\n".join([*(s.text for s in trial), seg.text])
                            )
                            <= target_tokens
                        ):
                            tail = trial
                        else:
                            break
                window = [*tail, seg]

        if window:
            _emit_window(window)

        return chunks

    def _split_oversized_unit(
        self,
        *,
        unit: ExtractedContentUnit,
        text: str,
        base_offset: int,
        target_tokens: int,
        overlap_tokens: int,
        cancellation_check: Callable[[], None] | None,
    ) -> list[_AtomicSegment]:
        segments: list[_AtomicSegment] = []
        # First split by sentence boundaries while tracking exact character offsets
        parts: list[tuple[str, int, int]] = []
        pos = 0
        for m in _SENTENCE_SPLIT_RE.finditer(text):
            piece = text[pos : m.start()].strip()
            if piece:
                lead = text.find(piece, pos)
                parts.append((piece, lead, lead + len(piece)))
            pos = m.end()
        tail_piece = text[pos:].strip()
        if tail_piece:
            lead = text.find(tail_piece, pos)
            parts.append((tail_piece, lead, lead + len(tail_piece)))

        if not parts:
            parts = [(text, 0, len(text))]

        for part_text, rel_start, rel_end in parts:
            if cancellation_check is not None:
                cancellation_check()
            tok_count = self._tokenizer.count_tokens(part_text)
            if tok_count <= target_tokens:
                segments.append(
                    _AtomicSegment(
                        text=part_text,
                        start_offset=base_offset + rel_start,
                        end_offset=base_offset + rel_end,
                        unit=unit,
                        token_count=max(1, tok_count),
                    )
                )
            else:
                # Split oversized sentence/code block by exact tokenizer offsets
                enc = self._tokenizer.encode_with_offsets(part_text)
                n_toks = len(enc.offsets)
                step = max(1, target_tokens - overlap_tokens)
                idx = 0
                while idx < n_toks:
                    end_idx = min(n_toks, idx + target_tokens)
                    char_start = enc.offsets[idx][0]
                    char_end = enc.offsets[end_idx - 1][1]
                    slice_text = part_text[char_start:char_end].strip()
                    if slice_text:
                        slice_tokens = max(1, self._tokenizer.count_tokens(slice_text))
                        segments.append(
                            _AtomicSegment(
                                text=slice_text,
                                start_offset=base_offset + rel_start + char_start,
                                end_offset=base_offset + rel_start + char_end,
                                unit=unit,
                                token_count=slice_tokens,
                            )
                        )
                    if end_idx >= n_toks:
                        break
                    idx += step

        return segments
