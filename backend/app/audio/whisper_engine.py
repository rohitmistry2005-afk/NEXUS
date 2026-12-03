"""Local CPU Whisper Tiny automatic speech recognition engine with temporal offsets."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from backend.app.audio.audio_decoder import BoundedAudioDecoder
from backend.app.audio.audio_preprocessor import AudioPreprocessor
from backend.app.audio.contracts import (
    AudioLifecycleStatus,
    AudioMetadata,
    TranscriptionOutput,
    TranscriptSegmentDraft,
)
from backend.app.audio.transcript_processor import (
    is_repetitive_hallucination,
    normalize_transcript_text,
    reconcile_window_segments,
)
from backend.app.core.config import Settings
from backend.app.core.exceptions import GenerationCancelledError
from backend.app.core.model_manager import ModelManager

_TS_TAG_RE = re.compile(r"<\|(\d+(?:\.\d+)?)\|>")


def _parse_timestamped_spans(
    raw_decoded: str, *, win_duration_s: float
) -> list[tuple[float, float, str]]:
    """Parse Whisper `<|s.ss|> text <|e.ee|>` decoded tokens into bounded relative spans."""
    matches = list(_TS_TAG_RE.finditer(raw_decoded or ""))
    if not matches:
        return []
    spans: list[tuple[float, float, str]] = []
    idx = 0
    while idx < len(matches):
        s_sec = float(matches[idx].group(1))
        text_start = matches[idx].end()
        if idx + 1 < len(matches):
            next_m = matches[idx + 1]
            seg_txt = raw_decoded[text_start : next_m.start()].strip()
            e_sec = float(next_m.group(1))
            if seg_txt:
                spans.append((s_sec, max(s_sec + 0.05, e_sec), seg_txt))
                # Consume closing timestamp only when next span opens with its own timestamp
                if idx + 2 < len(matches) and next_m.end() == matches[idx + 2].start():
                    idx += 2
                    continue
                idx += 1
                continue
            idx += 1
        else:
            tail = raw_decoded[text_start:].strip()
            if tail:
                spans.append((s_sec, max(s_sec + 0.05, win_duration_s), tail))
            break
    return spans


def _extract_language_code(processor: Any, generated_ids: Any) -> str | None:
    """Inspect Whisper's forced/predicted language token cleanly without fake probabilities."""
    try:
        seq = generated_ids[0].tolist()
        for tid in seq[:8]:
            tok = processor.tokenizer.convert_ids_to_tokens(int(tid)) or ""
            tok = str(tok).strip()
            if tok.startswith("<|") and tok.endswith("|>") and 2 <= len(tok) - 4 <= 6:
                code = tok[2:-2]
                if code.isalpha() and code not in (
                    "startoftranscript",
                    "transcribe",
                    "translate",
                    "notimestamps",
                    "endoftext",
                    "nospeech",
                ):
                    return code
    except Exception:
        return None
    return None


class WhisperTranscriptionEngine:
    """Executes local Whisper Tiny CPU inference across bounded decoded audio windows."""

    def __init__(self, *, settings: Settings, model_manager: ModelManager) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._decoder = BoundedAudioDecoder(settings)
        self._preprocessor = AudioPreprocessor(settings)

    def transcribe_file(
        self,
        file_path: Path,
        *,
        metadata: AudioMetadata,
        requested_language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> TranscriptionOutput:
        t0 = time.perf_counter()
        raw_segments: list[TranscriptSegmentDraft] = []
        warnings: list[str] = list(metadata.warnings)
        detected_langs: list[str] = []
        processed_duration_ms = 0
        had_partial_warning = False
        completed_windows = 0
        silence_windows = 0
        step_s = max(
            1,
            int(
                self._settings.whisper_window_seconds
                - self._settings.whisper_overlap_seconds
            ),
        )
        expected_windows = (
            max(1, int((max(1, metadata.duration_ms) + (step_s * 1000) - 1) // (step_s * 1000)))
            if metadata.duration_ms > 0
            else 0
        )

        config_payload = {
            "model_id": self._settings.whisper_model_id,
            "revision": self._settings.whisper_model_revision,
            "task": "transcribe",
            "requested_language": requested_language,
            "device": self._settings.audio_device,
            "batch_size": self._settings.whisper_batch_size,
            "window_seconds": self._settings.whisper_window_seconds,
            "overlap_seconds": self._settings.whisper_overlap_seconds,
            "target_sample_rate": self._settings.audio_target_sample_rate,
        }
        config_hash = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

        import torch

        with self._model_manager.acquire_model(self._settings.whisper_model_name) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]

            for dec_win in self._decoder.iter_windows(
                file_path,
                metadata=metadata,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Transcription cancelled between windows.")

                prep = self._preprocessor.prepare_window(dec_win, cancel_event=cancel_event)
                win = prep.window
                completed_windows += 1
                processed_duration_ms = max(processed_duration_ms, win.end_ms)

                if prep.replaced_non_finite > 0:
                    warnings.append(
                        f"Window {win.window_index}: replaced {prep.replaced_non_finite} "
                        "non-finite PCM sample(s)."
                    )
                if prep.is_near_silence:
                    silence_windows += 1
                    # Track processed silence accurately without fabricating speech
                    continue

                active_regions = self._preprocessor.segment_active_regions(win)
                if not active_regions:
                    silence_windows += 1
                    continue

                for reg_off_ms, reg_end_off_ms, reg_samples in active_regions:
                    if cancel_event is not None and cancel_event.is_set():
                        raise GenerationCancelledError("Transcription cancelled between regions.")
                    reg_abs_start = win.start_ms + reg_off_ms
                    reg_abs_end = min(win.end_ms, win.start_ms + reg_end_off_ms)

                    feats = processor(
                        reg_samples,
                        sampling_rate=win.sample_rate,
                        return_tensors="pt",
                    ).input_features

                    gen_kwargs: dict[str, Any] = {
                        "task": "transcribe",
                        "return_timestamps": True,
                    }
                    if requested_language:
                        gen_kwargs["language"] = requested_language

                    with torch.inference_mode():
                        gen_out = model.generate(feats, **gen_kwargs)

                    raw_ts_text = processor.tokenizer.decode(
                        gen_out[0],
                        skip_special_tokens=True,
                        decode_with_timestamps=True,
                    )
                    lang_tok = _extract_language_code(processor, gen_out) or requested_language
                    if lang_tok:
                        detected_langs.append(lang_tok)

                    reg_dur_s = max(0.05, (reg_abs_end - reg_abs_start) / 1000.0)
                    spans = _parse_timestamped_spans(raw_ts_text, win_duration_s=reg_dur_s)

                    if spans:
                        for s_rel, e_rel, raw_txt in spans:
                            if not raw_txt:
                                continue
                            if is_repetitive_hallucination(raw_txt):
                                warnings.append(
                                    f"Window {win.window_index}: suppressed repetitive "
                                    "Whisper output."
                                )
                                continue
                            abs_start = reg_abs_start + max(0, int(round(s_rel * 1000.0)))
                            abs_end = reg_abs_start + max(
                                max(0, int(round(s_rel * 1000.0))) + 1,
                                int(round(e_rel * 1000.0)),
                            )
                            raw_segments.append(
                                TranscriptSegmentDraft(
                                    segment_index=len(raw_segments),
                                    start_ms=abs_start,
                                    end_ms=min(reg_abs_end, abs_end),
                                    original_text=raw_txt,
                                    normalized_text=normalize_transcript_text(raw_txt),
                                    language=lang_tok,
                                    timing_metadata={
                                        "timing_provenance": f"whisper_{win.timing_provenance}",
                                        "window_index": win.window_index,
                                        "window_start_ms": win.start_ms,
                                        "window_end_ms": win.end_ms,
                                        "overlap_prefix_ms": win.overlap_prefix_ms,
                                        "region_offset_ms": reg_off_ms,
                                    },
                                    confidence_metadata={
                                        "window_rms": win.rms_amplitude,
                                        "window_peak": win.peak_amplitude,
                                        "hallucination_guard_passed": True,
                                    },
                                )
                            )
                    else:
                        # Fallback to active-region span when model omits timestamp tokens
                        plain = processor.tokenizer.decode(
                            gen_out[0], skip_special_tokens=True
                        ).strip()
                        if plain and not is_repetitive_hallucination(plain):
                            raw_segments.append(
                                TranscriptSegmentDraft(
                                    segment_index=len(raw_segments),
                                    start_ms=reg_abs_start,
                                    end_ms=max(reg_abs_start + 1, reg_abs_end),
                                    original_text=plain,
                                    normalized_text=normalize_transcript_text(plain),
                                    language=lang_tok,
                                    timing_metadata={
                                        "timing_provenance": (
                                            f"window_span_fallback_{win.timing_provenance}"
                                        ),
                                        "window_index": win.window_index,
                                        "window_start_ms": win.start_ms,
                                        "window_end_ms": win.end_ms,
                                        "overlap_prefix_ms": win.overlap_prefix_ms,
                                        "region_offset_ms": reg_off_ms,
                                    },
                                    confidence_metadata={
                                        "window_rms": win.rms_amplitude,
                                        "window_peak": win.peak_amplitude,
                                    },
                                )
                            )
                    if len(raw_segments) >= self._settings.whisper_max_segments_per_source:
                        break

                if len(raw_segments) >= self._settings.whisper_max_segments_per_source:
                    warnings.append(
                        f"Reached maximum transcript segment bound "
                        f"({self._settings.whisper_max_segments_per_source}); output truncated."
                    )
                    had_partial_warning = True
                    break

        dec_stats = self._decoder.last_decode_stats
        warnings.extend(dec_stats.warnings)
        if dec_stats.corrupted_packet_count > 0:
            had_partial_warning = True

        tl_start_ms = dec_stats.stream_start_ms
        effective_dur_ms = max(
            processed_duration_ms,
            tl_start_ms + dec_stats.decoded_duration_ms,
            metadata.duration_ms,
            1,
        )
        final_segments = reconcile_window_segments(
            raw_segments, max_duration_ms=effective_dur_ms
        )

        # Pick most frequent language token across windows (never fabricate confidence score)
        primary_lang = requested_language
        lang_method = "explicit_request" if requested_language else "unavailable"
        if not requested_language and detected_langs:
            from collections import Counter

            primary_lang = Counter(detected_langs).most_common(1)[0][0]
            lang_method = "whisper_decoder_language_token"

        if not final_segments and had_partial_warning:
            status = AudioLifecycleStatus.PARTIALLY_TRANSCRIBED.value
            completeness = "PARTIAL"
        elif not final_segments:
            status = AudioLifecycleStatus.NO_SPEECH_DETECTED.value
            completeness = "NO_SPEECH"
            warnings.append("No recognizable speech segments detected in audio recording.")
        elif had_partial_warning:
            status = AudioLifecycleStatus.PARTIALLY_TRANSCRIBED.value
            completeness = "PARTIAL"
        else:
            status = AudioLifecycleStatus.TRANSCRIBED.value
            completeness = "COMPLETE"

        transcript_text = "\n".join(s.normalized_text for s in final_segments)
        transcript_hash = hashlib.sha256(transcript_text.encode("utf-8")).hexdigest()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return TranscriptionOutput(
            model_id=self._settings.whisper_model_id,
            model_revision=self._settings.whisper_model_revision,
            requested_language=requested_language,
            detected_language=primary_lang,
            language_detection_method=lang_method,
            transcription_config=config_payload,
            transcription_config_hash=config_hash,
            segments=final_segments,
            processed_duration_ms=processed_duration_ms,
            processing_completeness=completeness,
            processing_duration_ms=elapsed_ms,
            transcript_hash=transcript_hash,
            status=status,
            warnings=list(dict.fromkeys(warnings)),
            declared_duration_ms=metadata.duration_ms,
            decoded_duration_ms=dec_stats.decoded_duration_ms,
            decoded_sample_count=dec_stats.decoded_sample_count,
            expected_window_count=max(expected_windows, completed_windows),
            completed_window_count=completed_windows,
            corrupted_packet_count=dec_stats.corrupted_packet_count,
            estimated_lost_ms=dec_stats.estimated_lost_ms,
            silence_window_count=silence_windows,
            timing_provenance=dec_stats.timing_provenance,
            missing_ranges=list(dec_stats.missing_ranges),
            timeline_discontinuities=list(dec_stats.discontinuities),
        )
