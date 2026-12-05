"""Privacy and external data transmission authorization gate for NEXUS generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ExternalAudioNotAuthorizedError,
    ExternalGenerationNotAuthorizedError,
    ExternalStructuredNotAuthorizedError,
    ExternalVideoNotAuthorizedError,
    ExternalVisualNotAuthorizedError,
)

_SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z_-]{20,}|Bearer\s+[A-Za-z0-9._-]+)")


class TransmissionStatus(StrEnum):
    NOT_AUTHORIZED = "NOT_AUTHORIZED"
    AUTHORIZED_NOT_ATTEMPTED = "AUTHORIZED_NOT_ATTEMPTED"
    ATTEMPTED = "ATTEMPTED"
    PROVIDER_RESPONSE_RECEIVED = "PROVIDER_RESPONSE_RECEIVED"
    TRANSMISSION_UNKNOWN = "TRANSMISSION_UNKNOWN"
    FAILED_BEFORE_TRANSMISSION = "FAILED_BEFORE_TRANSMISSION"


def sanitize_secret_text(text: str | None) -> str:
    """Mask any accidental API-key-like or Bearer patterns in logs or errors."""
    if not text:
        return ""
    return _SECRET_PATTERN.sub("[REDACTED_SECRET]", text)


@dataclass(frozen=True)
class PrivacyDecision:
    """Audit record describing whether external transmission was permitted."""

    external_transmission_authorized: bool
    provider: str
    transmitted_fields: list[str] = field(default_factory=list)
    reason: str = ""
    policy_note: str = (
        "External provider processing and retention follow the third-party provider's "
        "configured API terms."
    )
    external_visual_authorized: bool = False
    external_image_payload_bytes: int = 0


class PrivacyGate:
    """Enforces explicit opt-in consent and data minimization before external LLM calls."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def evaluate_external_request(
        self,
        *,
        requested_provider: str,
        request_allows_external: bool,
        evidences_count: int,
        history_turns_count: int,
    ) -> PrivacyDecision:
        """Authorize local mode silently, or enforce 3-factor consent for external providers."""
        norm_provider = (requested_provider or "local").strip().lower()
        if norm_provider == "local":
            return PrivacyDecision(
                external_transmission_authorized=False,
                provider="local",
                transmitted_fields=[],
                reason="Local extractive generation does not transmit data externally.",
            )

        if not self._settings.allow_external_generation:
            raise ExternalGenerationNotAuthorizedError(
                "External generation is disabled by NEXUS_ALLOW_EXTERNAL_GENERATION=false.",
                details={"provider": norm_provider, "config_enabled": False},
            )

        if not request_allows_external:
            raise ExternalGenerationNotAuthorizedError(
                (
                    "External generation requires explicit allow_external_generation=true "
                    "on request."
                ),
                details={"provider": norm_provider, "request_authorized": False},
            )

        return PrivacyDecision(
            external_transmission_authorized=True,
            provider=norm_provider,
            transmitted_fields=[
                "system_instructions",
                "user_question",
                f"bounded_conversation_turns({history_turns_count})",
                f"selected_evidence_text({evidences_count})",
            ],
            reason="Explicit configuration and per-request external transmission authorized.",
        )

    def evaluate_external_visual_request(
        self,
        *,
        requested_provider: str,
        request_allows_external: bool,
        request_allows_external_visual: bool,
        visual_evidences_count: int = 0,
        total_image_payload_bytes: int = 0,
    ) -> bool:
        """Enforce separate global + per-request opt-in before transmitting any image externally."""
        norm_provider = (requested_provider or "local").strip().lower()
        if norm_provider == "local":
            return False

        wants_visual = bool(request_allows_external_visual)
        if wants_visual:
            if not self._settings.allow_external_generation or not request_allows_external:
                raise ExternalVisualNotAuthorizedError(
                    "External visual generation requires external generation opt-in as well.",
                    details={
                        "provider": norm_provider,
                        "allow_external_generation": self._settings.allow_external_generation,
                        "request_allows_external": request_allows_external,
                    },
                )
            if not self._settings.allow_external_visual_generation:
                raise ExternalVisualNotAuthorizedError(
                    "External visual transmission is disabled by "
                    "NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION=false.",
                    details={"provider": norm_provider, "config_visual_enabled": False},
                )
            if total_image_payload_bytes > self._settings.multimodal_external_max_payload_bytes:
                raise ExternalVisualNotAuthorizedError(
                    "External image payload size exceeds configured privacy ceiling.",
                    details={
                        "total_image_payload_bytes": total_image_payload_bytes,
                        "max_payload_bytes": self._settings.multimodal_external_max_payload_bytes,
                    },
                )
            return True

        return False

    def evaluate_external_structured_request(
        self,
        *,
        requested_provider: str,
        request_allows_external: bool,
        request_allows_external_structured: bool,
        structured_payload_bytes: int = 0,
    ) -> bool:
        """Enforce separate opt-in and payload cap before sending table results externally."""
        norm_provider = (requested_provider or "local").strip().lower()
        if norm_provider == "local":
            return False

        if not bool(request_allows_external_structured):
            return False

        if not self._settings.allow_external_generation or not request_allows_external:
            raise ExternalStructuredNotAuthorizedError(
                "External structured generation requires external generation opt-in as well.",
                details={
                    "provider": norm_provider,
                    "allow_external_generation": self._settings.allow_external_generation,
                    "request_allows_external": request_allows_external,
                },
            )
        if not self._settings.allow_external_structured_generation:
            raise ExternalStructuredNotAuthorizedError(
                "External structured transmission is disabled by "
                "NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION=false.",
                details={"provider": norm_provider, "config_structured_enabled": False},
            )
        if structured_payload_bytes > self._settings.structured_external_max_payload_bytes:
            raise ExternalStructuredNotAuthorizedError(
                "External structured payload exceeds configured privacy byte ceiling.",
                details={
                    "structured_payload_bytes": structured_payload_bytes,
                    "max_payload_bytes": self._settings.structured_external_max_payload_bytes,
                },
            )
        return True

    def evaluate_external_audio_transcript_request(
        self,
        *,
        requested_provider: str,
        request_allows_external: bool,
        request_allows_external_audio_transcript: bool,
        request_allows_raw_audio: bool = False,
        audio_payload_bytes: int = 0,
    ) -> bool:
        """Enforce privacy policy preventing unapproved external transcript/raw-audio egress."""
        norm_provider = (requested_provider or "local").strip().lower()
        if norm_provider == "local":
            return False
        if request_allows_raw_audio or self._settings.allow_external_raw_audio:
            raise ExternalAudioNotAuthorizedError(
                "External transmission of raw audio binaries is strictly prohibited.",
                details={"provider": norm_provider, "raw_audio_blocked": True},
            )
        if not (request_allows_external and self._settings.allow_external_generation):
            raise ExternalAudioNotAuthorizedError(
                "External generation authorization is required before transmitting audio "
                "transcript excerpts.",
                details={"provider": norm_provider},
            )
        if not request_allows_external_audio_transcript:
            raise ExternalAudioNotAuthorizedError(
                "Per-request audio transcript transmission consent is required "
                "(allow_external_audio_transcript_generation=true).",
                details={"provider": norm_provider, "per_request_audio_opt_in": False},
            )
        if not self._settings.allow_external_audio_transcript_generation:
            raise ExternalAudioNotAuthorizedError(
                "External audio transcript transmission is disabled by "
                "NEXUS_ALLOW_EXTERNAL_AUDIO_TRANSCRIPT_GENERATION=false.",
                details={"provider": norm_provider, "config_audio_transcript_enabled": False},
            )
        if audio_payload_bytes > self._settings.audio_external_max_payload_bytes:
            raise ExternalAudioNotAuthorizedError(
                "External audio transcript payload exceeds configured privacy byte ceiling.",
                details={
                    "audio_payload_bytes": audio_payload_bytes,
                    "max_payload_bytes": self._settings.audio_external_max_payload_bytes,
                },
            )
        return True

    def minimize_evidence_for_external(
        self, evidences: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Strip local filesystem paths, binaries, and DB metadata before outbound calls."""
        minimized: list[dict[str, Any]] = []
        for ev in evidences:
            minimized.append(
                {
                    "evidence_id": ev["evidence_id"],
                    "document_name": ev.get("source_filename", "document"),
                    "page_number": ev.get("page_number"),
                    "heading_path": ev.get("heading_path") or [],
                    "text": ev["text"],
                }
            )
        return minimized

    def minimize_audio_evidence_for_external(
        self, audio_evidences: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Strip filesystem paths, internal asset paths, and raw audio bytes from audio excerpts."""
        minimized: list[dict[str, Any]] = []
        for ev in audio_evidences:
            minimized.append(
                {
                    "evidence_id": ev["evidence_id"],
                    "source_filename": ev.get("source_filename", "audio"),
                    "modality": "audio_transcript",
                    "display_range": ev.get("display_range"),
                    "start_ms": ev.get("start_ms"),
                    "end_ms": ev.get("end_ms"),
                    "language": ev.get("language"),
                    "text": ev.get("text", ""),
                }
            )
        return minimized

    def evaluate_external_video_request(
        self,
        *,
        requested_provider: str,
        request_allows_external: bool,
        request_allows_external_video: bool,
        request_allows_raw_video: bool = False,
        video_text_payload_bytes: int = 0,
        video_frame_payload_bytes: int = 0,
        existing_visual_payload_bytes: int = 0,
        video_frame_count: int = 0,
        existing_visual_count: int = 0,
    ) -> bool:
        """Enforce strict opt-in & raw-video block before sending video derivatives/excerpts."""
        norm_provider = (requested_provider or "local").strip().lower()
        if norm_provider == "local":
            return False
        if request_allows_raw_video or self._settings.allow_external_raw_video:
            raise ExternalVideoNotAuthorizedError(
                "External transmission of raw video or raw audio binaries is strictly prohibited.",
                details={"provider": norm_provider, "raw_video_blocked": True},
            )
        if not (request_allows_external and self._settings.allow_external_generation):
            raise ExternalVideoNotAuthorizedError(
                "External generation authorization is required before transmitting video "
                "derivatives or transcript/OCR excerpts.",
                details={"provider": norm_provider},
            )
        if not request_allows_external_video:
            raise ExternalVideoNotAuthorizedError(
                "Per-request video transmission consent is required "
                "(allow_external_video_generation=true).",
                details={"provider": norm_provider, "per_request_video_opt_in": False},
            )
        if not self._settings.allow_external_video_generation:
            raise ExternalVideoNotAuthorizedError(
                "External video transmission is disabled by "
                "NEXUS_ALLOW_EXTERNAL_VIDEO_GENERATION=false.",
                details={"provider": norm_provider, "config_video_enabled": False},
            )
        if video_text_payload_bytes > self._settings.video_external_max_payload_bytes:
            raise ExternalVideoNotAuthorizedError(
                "External video speech/OCR payload exceeds configured privacy byte ceiling.",
                details={
                    "video_text_payload_bytes": video_text_payload_bytes,
                    "max_payload_bytes": self._settings.video_external_max_payload_bytes,
                },
            )
        total_img_bytes = int(existing_visual_payload_bytes) + int(video_frame_payload_bytes)
        if total_img_bytes > self._settings.multimodal_external_max_payload_bytes:
            raise ExternalVideoNotAuthorizedError(
                "Combined outbound visual & video frame payload exceeds image privacy byte cap.",
                details={
                    "total_image_bytes": total_img_bytes,
                    "max_payload_bytes": self._settings.multimodal_external_max_payload_bytes,
                },
            )
        total_imgs = int(existing_visual_count) + int(video_frame_count)
        if total_imgs > self._settings.multimodal_hard_max_visual_evidence:
            raise ExternalVideoNotAuthorizedError(
                "Combined outbound image & video frame count exceeds hard visual limit.",
                details={
                    "total_image_count": total_imgs,
                    "hard_max": self._settings.multimodal_hard_max_visual_evidence,
                },
            )
        return True
