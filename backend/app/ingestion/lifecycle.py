"""Ingestion lifecycle event contracts and persistent outbox coordinator."""

from __future__ import annotations

import hashlib
import json
import uuid
from enum import StrEnum
from typing import Any

from sqlalchemy.orm import Session

from backend.app.database.models.lifecycle_event import LifecycleEvent
from backend.app.database.repositories.lifecycle_repository import LifecycleRepository

# Fixed UUIDv5 namespace for deterministic generation-aware chunk identities
NEXUS_CHUNK_ID_NAMESPACE = uuid.UUID("7a4a3f28-8b2d-4c8d-9d6a-2b5c6e1f9042")


class LifecycleEventType(StrEnum):
    CONTENT_GENERATION_COMMITTED = "CONTENT_GENERATION_COMMITTED"
    SOURCE_REPROCESSED = "SOURCE_REPROCESSED"
    SOURCE_INVALIDATED = "SOURCE_INVALIDATED"
    SOURCE_DELETION_REQUESTED = "SOURCE_DELETION_REQUESTED"
    SOURCE_DELETION_COMPLETED = "SOURCE_DELETION_COMPLETED"
    SOURCE_PROCESSING_FAILED = "SOURCE_PROCESSING_FAILED"
    SOURCE_PROCESSING_CANCELLED = "SOURCE_PROCESSING_CANCELLED"
    # Phase 4 synchronization events
    INDEX_CREATION_REQUESTED = "INDEX_CREATION_REQUESTED"
    INDEX_PUBLISHED = "INDEX_PUBLISHED"
    INDEX_INVALIDATED = "INDEX_INVALIDATED"
    VECTOR_DELETION_REQUESTED = "VECTOR_DELETION_REQUESTED"
    VECTOR_CLEANUP_COMPLETED = "VECTOR_CLEANUP_COMPLETED"
    # Phase 6 visual and OCR lifecycle events
    OCR_COMPLETED = "OCR_COMPLETED"
    VISUAL_INDEX_PUBLISHED = "VISUAL_INDEX_PUBLISHED"
    VISUAL_VECTOR_DELETION_REQUESTED = "VISUAL_VECTOR_DELETION_REQUESTED"
    # Phase 7 structured data & table intelligence events
    STRUCTURED_EXTRACTION_COMPLETED = "STRUCTURED_EXTRACTION_COMPLETED"
    STRUCTURED_INDEX_PUBLISHED = "STRUCTURED_INDEX_PUBLISHED"
    STRUCTURED_VECTOR_DELETION_REQUESTED = "STRUCTURED_VECTOR_DELETION_REQUESTED"
    # Phase 8 audio intelligence & Whisper transcript events
    AUDIO_TRANSCRIPTION_COMPLETED = "AUDIO_TRANSCRIPTION_COMPLETED"
    AUDIO_VECTOR_DELETION_REQUESTED = "AUDIO_VECTOR_DELETION_REQUESTED"
    # Phase 9 video intelligence events
    VIDEO_PROCESSING_COMPLETED = "VIDEO_PROCESSING_COMPLETED"
    VIDEO_VECTOR_DELETION_REQUESTED = "VIDEO_VECTOR_DELETION_REQUESTED"
    # Phase 10 lexical index lifecycle events
    LEXICAL_INDEX_PUBLISHED = "LEXICAL_INDEX_PUBLISHED"
    LEXICAL_DELETION_REQUESTED = "LEXICAL_DELETION_REQUESTED"
    LEXICAL_CLEANUP_COMPLETED = "LEXICAL_CLEANUP_COMPLETED"
    # Phase 12 knowledge graph lifecycle events
    KG_INDEX_PUBLISHED = "KG_INDEX_PUBLISHED"
    KG_CLEANUP_COMPLETED = "KG_CLEANUP_COMPLETED"


def deterministic_chunk_id(
    *,
    source_id: str,
    content_generation: int,
    sequence_index: int,
    content_hash: str,
) -> str:
    """Derive a deterministic UUIDv5 chunk identity bound to source, generation, order, and hash."""
    key = f"{source_id}:{content_generation}:{sequence_index}:{content_hash}"
    return str(uuid.uuid5(NEXUS_CHUNK_ID_NAMESPACE, key))


def compute_chunking_config_hash(
    *,
    target_tokens: int,
    overlap_tokens: int,
    strategy: str,
    chunking_version: str,
    tokenizer_identifier: str,
    tokenizer_revision: str,
    tokenizer_checksum: str,
) -> str:
    payload = {
        "target_tokens": target_tokens,
        "overlap_tokens": overlap_tokens,
        "strategy": strategy,
        "chunking_version": chunking_version,
        "tokenizer_identifier": tokenizer_identifier,
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_checksum": tokenizer_checksum,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LifecycleService:
    """Records persistent SQLite outbox events inside the caller's transaction."""

    def __init__(self, repo: LifecycleRepository | None = None) -> None:
        self._repo = repo or LifecycleRepository()

    def record_event(
        self,
        session: Session,
        *,
        source_id: str | None,
        knowledge_base_id: str,
        content_generation: int,
        event_type: LifecycleEventType,
        payload: dict[str, Any] | None = None,
        status: str = "PENDING",
    ) -> LifecycleEvent:
        return self._repo.create(
            session,
            source_id=source_id,
            knowledge_base_id=knowledge_base_id,
            content_generation=content_generation,
            event_type=event_type.value,
            payload_json=payload or {},
            status=status,
        )
