"""Read-only inspection service for extracted ContentUnits, Chunks, and bounded previews."""

from __future__ import annotations

from typing import Any

from backend.app.core.exceptions import EntityNotFoundError
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager


class ContentService:
    """Provides paginated inspection of extracted ContentUnits, Chunks, and bounded previews."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        source_repo: SourceRepository | None = None,
        content_repo: ContentRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
    ) -> None:
        self._db = db
        self._source_repo = source_repo or SourceRepository()
        self._content_repo = content_repo or ContentRepository()
        self._chunk_repo = chunk_repo or ChunkRepository()

    def list_content_units(
        self,
        *,
        source_id: str,
        offset: int = 0,
        limit: int = 50,
        unit_type: str | None = None,
    ) -> tuple[list[ContentUnit], int]:
        with self._db.session_scope() as session:
            if self._source_repo.get_by_id(session, source_id) is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            return self._content_repo.list_by_source(
                session, source_id=source_id, offset=offset, limit=limit, unit_type=unit_type
            )

    def get_content_unit(self, unit_id: str) -> ContentUnit:
        with self._db.session_scope() as session:
            unit = self._content_repo.get_by_id(session, unit_id)
            if unit is None:
                raise EntityNotFoundError(
                    f"ContentUnit '{unit_id}' not found.",
                    details={"content_unit_id": unit_id},
                )
            return unit

    def list_chunks(
        self,
        *,
        source_id: str,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            if self._source_repo.get_by_id(session, source_id) is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            items, total = self._chunk_repo.list_by_source(
                session, source_id=source_id, offset=offset, limit=limit
            )
            return [self._serialize_chunk(c) for c in items], total

    def get_chunk(self, chunk_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            chunk = self._chunk_repo.get_by_id(session, chunk_id)
            if chunk is None:
                raise EntityNotFoundError(
                    f"Chunk '{chunk_id}' not found.",
                    details={"chunk_id": chunk_id},
                )
            return self._serialize_chunk(chunk)

    def get_source_preview(self, *, source_id: str, max_chars: int = 2000) -> dict[str, Any]:
        bounded_max = max(100, min(8000, max_chars))
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            units, _ = self._content_repo.list_by_source(
                session, source_id=source_id, offset=0, limit=50
            )
            parts: list[str] = []
            current_len = 0
            truncated = False
            for unit in units:
                text = unit.normalized_text
                if not text:
                    continue
                sep = "\n\n" if parts else ""
                if current_len + len(sep) + len(text) > bounded_max:
                    remaining = max(0, bounded_max - current_len - len(sep))
                    if remaining > 0:
                        parts.append(sep + text[:remaining])
                    truncated = True
                    break
                parts.append(sep + text)
                current_len += len(sep) + len(text)

            preview = "".join(parts)
            return {
                "source_id": source.id,
                "status": source.status,
                "preview_text": preview,
                "returned_chars": len(preview),
                "total_extracted_bytes": source.extracted_text_bytes,
                "truncated": (
                    truncated
                    or len(preview.encode("utf-8")) < source.extracted_text_bytes
                ),
            }

    @staticmethod
    def _serialize_chunk(chunk: Chunk) -> dict[str, Any]:
        sorted_links = sorted(chunk.unit_links, key=lambda lnk: lnk.position_order)
        return {
            "id": chunk.id,
            "source_id": chunk.source_id,
            "knowledge_base_id": chunk.knowledge_base_id,
            "primary_content_unit_id": chunk.primary_content_unit_id,
            "contributing_content_unit_ids": [lnk.content_unit_id for lnk in sorted_links],
            "sequence_index": chunk.sequence_index,
            "text": chunk.text,
            "token_count": chunk.token_count,
            "tokenizer_identifier": chunk.tokenizer_identifier,
            "tokenizer_version": chunk.tokenizer_version,
            "tokenizer_checksum": chunk.tokenizer_checksum,
            "content_generation": chunk.content_generation,
            "chunking_strategy": chunk.chunking_strategy,
            "chunking_version": chunk.chunking_version,
            "normalized_start_offset": chunk.normalized_start_offset,
            "normalized_end_offset": chunk.normalized_end_offset,
            "content_hash": chunk.content_hash,
            "page_number": chunk.page_number,
            "heading_path_json": chunk.heading_path_json,
            "metadata_json": chunk.metadata_json,
            "created_at": chunk.created_at,
        }
