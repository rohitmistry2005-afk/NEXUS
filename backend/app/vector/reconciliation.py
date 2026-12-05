"""Cross-store consistency audit and repair between SQLite metadata and local Qdrant vectors."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.source import Source
from backend.app.database.models.structured_data import StructuredTable
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.repositories.lifecycle_repository import LifecycleRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.vector.qdrant_store import QdrantLocalVectorStore

logger = get_logger("vector.reconciliation")


class VectorReconciliationService:
    """Reconciles SQLite VectorReference/SourceIndexState records against local Qdrant."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._state_repo = SourceIndexStateRepository()
        self._vec_repo = VectorReferenceRepository()
        self._visual_repo = VisualAssetRepository()
        self._lifecycle_repo = LifecycleRepository()
        self._lifecycle = LifecycleService()

    def process_outbox_cleanups(self) -> int:
        """Execute pending text & visual vector deletion outbox events idempotently."""
        completed_count = 0
        with self._db.session_scope() as session:
            pending_events = self._lifecycle_repo.list_pending(session, limit=200)
            target_events = [
                e
                for e in pending_events
                if e.event_type
                in (
                    LifecycleEventType.VECTOR_DELETION_REQUESTED.value,
                    LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED.value,
                    LifecycleEventType.VIDEO_VECTOR_DELETION_REQUESTED.value,
                    LifecycleEventType.AUDIO_VECTOR_DELETION_REQUESTED.value,
                )
            ]

        for evt in target_events:
            payload = dict(evt.payload_json or {})
            is_visual = evt.event_type in (
                LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED.value,
                LifecycleEventType.VIDEO_VECTOR_DELETION_REQUESTED.value,
            )
            target_col = str(
                payload.get("collection_name")
                or (
                    self._settings.qdrant_visual_collection_name
                    if is_visual
                    else self._vector_store.collection_name
                )
            )
            point_ids = [str(pid) for pid in (payload.get("point_ids") or []) if pid]
            deleted_source_id = payload.get("deleted_source_id") or evt.source_id
            deleted_kb_id = payload.get("deleted_knowledge_base_id")
            try:
                if point_ids:
                    self._vector_store.delete_points(point_ids, collection_name=target_col)
                if deleted_source_id and payload.get("delete_all_for_source"):
                    self._vector_store.delete_by_source(
                        str(deleted_source_id), collection_name=target_col
                    )
                if deleted_kb_id:
                    self._vector_store.delete_by_knowledge_base(
                        str(deleted_kb_id), collection_name=target_col
                    )
            except Exception as exc:
                with self._db.session_scope() as session:
                    db_evt = self._lifecycle_repo.list_pending(session, limit=200)
                    match = next((item for item in db_evt if item.id == evt.id), None)
                    if match is not None:
                        self._lifecycle_repo.mark_failed(session, match, str(exc))
                continue

            with self._db.session_scope() as session:
                all_pending = self._lifecycle_repo.list_pending(session, limit=200)
                match = next((item for item in all_pending if item.id == evt.id), None)
                if match is not None:
                    self._lifecycle_repo.mark_completed(session, match)
                    if point_ids:
                        if is_visual:
                            self._visual_repo.delete_vector_refs_by_point_ids(
                                session,
                                collection_name=target_col,
                                point_ids=point_ids,
                            )
                        else:
                            self._vec_repo.delete_by_point_ids(
                                session,
                                collection_name=target_col,
                                point_ids=point_ids,
                            )
                    self._lifecycle.record_event(
                        session,
                        source_id=match.source_id,
                        knowledge_base_id=match.knowledge_base_id,
                        content_generation=match.content_generation,
                        event_type=LifecycleEventType.VECTOR_CLEANUP_COMPLETED,
                        payload={
                            "outbox_event_id": match.id,
                            "collection_name": target_col,
                            "point_count": len(point_ids),
                        },
                        status="COMPLETED",
                    )
                    completed_count += 1
        return completed_count

    def reconcile_visual(self, *, dry_run: bool = True) -> dict[str, Any]:
        """Audit (and optionally repair) SQLite VisualVectorReference <-> nexus_visual_v1."""
        visual_col = self._settings.qdrant_visual_collection_name
        qdrant_points = self._vector_store.scroll_all_points(collection_name=visual_col)
        qdrant_ids = {pid for pid, _pl in qdrant_points}

        orphan_qdrant_ids: set[str] = set()
        orphan_sqlite_point_ids: list[str] = []
        missing_in_qdrant_point_ids: list[str] = []
        published_count = 0

        with self._db.session_scope() as session:
            refs = self._visual_repo.list_vector_refs_for_collection(
                session, collection_name=visual_col
            )
            valid_sources = {
                s.id: s
                for s in session.scalars(select(Source)).all()
                if s.status != SourceStatus.DELETING.value
            }
            valid_assets = {
                a.id: a
                for a in session.scalars(select(VisualAsset)).all()
                if a.processing_status not in ("STALE", "DELETING")
            }

            active_published_point_ids: set[str] = set()
            for ref in refs:
                if ref.index_status == "PUBLISHED":
                    published_count += 1
                    src = valid_sources.get(ref.source_id)
                    asset = valid_assets.get(ref.visual_asset_id)
                    if (
                        src is None
                        or asset is None
                        or asset.content_generation != src.content_generation
                        or ref.visual_index_generation != src.content_generation
                    ):
                        orphan_sqlite_point_ids.append(ref.qdrant_point_id)
                        orphan_qdrant_ids.add(ref.qdrant_point_id)
                    elif ref.qdrant_point_id not in qdrant_ids:
                        missing_in_qdrant_point_ids.append(ref.qdrant_point_id)
                    else:
                        active_published_point_ids.add(ref.qdrant_point_id)
                else:
                    orphan_sqlite_point_ids.append(ref.qdrant_point_id)
                    if ref.qdrant_point_id in qdrant_ids:
                        orphan_qdrant_ids.add(ref.qdrant_point_id)

            for pid in qdrant_ids:
                if pid not in active_published_point_ids:
                    orphan_qdrant_ids.add(pid)

            pending_outbox = len(
                [
                    e
                    for e in self._lifecycle_repo.list_pending(session, limit=200)
                    if e.event_type == LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED.value
                ]
            )

        deleted_qdrant = 0
        deleted_sqlite = 0
        if not dry_run:
            if orphan_qdrant_ids:
                deleted_qdrant = self._vector_store.delete_points(
                    sorted(orphan_qdrant_ids), collection_name=visual_col
                )
            to_drop = list(set(orphan_sqlite_point_ids) | set(missing_in_qdrant_point_ids))
            if to_drop:
                with self._db.session_scope() as session:
                    deleted_sqlite = self._visual_repo.delete_vector_refs_by_point_ids(
                        session, collection_name=visual_col, point_ids=to_drop
                    )

        healthy = (
            (
                len(orphan_qdrant_ids) == 0
                and len(orphan_sqlite_point_ids) == 0
                and len(missing_in_qdrant_point_ids) == 0
                and pending_outbox == 0
            )
            if dry_run
            else True
        )

        return {
            "healthy": healthy,
            "dry_run": dry_run,
            "collection_name": visual_col,
            "qdrant_points_scanned": len(qdrant_ids),
            "sqlite_published_refs": published_count,
            "orphan_qdrant_points_detected": len(orphan_qdrant_ids),
            "orphan_sqlite_refs_detected": len(orphan_sqlite_point_ids),
            "missing_in_qdrant_count": len(missing_in_qdrant_point_ids),
            "pending_outbox_deletions": pending_outbox,
            "deleted_qdrant_orphans": deleted_qdrant,
            "deleted_sqlite_orphans": deleted_sqlite,
        }

    def reconcile(self, *, dry_run: bool = True) -> dict[str, Any]:
        """Audit (and optionally repair) consistency between SQLite and Qdrant."""
        collection_name = self._vector_store.collection_name
        processed_outbox = 0
        if not dry_run:
            processed_outbox = self.process_outbox_cleanups()

        qdrant_points = self._vector_store.scroll_all_points()
        qdrant_point_map = dict(qdrant_points)
        qdrant_ids = set(qdrant_point_map.keys())

        orphan_qdrant_ids: set[str] = set()
        orphan_sqlite_ref_ids: list[str] = []
        missing_in_qdrant_point_ids: list[str] = []
        affected_stale_source_ids: set[str] = set()
        published_count = 0

        with self._db.session_scope() as session:
            all_refs = list(
                self._vec_repo.list_by_status(
                    session,
                    ("PUBLISHED", "PENDING", "INVALIDATED", "DELETED", "ORPHANED"),
                )
            )
            refs_for_col = [r for r in all_refs if r.collection_name == collection_name]

            # Valid active sources & their current content_generation
            valid_sources = {
                s.id: s
                for s in session.scalars(select(Source)).all()
                if s.status != SourceStatus.DELETING.value
            }
            valid_chunk_ids = set(session.scalars(select(Chunk.id)).all())

            active_published_point_ids: set[str] = set()
            for ref in refs_for_col:
                if ref.index_status == "PUBLISHED":
                    published_count += 1
                    src = valid_sources.get(ref.source_id)
                    if (
                        src is None
                        or ref.chunk_id not in valid_chunk_ids
                        or ref.content_generation != src.content_generation
                    ):
                        orphan_sqlite_ref_ids.append(ref.qdrant_point_id)
                        orphan_qdrant_ids.add(ref.qdrant_point_id)
                        if src is not None:
                            affected_stale_source_ids.add(src.id)
                    elif ref.qdrant_point_id not in qdrant_ids:
                        missing_in_qdrant_point_ids.append(ref.qdrant_point_id)
                        affected_stale_source_ids.add(ref.source_id)
                    else:
                        active_published_point_ids.add(ref.qdrant_point_id)
                else:
                    # Non-published SQLite references left over from crash/cancellation/deletion
                    orphan_sqlite_ref_ids.append(ref.qdrant_point_id)
                    if ref.qdrant_point_id in qdrant_ids:
                        orphan_qdrant_ids.add(ref.qdrant_point_id)

            # Include active PUBLISHED StructuredTable summary vector points cleanly
            for tbl in session.scalars(select(StructuredTable)).all():
                if (
                    tbl.vector_point_id
                    and tbl.processing_status == "INDEXED"
                    and tbl.source_id in valid_sources
                    and tbl.content_generation == valid_sources[tbl.source_id].content_generation
                    and tbl.vector_point_id in qdrant_ids
                ):
                    active_published_point_ids.add(tbl.vector_point_id)

            # Flag any unmatched Qdrant point not linked to active VectorReference/table
            for pid in qdrant_ids:
                if pid not in active_published_point_ids:
                    orphan_qdrant_ids.add(pid)

            pending_outbox_count = len(
                [
                    e
                    for e in self._lifecycle_repo.list_pending(session, limit=200)
                    if e.event_type == LifecycleEventType.VECTOR_DELETION_REQUESTED.value
                ]
            )

        deleted_qdrant_count = 0
        deleted_sqlite_count = 0
        repaired_states = 0

        if not dry_run:
            if orphan_qdrant_ids:
                deleted_qdrant_count = self._vector_store.delete_points(sorted(orphan_qdrant_ids))

            points_to_drop_in_sqlite = list(
                set(orphan_sqlite_ref_ids) | set(missing_in_qdrant_point_ids)
            )
            with self._db.session_scope() as session:
                if points_to_drop_in_sqlite:
                    deleted_sqlite_count = self._vec_repo.delete_by_point_ids(
                        session,
                        collection_name=collection_name,
                        point_ids=points_to_drop_in_sqlite,
                    )

                now = datetime.now(UTC)
                for src_id in affected_stale_source_ids:
                    for state in self._state_repo.list_by_source(session, src_id):
                        if state.index_status == "READY":
                            state.index_status = "STALE"
                            state.pending_content_generation = None
                            state.updated_at = now
                            repaired_states += 1

                # Repair SourceIndexState rows stuck in INDEXING or whose active count mismatches
                for state in list(session.scalars(select(self._state_repo_model())).all()):
                    if state.index_status == "INDEXING":
                        state.index_status = (
                            "STALE" if state.active_content_generation > 0 else "FAILED"
                        )
                        state.pending_content_generation = None
                        state.last_error = (
                            "Cleared interrupted INDEXING state during reconciliation."
                        )
                        state.updated_at = now
                        repaired_states += 1
                    elif state.index_status == "READY":
                        live_cnt = len(
                            self._vec_repo.list_for_source(
                                session,
                                state.source_id,
                                content_generation=state.active_content_generation,
                                statuses=("PUBLISHED",),
                            )
                        )
                        if live_cnt == 0 and state.active_content_generation > 0:
                            state.index_status = "STALE"
                            state.last_indexed_chunk_count = 0
                            state.updated_at = now
                            repaired_states += 1

        visual_report = self.reconcile_visual(dry_run=dry_run)
        text_healthy = (
            (
                len(orphan_qdrant_ids) == 0
                and len(orphan_sqlite_ref_ids) == 0
                and len(missing_in_qdrant_point_ids) == 0
                and pending_outbox_count == 0
            )
            if dry_run
            else True
        )
        healthy = bool(text_healthy and visual_report["healthy"])

        return {
            "healthy": healthy,
            "dry_run": dry_run,
            "collection_name": collection_name,
            "qdrant_points_scanned": len(qdrant_ids),
            "sqlite_published_refs": published_count,
            "orphan_qdrant_points_detected": len(orphan_qdrant_ids),
            "orphan_sqlite_refs_detected": len(orphan_sqlite_ref_ids),
            "missing_in_qdrant_count": len(missing_in_qdrant_point_ids),
            "pending_outbox_deletions": pending_outbox_count,
            "processed_outbox_events": processed_outbox,
            "deleted_qdrant_orphans": deleted_qdrant_count,
            "deleted_sqlite_orphans": deleted_sqlite_count,
            "repaired_index_states": repaired_states,
            "visual_consistency": visual_report,
            "repair_plan": {
                "planned_qdrant_deletions": len(orphan_qdrant_ids),
                "planned_sqlite_deletions": len(
                    set(orphan_sqlite_ref_ids) | set(missing_in_qdrant_point_ids)
                ),
                "planned_state_repairs": len(affected_stale_source_ids),
                "planned_outbox_cleanups": pending_outbox_count,
                "planned_visual_qdrant_deletions": visual_report["orphan_qdrant_points_detected"],
                "planned_visual_sqlite_deletions": visual_report["orphan_sqlite_refs_detected"],
            },
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }

    def _state_repo_model(self):
        from backend.app.database.models.embedding_model import SourceIndexState

        return SourceIndexState
