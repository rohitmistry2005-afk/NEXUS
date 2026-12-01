"""Single-owner persistent Qdrant local file store (no external server or Docker)."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import ResourceLimitError, UnsafeStoragePathError, VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.core.security import is_symlink_or_reparse_point

logger = get_logger("vector.qdrant_store")

NEXUS_VECTOR_POINT_NAMESPACE = uuid.UUID("c1b9e6c2-5b8d-4908-8f85-7b309e4e2a10")


def deterministic_qdrant_point_id(
    model_version: str,
    source_id: str,
    content_generation: int,
    chunk_id: str,
) -> str:
    """Derive deterministic UUIDv5 Qdrant point ID for idempotent retries."""
    seed = f"{model_version}:{source_id}:{content_generation}:{chunk_id}"
    return str(uuid.uuid5(NEXUS_VECTOR_POINT_NAMESPACE, seed))


@dataclass(frozen=True)
class VectorSearchHit:
    """Raw similarity hit returned by Qdrant local collection query."""

    point_id: str
    score: float
    payload: dict[str, Any]


class QdrantLocalVectorStore:
    """Thread-safe local Qdrant persistence wrapper for NEXUS vector collections."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._client: Any = None
        self._collection_verified: bool = False

    @property
    def collection_name(self) -> str:
        return self._settings.qdrant_collection_name

    @property
    def vectors_dir(self) -> Path:
        return self._settings.resolved_vectors_dir

    def _validate_vectors_path(self) -> Path:
        root = self._settings.project_root.resolve()
        path = self._settings.resolved_vectors_dir.resolve()
        if not self._settings.allow_external_storage_roots and not path.is_relative_to(root):
            raise UnsafeStoragePathError("Vector storage directory escapes approved NEXUS root.")
        if path.exists() and is_symlink_or_reparse_point(path):
            raise UnsafeStoragePathError(
                "Vector storage directory cannot be a symlink or reparse point."
            )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _get_client(self):
        with self._lock:
            if self._client is None:
                from qdrant_client import QdrantClient

                path = self._validate_vectors_path()
                self._client = QdrantClient(path=str(path))
            return self._client

    def ensure_collection(self) -> None:
        """Create collection if absent and validate existing vector dimension & distance metric."""
        with self._lock:
            client = self._get_client()
            if self._collection_verified:
                return

            from qdrant_client import models

            expected_dim = self._settings.embedding_dimension
            if not client.collection_exists(self.collection_name):
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=expected_dim,
                        distance=models.Distance.COSINE,
                    ),
                )
            else:
                info = client.get_collection(self.collection_name)
                vectors_cfg = info.config.params.vectors
                actual_size = getattr(vectors_cfg, "size", None)
                actual_dist = getattr(vectors_cfg, "distance", None)
                if actual_size != expected_dim or actual_dist != models.Distance.COSINE:
                    raise VectorStoreError(
                        "Existing Qdrant collection schema mismatches configured model.",
                        details={
                            "collection_name": self.collection_name,
                            "expected_size": expected_dim,
                            "actual_size": actual_size,
                            "actual_distance": str(actual_dist),
                        },
                    )
            self._collection_verified = True

    def count_points(self) -> int:
        with self._lock:
            self.ensure_collection()
            client = self._get_client()
            res = client.count(collection_name=self.collection_name, exact=True)
            return int(getattr(res, "count", 0))

    def upsert_points(self, points: list[dict[str, Any]], *, batch_size: int = 128) -> int:
        """Upsert validated vectors and payloads into persistent local Qdrant."""
        if not points:
            return 0
        with self._lock:
            self.ensure_collection()
            client = self._get_client()

            from qdrant_client import models

            # Enforce vector count policy ceiling safely before adding new points
            current_count = self.count_points()
            incoming_ids = [str(p["id"]) for p in points]
            existing_hits = client.retrieve(
                collection_name=self.collection_name,
                ids=incoming_ids,
                with_payload=False,
                with_vectors=False,
            )
            net_new = len(incoming_ids) - len(existing_hits)
            projected = current_count + max(0, net_new)
            if projected > self._settings.qdrant_max_vectors_policy:
                raise ResourceLimitError(
                    "Vector store policy limit exceeded.",
                    details={
                        "current_vectors": current_count,
                        "net_new": net_new,
                        "max_vectors_policy": self._settings.qdrant_max_vectors_policy,
                    },
                )

            upserted = 0
            for start in range(0, len(points), batch_size):
                batch = points[start : start + batch_size]
                structs = [
                    models.PointStruct(
                        id=str(item["id"]),
                        vector=list(item["vector"]),
                        payload=dict(item.get("payload") or {}),
                    )
                    for item in batch
                ]
                client.upsert(
                    collection_name=self.collection_name,
                    points=structs,
                    wait=True,
                )
                upserted += len(structs)
            return upserted

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int = 20,
        offset: int = 0,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[VectorSearchHit]:
        """Search cosine similarity hits with optional Qdrant metadata pre-filtering."""
        with self._lock:
            self.ensure_collection()
            client = self._get_client()

            from qdrant_client import models

            must_conditions: list[models.FieldCondition] = []
            if knowledge_base_id:
                must_conditions.append(
                    models.FieldCondition(
                        key="knowledge_base_id",
                        match=models.MatchValue(value=knowledge_base_id),
                    )
                )
            if source_ids:
                if len(source_ids) == 1:
                    must_conditions.append(
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=source_ids[0]),
                        )
                    )
                else:
                    must_conditions.append(
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchAny(any=source_ids),
                        )
                    )
            if file_types:
                norm_exts = [ext.lower().lstrip(".") for ext in file_types if ext]
                if len(norm_exts) == 1:
                    must_conditions.append(
                        models.FieldCondition(
                            key="file_type",
                            match=models.MatchValue(value=norm_exts[0]),
                        )
                    )
                elif norm_exts:
                    must_conditions.append(
                        models.FieldCondition(
                            key="file_type",
                            match=models.MatchAny(any=norm_exts),
                        )
                    )

            query_filter = models.Filter(must=must_conditions) if must_conditions else None
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                offset=offset if offset > 0 else None,
                with_payload=True,
                score_threshold=min_score,
            )
            hits: list[VectorSearchHit] = []
            for pt in getattr(response, "points", []) or []:
                hits.append(
                    VectorSearchHit(
                        point_id=str(pt.id),
                        score=float(pt.score),
                        payload=dict(pt.payload or {}),
                    )
                )
            return hits

    def delete_points(self, point_ids: list[str], *, batch_size: int = 256) -> int:
        if not point_ids:
            return 0
        with self._lock:
            self.ensure_collection()
            client = self._get_client()

            from qdrant_client import models

            for start in range(0, len(point_ids), batch_size):
                batch = [str(pid) for pid in point_ids[start : start + batch_size]]
                client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=batch),
                    wait=True,
                )
            return len(point_ids)

    def delete_by_source(self, source_id: str) -> None:
        with self._lock:
            self.ensure_collection()
            client = self._get_client()

            from qdrant_client import models

            client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source_id",
                                match=models.MatchValue(value=source_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )

    def delete_by_knowledge_base(self, knowledge_base_id: str) -> None:
        with self._lock:
            self.ensure_collection()
            client = self._get_client()

            from qdrant_client import models

            client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="knowledge_base_id",
                                match=models.MatchValue(value=knowledge_base_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )

    def scroll_all_points(self, *, page_size: int = 500) -> list[tuple[str, dict[str, Any]]]:
        """Return (point_id, payload) pairs for reconciliation/consistency audits."""
        with self._lock:
            self.ensure_collection()
            client = self._get_client()
            collected: list[tuple[str, dict[str, Any]]] = []
            offset: Any = None
            while True:
                records, next_offset = client.scroll(
                    collection_name=self.collection_name,
                    limit=page_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for rec in records:
                    collected.append((str(rec.id), dict(rec.payload or {})))
                if next_offset is None or not records:
                    break
                offset = next_offset
            return collected

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            self.ensure_collection()
            client = self._get_client()
            info = client.get_collection(self.collection_name)
            count = self.count_points()
            vectors_path = self._settings.resolved_vectors_dir
            disk_bytes = 0
            if vectors_path.exists():
                for fp in vectors_path.rglob("*"):
                    if fp.is_file():
                        disk_bytes += fp.stat().st_size
            vectors_cfg = info.config.params.vectors
            return {
                "collection_name": self.collection_name,
                "storage_path": str(vectors_path),
                "points_count": count,
                "status": str(info.status.value if hasattr(info.status, "value") else info.status),
                "vector_dimension": getattr(
                    vectors_cfg, "size", self._settings.embedding_dimension
                ),
                "distance_metric": str(
                    getattr(getattr(vectors_cfg, "distance", None), "value", "Cosine")
                ),
                "max_vectors_policy": self._settings.qdrant_max_vectors_policy,
                "disk_size_bytes": disk_bytes,
                "disk_size_mb": round(disk_bytes / (1024 * 1024), 4),
            }

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception as exc:
                    logger.warning(
                        "Error closing local Qdrant client",
                        extra={"extra_fields": {"error": str(exc)}},
                    )
                finally:
                    self._client = None
                    self._collection_verified = False
