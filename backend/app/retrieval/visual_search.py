"""CLIP cross-modal text-to-image and image-to-image visual retrieval with SQLite hydration."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EntityNotFoundError,
    RetrievalScopeError,
    ValidationError,
    VisualModelUnavailableError,
)
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ml.model_download import verify_local_visual_model
from backend.app.retrieval.evidence_contracts import RetrievedVisualEvidence
from backend.app.vector.qdrant_store import QdrantLocalVectorStore, VectorSearchHit
from backend.app.vision.clip_encoder import ClipEncoder
from backend.app.vision.image_preprocessor import ImagePreprocessor
from backend.app.vision.image_validator import ImageValidator


class VisualRetriever:
    """Queries nexus_visual_v1 via CLIP and hydrates generation-valid VisualAssets from SQLite."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        clip_encoder: ClipEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._encoder = clip_encoder
        self._vector_store = vector_store
        self._visual_repo = VisualAssetRepository()
        self._ocr_repo = OCRResultRepository()

    def _validate_scope(
        self,
        *,
        knowledge_base_id: str | None,
        source_ids: list[str] | None,
        require_kb_scope: bool,
    ) -> set[str] | None:
        if require_kb_scope and not knowledge_base_id:
            raise RetrievalScopeError(
                "knowledge_base_id is required for scoped visual retrieval.",
                details={"require_kb_scope": True},
            )
        clean_source_ids = [s for s in (source_ids or []) if s]
        with self._db.session_scope() as session:
            if knowledge_base_id is not None:
                kb = session.get(KnowledgeBase, knowledge_base_id)
                if kb is None:
                    raise EntityNotFoundError(
                        f"Knowledge base '{knowledge_base_id}' not found.",
                        details={"knowledge_base_id": knowledge_base_id},
                    )
            if clean_source_ids:
                rows = list(
                    session.scalars(select(Source).where(Source.id.in_(clean_source_ids))).all()
                )
                row_map = {r.id: r for r in rows}
                missing = [sid for sid in clean_source_ids if sid not in row_map]
                if missing:
                    raise RetrievalScopeError(
                        "One or more source_ids do not exist.",
                        details={"missing_source_ids": missing},
                    )
                if knowledge_base_id is not None:
                    foreign = [r.id for r in rows if r.knowledge_base_id != knowledge_base_id]
                    if foreign:
                        raise RetrievalScopeError(
                            "source_ids contain sources outside the selected knowledge base.",
                            details={
                                "knowledge_base_id": knowledge_base_id,
                                "foreign_source_ids": foreign,
                            },
                        )
                return set(clean_source_ids)
        return None

    def _hydrate_hits(
        self,
        raw_hits: list[VectorSearchHit],
        *,
        required_kb_id: str | None,
        allowed_source_ids: set[str] | None,
        asset_types: list[str] | None,
    ) -> tuple[list[dict[str, Any]], int]:
        if not raw_hits:
            return [], 0

        visual_col = self._settings.qdrant_visual_collection_name
        preprocessor = ImagePreprocessor(self._settings)
        verified: list[dict[str, Any]] = []
        filtered = 0
        allowed_at_set = {a.strip() for a in asset_types if a.strip()} if asset_types else None

        with self._db.session_scope() as session:
            for hit in raw_hits:
                ref = self._visual_repo.get_published_ref_for_point(
                    session,
                    qdrant_point_id=hit.point_id,
                    collection_name=visual_col,
                )
                if ref is None:
                    filtered += 1
                    continue
                if required_kb_id and ref.knowledge_base_id != required_kb_id:
                    filtered += 1
                    continue
                if allowed_source_ids is not None and ref.source_id not in allowed_source_ids:
                    filtered += 1
                    continue

                asset = session.get(VisualAsset, ref.visual_asset_id)
                source = session.get(Source, ref.source_id)
                if (
                    asset is None
                    or source is None
                    or source.status == SourceStatus.DELETING.value
                    or asset.processing_status in ("STALE", "DELETING")
                    or asset.content_generation != source.content_generation
                    or ref.visual_index_generation != source.content_generation
                ):
                    filtered += 1
                    continue
                if allowed_at_set is not None and asset.asset_type not in allowed_at_set:
                    filtered += 1
                    continue
                try:
                    preprocessor.verify_managed_derivative(
                        asset.derivative_storage_reference,
                        expected_sha256=getattr(asset, "derivative_sha256", None),
                        expected_byte_size=getattr(asset, "derivative_byte_size", None),
                    )
                except Exception:
                    filtered += 1
                    continue

                ocr_row = self._ocr_repo.get_for_visual_asset(
                    session, visual_asset_id=asset.id
                )
                occs = self._visual_repo.list_occurrences_for_asset(
                    session, visual_asset_id=asset.id
                )
                occ_pages = sorted({o.page_number for o in occs if o.page_number is not None})
                if not occ_pages and asset.page_number is not None:
                    occ_pages = [asset.page_number]
                occ_count = max(
                    len(occs),
                    int((asset.metadata_json or {}).get("occurrence_count") or 1),
                )
                ocr_preview = (
                    ocr_row.extracted_text[:400].strip()
                    if ocr_row and ocr_row.extracted_text
                    else None
                )
                ocr_conf = ocr_row.mean_confidence if ocr_row else None
                nearby = (asset.metadata_json or {}).get("nearby_text")

                ev = RetrievedVisualEvidence(
                    rank=0,
                    score=round(float(hit.score), 6),
                    visual_asset_id=asset.id,
                    source_id=source.id,
                    knowledge_base_id=source.knowledge_base_id,
                    source_filename=source.original_filename,
                    asset_type=asset.asset_type,
                    media_type=asset.media_type,
                    width=asset.width,
                    height=asset.height,
                    image_hash=asset.image_hash,
                    derivative_storage_reference=asset.derivative_storage_reference,
                    thumbnail_storage_reference=asset.thumbnail_storage_reference,
                    content_generation=asset.content_generation,
                    visual_index_generation=ref.visual_index_generation,
                    model_version=self._settings.clip_model_version,
                    model_revision=self._settings.clip_model_revision,
                    qdrant_point_id=hit.point_id,
                    page_number=asset.page_number,
                    bounding_box=asset.bounding_box_json,
                    coordinate_space=asset.coordinate_space,
                    ocr_text_preview=ocr_preview,
                    ocr_mean_confidence=ocr_conf,
                    nearby_text=nearby,
                    occurrence_pages=occ_pages,
                    occurrence_count=occ_count,
                    derivative_sha256=getattr(asset, "derivative_sha256", None),
                    derivative_byte_size=getattr(asset, "derivative_byte_size", None),
                )
                verified.append(ev.to_dict())

        return verified, filtered

    def _run_vector_query(
        self,
        *,
        query_vector: list[float],
        top_k: int | None,
        knowledge_base_id: str | None,
        source_ids: list[str] | None,
        asset_types: list[str] | None,
        min_score: float | None,
        require_kb_scope: bool,
        allowed_source_ids: set[str] | None,
    ) -> tuple[list[dict[str, Any]], int, int, bool]:
        del require_kb_scope
        limit = top_k if top_k is not None else self._settings.visual_search_default_top_k
        if limit < 1 or limit > self._settings.visual_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.visual_search_max_top_k}."
            )

        visual_col = self._settings.qdrant_visual_collection_name
        max_scan = max(limit * 3, 30)
        page_size = min(max_scan, max(limit * 3, limit + 10))
        offset = 0
        scanned = 0
        filtered_total = 0
        partial = False
        seen_points: set[str] = set()
        seen_assets: set[str] = set()
        verified: list[dict[str, Any]] = []

        while scanned < max_scan:
            cur_limit = min(page_size, max_scan - scanned)
            raw_hits = self._vector_store.search(
                query_vector,
                limit=cur_limit,
                offset=offset,
                knowledge_base_id=knowledge_base_id,
                source_ids=list(allowed_source_ids) if allowed_source_ids else None,
                asset_types=asset_types,
                min_score=min_score,
                collection_name=visual_col,
            )
            if not raw_hits:
                break
            scanned += len(raw_hits)
            offset += len(raw_hits)

            dedup_raw = [h for h in raw_hits if h.point_id not in seen_points]
            for h in dedup_raw:
                seen_points.add(h.point_id)

            hydrated, filtered_cnt = self._hydrate_hits(
                dedup_raw,
                required_kb_id=knowledge_base_id,
                allowed_source_ids=allowed_source_ids,
                asset_types=asset_types,
            )
            filtered_total += filtered_cnt
            for cand in hydrated:
                if cand["visual_asset_id"] not in seen_assets:
                    seen_assets.add(cand["visual_asset_id"])
                    verified.append(cand)

            if len(verified) >= limit or len(raw_hits) < cur_limit:
                break
            if scanned >= max_scan and len(verified) < limit:
                partial = True
                break

        verified.sort(key=lambda item: (-item["score"], item["source_id"], item["visual_asset_id"]))
        ranked: list[dict[str, Any]] = []
        for rank, item in enumerate(verified[:limit], start=1):
            row = dict(item)
            row["rank"] = rank
            ranked.append(row)
        return ranked, scanned, filtered_total, partial

    def search_by_text(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        asset_types: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError("Visual search query must be non-empty.")

        allowed_sources = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )
        verification = verify_local_visual_model(self._settings)
        if not verification.verified:
            raise VisualModelUnavailableError(
                f"CLIP visual model unavailable: {verification.reason}",
                details={"status": verification.status},
            )

        query_vector = self._encoder.encode_text_query(cleaned)
        results, scanned, filtered, partial = self._run_vector_query(
            query_vector=query_vector,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            asset_types=asset_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
            allowed_source_ids=allowed_sources,
        )
        return {
            "query": cleaned,
            "query_modality": "text",
            "knowledge_base_id": knowledge_base_id,
            "top_k": top_k or self._settings.visual_search_default_top_k,
            "total_results": len(results),
            "total_candidates": scanned,
            "filtered_stale_or_orphaned": filtered,
            "partial_results": partial,
            "model_version": self._settings.clip_model_version,
            "collection_name": self._settings.qdrant_visual_collection_name,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "results": results,
        }

    def search_by_image(
        self,
        *,
        image_bytes: bytes,
        expected_extension: str | None = None,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        asset_types: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        allowed_sources = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )
        verification = verify_local_visual_model(self._settings)
        if not verification.verified:
            raise VisualModelUnavailableError(
                f"CLIP visual model unavailable: {verification.reason}",
                details={"status": verification.status},
            )

        validator = ImageValidator(self._settings)
        info = validator.validate_bytes(image_bytes, expected_extension=expected_extension)
        rgb_img, _had_orient, _orig_size = ImagePreprocessor.load_safe_rgb(
            image_bytes, max_pixels=self._settings.max_decoded_pixels
        )
        try:
            query_vector = self._encoder.encode_query_image(rgb_img)
        finally:
            rgb_img.close()

        results, scanned, filtered, partial = self._run_vector_query(
            query_vector=query_vector,
            top_k=top_k,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            asset_types=asset_types,
            min_score=min_score,
            require_kb_scope=require_kb_scope,
            allowed_source_ids=allowed_sources,
        )
        return {
            "query_modality": "image",
            "query_image_format": info.format_name,
            "query_image_dimensions": [info.width, info.height],
            "knowledge_base_id": knowledge_base_id,
            "top_k": top_k or self._settings.visual_search_default_top_k,
            "total_results": len(results),
            "total_candidates": scanned,
            "filtered_stale_or_orphaned": filtered,
            "partial_results": partial,
            "model_version": self._settings.clip_model_version,
            "collection_name": self._settings.qdrant_visual_collection_name,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "results": results,
        }
