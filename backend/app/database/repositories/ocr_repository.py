"""Repository for OCRResult persistence and lifecycle status management."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models.ocr_result import OCRResult


class OCRResultRepository:
    """Encapsulates SQLite CRUD for Tesseract OCR outputs and word-box metadata."""

    def create(self, session: Session, **kwargs: Any) -> OCRResult:
        obj = OCRResult(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def get_by_id(self, session: Session, ocr_id: str) -> OCRResult | None:
        return session.get(OCRResult, ocr_id)

    def get_for_visual_asset(
        self, session: Session, *, visual_asset_id: str
    ) -> OCRResult | None:
        stmt = (
            select(OCRResult)
            .where(
                OCRResult.visual_asset_id == visual_asset_id,
                OCRResult.status != "STALE",
            )
            .order_by(OCRResult.created_at.desc())
        )
        return session.scalars(stmt).first()

    def list_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int | None = None,
    ) -> list[OCRResult]:
        stmt = select(OCRResult).where(OCRResult.source_id == source_id)
        if content_generation is not None:
            stmt = stmt.where(OCRResult.content_generation == content_generation)
        stmt = stmt.order_by(OCRResult.page_number.asc(), OCRResult.created_at.asc())
        return list(session.scalars(stmt).all())

    def mark_stale_for_source(
        self, session: Session, *, source_id: str, below_generation: int | None = None
    ) -> int:
        stmt = select(OCRResult).where(
            OCRResult.source_id == source_id,
            OCRResult.status != "STALE",
        )
        if below_generation is not None:
            stmt = stmt.where(OCRResult.content_generation < below_generation)
        rows = list(session.scalars(stmt).all())
        for row in rows:
            row.status = "STALE"
        session.flush()
        return len(rows)
