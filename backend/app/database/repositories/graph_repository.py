"""Repository for Phase 12 KB-scoped Knowledge Graph persistence, querying & cleanup."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from backend.app.database.models.chunk import Chunk
from backend.app.database.models.knowledge_graph import (
    KGEntity,
    KGEntityMention,
    KGRelation,
    KGRelationEvidence,
)
from backend.app.database.models.source import Source
from backend.app.ingestion.contracts import SourceStatus

if TYPE_CHECKING:
    from backend.app.graph.contracts import ExtractedEntity, ExtractedRelation


class GraphRepository:
    """Manages SQLite Knowledge Graph entities, mentions, relations, and lifecycle pruning."""

    def get_or_upsert_entity(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        canonical_name: str,
        normalized_key: str,
        entity_type: str,
        aliases: list[str] | None = None,
    ) -> KGEntity:
        """Resolve canonical node by exact (KB, key, type) or matching KB alias cleanly."""
        row = session.scalar(
            select(KGEntity).where(
                KGEntity.knowledge_base_id == knowledge_base_id,
                KGEntity.normalized_key == normalized_key,
                KGEntity.entity_type == entity_type,
            )
        )
        if row is None:
            # Cross-source alias match within the same KB (same normalized_key across alias list)
            candidates = list(
                session.scalars(
                    select(KGEntity).where(KGEntity.knowledge_base_id == knowledge_base_id)
                ).all()
            )
            alias_norms = {normalized_key}
            for al in aliases or []:
                al_clean = al.strip().lower()
                if al_clean:
                    alias_norms.add(al_clean)
            for cand in candidates:
                cand_aliases = {a.strip().lower() for a in (cand.aliases_json or [])}
                if cand.normalized_key == normalized_key or (alias_norms & cand_aliases):
                    row = cand
                    break

        now = datetime.now(UTC)
        merged_aliases = list(dict.fromkeys([canonical_name, *(aliases or [])]))
        if row is None:
            row = KGEntity(
                knowledge_base_id=knowledge_base_id,
                canonical_name=canonical_name[:256],
                normalized_key=normalized_key[:256],
                entity_type=entity_type,
                aliases_json=merged_aliases[:24],
                mention_count=0,
                first_seen_at=now,
                updated_at=now,
            )
            session.add(row)
            session.flush()
            return row

        existing_aliases = list(row.aliases_json or [])
        for al in merged_aliases:
            if al and al not in existing_aliases and len(existing_aliases) < 24:
                existing_aliases.append(al)
        row.aliases_json = existing_aliases
        # Prefer fuller canonical form if shorter acronym came first
        if len(canonical_name) > len(row.canonical_name) and " " in canonical_name:
            row.canonical_name = canonical_name[:256]
        row.updated_at = now
        session.flush()
        return row

    def upsert_chunk_graph(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_id: str,
        chunk_id: str,
        content_generation: int,
        modality: str,
        chunk_metadata: dict[str, Any] | None,
        entities: list[ExtractedEntity],
        relations: list[ExtractedRelation],
    ) -> tuple[int, int]:
        """Idempotently replace mentions/evidence for a chunk and refresh counts."""
        # Remove prior entries for this exact chunk_id before inserting
        affected_entity_ids = set(
            session.scalars(
                select(KGEntityMention.entity_id).where(KGEntityMention.chunk_id == chunk_id)
            ).all()
        )
        affected_rel_ids = set(
            session.scalars(
                select(KGRelationEvidence.relation_id).where(
                    KGRelationEvidence.chunk_id == chunk_id
                )
            ).all()
        )
        if affected_entity_ids:
            session.execute(delete(KGEntityMention).where(KGEntityMention.chunk_id == chunk_id))
        if affected_rel_ids:
            session.execute(
                delete(KGRelationEvidence).where(KGRelationEvidence.chunk_id == chunk_id)
            )

        now = datetime.now(UTC)
        entity_map: dict[tuple[str, str], KGEntity] = {}
        mention_count_added = 0
        for ent in entities:
            node = self.get_or_upsert_entity(
                session,
                knowledge_base_id=knowledge_base_id,
                canonical_name=ent.canonical_name,
                normalized_key=ent.normalized_key,
                entity_type=ent.entity_type.value,
                aliases=ent.aliases,
            )
            entity_map[(ent.normalized_key, ent.entity_type.value)] = node
            affected_entity_ids.add(node.id)
            session.add(
                KGEntityMention(
                    knowledge_base_id=knowledge_base_id,
                    entity_id=node.id,
                    source_id=source_id,
                    chunk_id=chunk_id,
                    content_generation=int(content_generation),
                    modality=modality,
                    surface_form=ent.surface_form[:256],
                    char_start=ent.char_start,
                    char_end=ent.char_end,
                    confidence=float(ent.confidence),
                    metadata_json=dict(chunk_metadata or {}),
                    created_at=now,
                )
            )
            mention_count_added += 1

        relation_count_added = 0
        for rel in relations:
            src_node = entity_map.get((rel.source_normalized_key, rel.source_entity_type.value))
            tgt_node = entity_map.get((rel.target_normalized_key, rel.target_entity_type.value))
            if src_node is None or tgt_node is None or src_node.id == tgt_node.id:
                continue
            edge = session.scalar(
                select(KGRelation).where(
                    KGRelation.knowledge_base_id == knowledge_base_id,
                    KGRelation.source_entity_id == src_node.id,
                    KGRelation.target_entity_id == tgt_node.id,
                    KGRelation.relation_type == rel.relation_type.value,
                )
            )
            if edge is None:
                edge = KGRelation(
                    knowledge_base_id=knowledge_base_id,
                    source_entity_id=src_node.id,
                    target_entity_id=tgt_node.id,
                    relation_type=rel.relation_type.value,
                    confidence=float(rel.confidence),
                    evidence_count=0,
                    created_at=now,
                    updated_at=now,
                )
                session.add(edge)
                session.flush()
            else:
                edge.confidence = max(float(edge.confidence), float(rel.confidence))
                edge.updated_at = now
            affected_rel_ids.add(edge.id)
            session.add(
                KGRelationEvidence(
                    knowledge_base_id=knowledge_base_id,
                    relation_id=edge.id,
                    source_id=source_id,
                    chunk_id=chunk_id,
                    content_generation=int(content_generation),
                    modality=modality,
                    evidence_snippet=rel.evidence_snippet[:512],
                    confidence=float(rel.confidence),
                    created_at=now,
                )
            )
            relation_count_added += 1

        session.flush()
        self._refresh_and_prune_counts(
            session,
            entity_ids=affected_entity_ids,
            relation_ids=affected_rel_ids,
        )
        return mention_count_added, relation_count_added

    def _refresh_and_prune_counts(
        self,
        session: Session,
        *,
        entity_ids: set[str],
        relation_ids: set[str],
    ) -> tuple[int, int]:
        """Update evidence/mention counts and drop orphaned relations or entities."""
        pruned_relations = 0
        pruned_entities = 0
        touched_entities = set(entity_ids)

        for rid in list(relation_ids):
            rel = session.get(KGRelation, rid)
            if rel is None:
                continue
            ev_cnt = int(
                session.scalar(
                    select(func.count(KGRelationEvidence.id)).where(
                        KGRelationEvidence.relation_id == rid
                    )
                )
                or 0
            )
            if ev_cnt <= 0:
                touched_entities.add(rel.source_entity_id)
                touched_entities.add(rel.target_entity_id)
                session.delete(rel)
                pruned_relations += 1
            else:
                rel.evidence_count = ev_cnt

        session.flush()

        for eid in list(touched_entities):
            ent = session.get(KGEntity, eid)
            if ent is None:
                continue
            m_cnt = int(
                session.scalar(
                    select(func.count(KGEntityMention.id)).where(KGEntityMention.entity_id == eid)
                )
                or 0
            )
            if m_cnt <= 0:
                session.execute(
                    delete(KGRelation).where(
                        or_(
                            KGRelation.source_entity_id == eid,
                            KGRelation.target_entity_id == eid,
                        )
                    )
                )
                session.delete(ent)
                pruned_entities += 1
            else:
                ent.mention_count = m_cnt

        session.flush()
        return pruned_entities, pruned_relations

    def prune_below_generation(
        self,
        session: Session,
        *,
        source_id: str,
        keep_generation: int,
    ) -> tuple[int, int]:
        """Remove prior generation mentions/evidence for a reprocessed source cleanly."""
        ent_ids = set(
            session.scalars(
                select(KGEntityMention.entity_id).where(
                    KGEntityMention.source_id == source_id,
                    KGEntityMention.content_generation < keep_generation,
                )
            ).all()
        )
        rel_ids = set(
            session.scalars(
                select(KGRelationEvidence.relation_id).where(
                    KGRelationEvidence.source_id == source_id,
                    KGRelationEvidence.content_generation < keep_generation,
                )
            ).all()
        )
        session.execute(
            delete(KGEntityMention).where(
                KGEntityMention.source_id == source_id,
                KGEntityMention.content_generation < keep_generation,
            )
        )
        session.execute(
            delete(KGRelationEvidence).where(
                KGRelationEvidence.source_id == source_id,
                KGRelationEvidence.content_generation < keep_generation,
            )
        )
        session.flush()
        return self._refresh_and_prune_counts(session, entity_ids=ent_ids, relation_ids=rel_ids)

    def delete_for_source(self, session: Session, source_id: str) -> tuple[int, int]:
        """Remove all mentions/evidence for a source and prune orphaned entities/relations."""
        ent_ids = set(
            session.scalars(
                select(KGEntityMention.entity_id).where(KGEntityMention.source_id == source_id)
            ).all()
        )
        rel_ids = set(
            session.scalars(
                select(KGRelationEvidence.relation_id).where(
                    KGRelationEvidence.source_id == source_id
                )
            ).all()
        )
        session.execute(delete(KGEntityMention).where(KGEntityMention.source_id == source_id))
        session.execute(delete(KGRelationEvidence).where(KGRelationEvidence.source_id == source_id))
        session.flush()
        return self._refresh_and_prune_counts(session, entity_ids=ent_ids, relation_ids=rel_ids)

    def delete_for_knowledge_base(self, session: Session, knowledge_base_id: str) -> None:
        session.execute(
            delete(KGRelationEvidence).where(
                KGRelationEvidence.knowledge_base_id == knowledge_base_id
            )
        )
        session.execute(
            delete(KGEntityMention).where(KGEntityMention.knowledge_base_id == knowledge_base_id)
        )
        session.execute(
            delete(KGRelation).where(KGRelation.knowledge_base_id == knowledge_base_id)
        )
        session.execute(delete(KGEntity).where(KGEntity.knowledge_base_id == knowledge_base_id))
        session.flush()

    def find_seed_entities(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        candidate_keys: list[str],
        limit: int = 10,
    ) -> list[KGEntity]:
        """Find KB-scoped active entities matching normalized keys or aliases cleanly."""
        if not candidate_keys:
            return []
        entities = list(
            session.scalars(
                select(KGEntity)
                .where(
                    KGEntity.knowledge_base_id == knowledge_base_id,
                    KGEntity.mention_count > 0,
                )
                .order_by(KGEntity.mention_count.desc(), KGEntity.canonical_name.asc())
            ).all()
        )
        scored: list[tuple[float, KGEntity]] = []
        cand_set = [k.lower().strip() for k in candidate_keys if k and k.strip()]
        for ent in entities:
            ek = ent.normalized_key.lower()
            aliases = [str(a).lower().strip() for a in (ent.aliases_json or [])]
            best = 0.0
            for idx, key in enumerate(cand_set):
                pos_bonus = max(0.0, 0.2 - idx * 0.01)
                if ek == key or key in aliases:
                    best = max(best, 2.0 + pos_bonus)
                elif len(key) >= 4 and (key in ek or ek in key):
                    best = max(best, 1.0 + pos_bonus)
            if best > 0.0:
                scored.append((best + min(0.5, ent.mention_count * 0.05), ent))
        scored.sort(key=lambda item: (-item[0], item[1].canonical_name))
        return [ent for _sc, ent in scored[:limit]]

    def list_entities(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        entity_type: str | None = None,
        q: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[KGEntity], int]:
        stmt = select(KGEntity).where(KGEntity.knowledge_base_id == knowledge_base_id)
        cnt_stmt = select(func.count(KGEntity.id)).where(
            KGEntity.knowledge_base_id == knowledge_base_id
        )
        if entity_type:
            et = entity_type.strip().upper()
            stmt = stmt.where(KGEntity.entity_type == et)
            cnt_stmt = cnt_stmt.where(KGEntity.entity_type == et)
        if q and q.strip():
            like_q = f"%{q.strip().lower()}%"
            stmt = stmt.where(KGEntity.normalized_key.like(like_q))
            cnt_stmt = cnt_stmt.where(KGEntity.normalized_key.like(like_q))
        total = int(session.scalar(cnt_stmt) or 0)
        rows = list(
            session.scalars(
                stmt.order_by(KGEntity.mention_count.desc(), KGEntity.canonical_name.asc())
                .offset(offset)
                .limit(limit)
            ).all()
        )
        return rows, total

    def get_active_mention_chunks_for_entity(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        entity_id: str,
    ) -> list[str]:
        rows = session.execute(
            select(KGEntityMention.chunk_id)
            .join(Source, Source.id == KGEntityMention.source_id)
            .where(
                KGEntityMention.knowledge_base_id == knowledge_base_id,
                KGEntityMention.entity_id == entity_id,
                Source.status.in_([SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value]),
                KGEntityMention.content_generation == Source.content_generation,
            )
            .distinct()
        ).all()
        return [r[0] for r in rows]

    def get_active_evidence_for_relation(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        relation_id: str,
    ) -> list[KGRelationEvidence]:
        return list(
            session.scalars(
                select(KGRelationEvidence)
                .join(Source, Source.id == KGRelationEvidence.source_id)
                .where(
                    KGRelationEvidence.knowledge_base_id == knowledge_base_id,
                    KGRelationEvidence.relation_id == relation_id,
                    Source.status.in_(
                        [SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value]
                    ),
                    KGRelationEvidence.content_generation == Source.content_generation,
                )
                .order_by(KGRelationEvidence.confidence.desc())
            ).all()
        )

    def get_incident_relations(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        entity_ids: list[str],
    ) -> list[KGRelation]:
        if not entity_ids:
            return []
        return list(
            session.scalars(
                select(KGRelation)
                .where(
                    KGRelation.knowledge_base_id == knowledge_base_id,
                    or_(
                        KGRelation.source_entity_id.in_(entity_ids),
                        KGRelation.target_entity_id.in_(entity_ids),
                    ),
                )
                .order_by(KGRelation.confidence.desc(), KGRelation.evidence_count.desc())
            ).all()
        )

    def get_stats(
        self, session: Session, *, knowledge_base_id: str | None = None
    ) -> dict[str, Any]:
        ent_f = (
            KGEntity.knowledge_base_id == knowledge_base_id
            if knowledge_base_id is not None
            else True
        )
        rel_f = (
            KGRelation.knowledge_base_id == knowledge_base_id
            if knowledge_base_id is not None
            else True
        )
        men_f = (
            KGEntityMention.knowledge_base_id == knowledge_base_id
            if knowledge_base_id is not None
            else True
        )
        ev_f = (
            KGRelationEvidence.knowledge_base_id == knowledge_base_id
            if knowledge_base_id is not None
            else True
        )

        entity_count = int(session.scalar(select(func.count(KGEntity.id)).where(ent_f)) or 0)
        relation_count = int(session.scalar(select(func.count(KGRelation.id)).where(rel_f)) or 0)
        mention_count = int(
            session.scalar(select(func.count(KGEntityMention.id)).where(men_f)) or 0
        )
        evidence_count = int(
            session.scalar(select(func.count(KGRelationEvidence.id)).where(ev_f)) or 0
        )
        mod_rows = session.execute(
            select(KGEntityMention.modality, func.count(KGEntityMention.id))
            .where(men_f)
            .group_by(KGEntityMention.modality)
        ).all()
        type_rows = session.execute(
            select(KGEntity.entity_type, func.count(KGEntity.id))
            .where(ent_f)
            .group_by(KGEntity.entity_type)
        ).all()
        return {
            "knowledge_base_id": knowledge_base_id,
            "entities_count": entity_count,
            "relations_count": relation_count,
            "mentions_count": mention_count,
            "relation_evidence_count": evidence_count,
            "mentions_by_modality": {str(m): int(c) for m, c in mod_rows},
            "entities_by_type": {str(t): int(c) for t, c in type_rows},
        }

    def audit_and_repair_orphans(
        self, session: Session, *, dry_run: bool = True
    ) -> dict[str, Any]:
        """Detect (and optionally clean up) stale/orphaned KG mentions, relations & entities."""
        active_sources = {
            s.id: s
            for s in session.scalars(select(Source)).all()
            if s.status in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}
        }
        valid_chunk_ids = set(session.scalars(select(Chunk.id)).all())

        stale_mention_ids = [
            m.id
            for m in session.scalars(select(KGEntityMention)).all()
            if m.source_id not in active_sources
            or m.chunk_id not in valid_chunk_ids
            or m.content_generation != active_sources[m.source_id].content_generation
        ]
        stale_ev_ids = [
            ev.id
            for ev in session.scalars(select(KGRelationEvidence)).all()
            if ev.source_id not in active_sources
            or ev.chunk_id not in valid_chunk_ids
            or ev.content_generation != active_sources[ev.source_id].content_generation
        ]

        valid_mention_ent_ids = {
            m.entity_id
            for m in session.scalars(select(KGEntityMention)).all()
            if m.id not in stale_mention_ids
        }
        valid_ev_rel_ids = {
            ev.relation_id
            for ev in session.scalars(select(KGRelationEvidence)).all()
            if ev.id not in stale_ev_ids
        }
        orphan_rel_ids = [
            r.id
            for r in session.scalars(select(KGRelation)).all()
            if r.id not in valid_ev_rel_ids
            or r.source_entity_id not in valid_mention_ent_ids
            or r.target_entity_id not in valid_mention_ent_ids
        ]
        orphan_ent_ids = [
            e.id
            for e in session.scalars(select(KGEntity)).all()
            if e.id not in valid_mention_ent_ids
        ]

        deleted_mentions = 0
        deleted_ev = 0
        deleted_rels = 0
        deleted_ents = 0
        if not dry_run:
            if stale_ev_ids:
                deleted_ev = int(
                    session.execute(
                        delete(KGRelationEvidence).where(KGRelationEvidence.id.in_(stale_ev_ids))
                    ).rowcount
                    or 0
                )
            if stale_mention_ids:
                deleted_mentions = int(
                    session.execute(
                        delete(KGEntityMention).where(KGEntityMention.id.in_(stale_mention_ids))
                    ).rowcount
                    or 0
                )
            if orphan_rel_ids:
                deleted_rels = int(
                    session.execute(
                        delete(KGRelation).where(KGRelation.id.in_(orphan_rel_ids))
                    ).rowcount
                    or 0
                )
            if orphan_ent_ids:
                deleted_ents = int(
                    session.execute(
                        delete(KGEntity).where(KGEntity.id.in_(orphan_ent_ids))
                    ).rowcount
                    or 0
                )
            # Re-sync remaining counts
            all_ent_ids = set(session.scalars(select(KGEntity.id)).all())
            all_rel_ids = set(session.scalars(select(KGRelation.id)).all())
            self._refresh_and_prune_counts(
                session, entity_ids=all_ent_ids, relation_ids=all_rel_ids
            )

        healthy = (
            (
                len(stale_mention_ids) == 0
                and len(stale_ev_ids) == 0
                and len(orphan_rel_ids) == 0
                and len(orphan_ent_ids) == 0
            )
            if dry_run
            else True
        )
        return {
            "healthy": healthy,
            "dry_run": dry_run,
            "stale_mentions_detected": len(stale_mention_ids),
            "stale_relation_evidence_detected": len(stale_ev_ids),
            "orphan_relations_detected": len(orphan_rel_ids),
            "orphan_entities_detected": len(orphan_ent_ids),
            "deleted_stale_mentions": deleted_mentions,
            "deleted_stale_evidence": deleted_ev,
            "deleted_orphan_relations": deleted_rels,
            "deleted_orphan_entities": deleted_ents,
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }
