"""Phase 12 unit tests: entity extraction, relations, bounded BFS, pruning, zero neural loads."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard, ResourceReading
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.knowledge_graph import KGEntity, KGEntityMention
from backend.app.database.models.source import Source
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.contracts import EntityType, RelationType
from backend.app.graph.entity_extractor import EntityExtractor
from backend.app.graph.graph_builder import GraphBuilder
from backend.app.graph.graph_traversal import GraphTraversalEngine
from backend.app.graph.relation_extractor import RelationExtractor
from backend.app.ml.model_registry import register_default_models
from backend.app.vector.reconciliation import GraphReconciliationService
from sqlalchemy import func, select


class _StaticProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _init_db(settings: Settings) -> DatabaseManager:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", settings.sqlalchemy_database_url)
    command.upgrade(cfg, "head")
    return DatabaseManager(settings)


def _add_kb_source_chunk(
    session,
    *,
    kb_id: str,
    src_id: str,
    chunk_id: str,
    text: str,
    generation: int = 1,
    sequence_index: int = 0,
    filename: str = "doc.md",
) -> Chunk:
    if session.get(KnowledgeBase, kb_id) is None:
        session.add(KnowledgeBase(id=kb_id, name=f"kb-{kb_id[:6]}", status="ACTIVE"))
    if session.get(Source, src_id) is None:
        session.add(
            Source(
                id=src_id,
                knowledge_base_id=kb_id,
                original_filename=filename,
                stored_filename=filename,
                relative_storage_path=f"uploads/{filename}",
                media_type="text/markdown",
                file_extension=".md",
                file_size_bytes=len(text),
                content_hash=f"h-{src_id}-{generation}",
                status="READY",
                content_generation=generation,
            )
        )
        session.flush()
    chunk = Chunk(
        id=chunk_id,
        source_id=src_id,
        knowledge_base_id=kb_id,
        sequence_index=sequence_index,
        text=text,
        token_count=len(text.split()),
        tokenizer_identifier="test",
        tokenizer_version="1.0",
        content_generation=generation,
        chunking_strategy="fixed",
        chunking_version="1.0",
        normalized_start_offset=0,
        normalized_end_offset=len(text),
        content_hash=f"ch-{chunk_id}",
    )
    session.add(chunk)
    session.flush()
    return chunk


def test_entity_extractor_canonicalization_and_aliases() -> None:
    ext = EntityExtractor()
    text = (
        "Dr. Elena Vance authored the Knowledge Graph Engine (KGE) specification on 2026-12-12. "
        "Project Atlas uses Engine X inside Apex Systems Corp located in Zurich. "
        "Fault CVE-2025-8841 references NX-4091-BETA."
    )
    ents = ext.extract(text)
    by_norm = {e.normalized_key: e for e in ents}

    assert by_norm["project atlas"].entity_type == EntityType.PROJECT
    assert by_norm["engine x"].entity_type == EntityType.TECHNOLOGY
    assert by_norm["apex systems corp"].entity_type == EntityType.ORGANIZATION
    assert by_norm["zurich"].entity_type == EntityType.LOCATION
    assert by_norm["2026-12-12"].entity_type == EntityType.DATE
    assert by_norm["cve-2025-8841"].entity_type == EntityType.IDENTIFIER
    assert by_norm["nx-4091-beta"].entity_type == EntityType.IDENTIFIER
    assert "KGE" in by_norm["knowledge graph engine"].aliases


def test_relation_extractor_typed_and_bounded_cooccurrence() -> None:
    ext = EntityExtractor()
    rel_ext = RelationExtractor()

    text = (
        "Dr. Maya Lin works at Vertex Labs Inc. "
        "Project Atlas uses Engine X. "
        "Engine X depends on Module Z. "
        "Module Z is part of Core Pipeline. "
        "Core Pipeline occurred on 2026-05-01 and Alpha Node, Beta Node, Gamma Node, Delta Node."
    )
    ents = ext.extract(text)
    rels = rel_ext.extract(text, ents, max_relations=10)
    rtypes = {(r.source_normalized_key, r.relation_type, r.target_normalized_key) for r in rels}

    assert any(rt == RelationType.WORKS_AT for _, rt, _ in rtypes)
    assert ("project atlas", RelationType.USES, "engine x") in rtypes
    assert ("engine x", RelationType.DEPENDS_ON, "module z") in rtypes
    assert ("core pipeline", RelationType.OCCURRED_ON, "2026-05-01") in rtypes

    # Test strict per-chunk co-occurrence cap
    many_ents_text = "Alpha Beta, Gamma Delta, Epsilon Zeta, Eta Theta, Iota Kappa."
    capped_rels = rel_ext.extract(
        many_ents_text, ext.extract(many_ents_text), max_relations=2
    )
    assert len(capped_rels) <= 2


def test_bounded_multihop_bfs_cycle_safety_and_zero_neural_loads(
    isolated_settings: Settings,
) -> None:
    db = _init_db(isolated_settings)
    sm = StorageManager(isolated_settings)
    rg = ResourceGuard(isolated_settings, sm, probe=_StaticProbe())
    mm = ModelManager(isolated_settings, rg, sm)
    register_default_models(mm, isolated_settings)

    builder = GraphBuilder(isolated_settings)
    repo = GraphRepository()
    traversal = GraphTraversalEngine(isolated_settings, graph_repo=repo)

    kb_id = str(uuid.uuid4())
    s1, s2, s3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    with db.session_scope() as session:
        c1 = _add_kb_source_chunk(
            session,
            kb_id=kb_id,
            src_id=s1,
            chunk_id=str(uuid.uuid4()),
            text="Project Atlas uses Engine X.",
            filename="a.md",
        )
        c2 = _add_kb_source_chunk(
            session,
            kb_id=kb_id,
            src_id=s2,
            chunk_id=str(uuid.uuid4()),
            text="Engine X depends on Module Z.",
            filename="b.md",
        )
        c3 = _add_kb_source_chunk(
            session,
            kb_id=kb_id,
            src_id=s3,
            chunk_id=str(uuid.uuid4()),
            text="Module Z uses Sensor Core and Sensor Core references Project Atlas.",
            filename="c.md",
        )
        builder.index_source_chunks(
            session, source_id=s1, knowledge_base_id=kb_id, content_generation=1, chunks=[c1]
        )
        builder.index_source_chunks(
            session, source_id=s2, knowledge_base_id=kb_id, content_generation=1, chunks=[c2]
        )
        builder.index_source_chunks(
            session, source_id=s3, knowledge_base_id=kb_id, content_generation=1, chunks=[c3]
        )

        seeds = repo.find_seed_entities(
            session, knowledge_base_id=kb_id, candidate_keys=["project atlas"]
        )
        assert len(seeds) == 1

        # 2-hop bounded BFS discovers Module Z cleanly without cycling infinitely
        res_2hop = traversal.traverse(
            session, knowledge_base_id=kb_id, seed_entities=seeds, max_hops=2
        )
        node_keys = {n.normalized_key for n in res_2hop.nodes}
        assert "project atlas" in node_keys
        assert "engine x" in node_keys
        assert "module z" in node_keys
        assert any(
            len(p.nodes) == 3
            and p.nodes[0].lower() == "project atlas"
            and "module z" in p.nodes[-1].lower()
            for p in res_2hop.paths
        )

        # Strict node budget truncation check
        res_capped = traversal.traverse(
            session,
            knowledge_base_id=kb_id,
            seed_entities=seeds,
            max_hops=3,
            max_nodes=2,
            max_edges=2,
        )
        assert len(res_capped.nodes) <= 2
        assert len(res_capped.edges) <= 2
        assert res_capped.truncated_by_budget is True

    assert mm.get_cache_accounting()["loaded_models"] == 0
    db.dispose()


def test_graph_stale_pruning_orphan_cleanup_and_reconciliation(
    isolated_settings: Settings,
) -> None:
    db = _init_db(isolated_settings)
    builder = GraphBuilder(isolated_settings)
    repo = GraphRepository()
    reconciler = GraphReconciliationService(isolated_settings, db)

    kb_id = str(uuid.uuid4())
    s1 = str(uuid.uuid4())
    c1_id = str(uuid.uuid4())
    with db.session_scope() as session:
        c1 = _add_kb_source_chunk(
            session,
            kb_id=kb_id,
            src_id=s1,
            chunk_id=c1_id,
            text="Project Atlas uses Engine X.",
            generation=1,
        )
        builder.index_source_chunks(
            session, source_id=s1, knowledge_base_id=kb_id, content_generation=1, chunks=[c1]
        )
        assert repo.get_stats(session, knowledge_base_id=kb_id)["entities_count"] >= 2

        # Simulate reprocessing generation 2 where Engine X is removed
        src = session.get(Source, s1)
        assert src is not None
        src.content_generation = 2
        c2 = _add_kb_source_chunk(
            session,
            kb_id=kb_id,
            src_id=s1,
            chunk_id=str(uuid.uuid4()),
            text="Project Atlas uses Module Y.",
            generation=2,
            sequence_index=1,
        )
        builder.index_source_chunks(
            session, source_id=s1, knowledge_base_id=kb_id, content_generation=2, chunks=[c2]
        )
        ents, _ = repo.list_entities(session, knowledge_base_id=kb_id)
        ent_keys = {e.normalized_key for e in ents}
        assert "engine x" not in ent_keys
        assert "module y" in ent_keys

        # Inject a dangling orphan entity manually & verify dry-run detects + repairs cleanly
        session.add(
            KGEntity(
                id=str(uuid.uuid4()),
                knowledge_base_id=kb_id,
                canonical_name="Orphan Ghost Node",
                normalized_key="orphan ghost node",
                entity_type="CONCEPT",
                aliases_json=["Orphan Ghost Node"],
                mention_count=1,
            )
        )
        session.flush()

    dry = reconciler.reconcile(dry_run=True)
    assert dry["healthy"] is False
    assert dry["orphan_entities_detected"] == 1

    repaired = reconciler.reconcile(dry_run=False)
    assert repaired["healthy"] is True
    assert repaired["deleted_orphan_entities"] == 1
    assert reconciler.reconcile(dry_run=True)["healthy"] is True

    # Delete source -> 0 entities/relations/mentions remain
    with db.session_scope() as session:
        repo.delete_for_source(session, s1)
        stats = repo.get_stats(session, knowledge_base_id=kb_id)
        assert stats["entities_count"] == 0
        assert stats["relations_count"] == 0
        assert stats["mentions_count"] == 0
        assert session.scalar(select(func.count(KGEntityMention.id))) == 0

    db.dispose()
