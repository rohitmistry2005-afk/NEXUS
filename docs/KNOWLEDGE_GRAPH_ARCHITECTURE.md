# NEXUS Knowledge Graph Architecture (Phase 12)

## 1. Overview & Motivation

While hybrid lexical + dense vector retrieval excels at single-chunk matches, multi-hop questions across separate documents or modalities (e.g., *"Document A: Project Atlas uses Engine X"* combined with *"Document B: Engine X depends on Module Z"* and *"OCR diagram: Module Z located in Zone 4"*) require explicit entity linking and relational traversal.

Phase 12 adds a **deterministic, CPU-only, SQLite-backed Knowledge Graph Engine** (`backend/app/graph/`) that runs with **zero external graph databases** and **zero heavy neural model weights**, preserving KB isolation, content-generation provenance, and resource bounds.

## 2. Core Modules (`backend/app/graph/` & Persistence)

| Layer | Module | Primary Symbols & Responsibility |
|---|---|---|
| Contracts | [contracts.py](file:///C:/Projects/NEXUS/backend/app/graph/contracts.py) | `EntityType` (`PERSON`, `ORGANIZATION`, `PROJECT`, `TECHNOLOGY`, `DATE`, `EVENT`, `CONCEPT`, `IDENTIFIER`, `LOCATION`), `RelationType` (`WORKS_AT`, `PART_OF`, `USES`, `DEPENDS_ON`, `AUTHORED_BY`, `REFERENCES`, `OCCURRED_ON`, `LOCATED_IN`, `RELATED_TO`), `ExtractedEntity`, `ExtractedRelation`, `GraphNode`, `GraphEdge`, `GraphPath`, `GraphQueryResult`. |
| Entity Extraction | [entity_extractor.py](file:///C:/Projects/NEXUS/backend/app/graph/entity_extractor.py) | `EntityExtractor`, `normalize_entity_key` — inline regex/heuristic span extraction preventing newline bleed, parenthetical alias detection (`Name (ABBR)`), priority conflict resolution, and natural-language query seed candidate generation. |
| Relation Extraction | [relation_extractor.py](file:///C:/Projects/NEXUS/backend/app/graph/relation_extractor.py) | `RelationExtractor` — honorific-safe sentence splitting, directional rule matching across adjacent or `,`/`and`-coordinated entity pairs, and capped sentence co-occurrence (`RELATED_TO`, `<= kg_max_relations_per_chunk`). |
| Graph Builder | [graph_builder.py](file:///C:/Projects/NEXUS/backend/app/graph/graph_builder.py) | `GraphBuilder.index_source_chunks` — idempotent per-source graph extraction across committed `document`, `ocr`, `table`, `audio_transcript`, `video_transcript`, and `video_ocr` chunks, preserving audio/video millisecond timestamps in `metadata_json`. |
| Multi-Hop Traversal | [graph_traversal.py](file:///C:/Projects/NEXUS/backend/app/graph/graph_traversal.py) | `GraphTraversalEngine.traverse` — cycle-safe batched BFS capped by `max_hops` (default `2`, hard cap `3`), `max_nodes` (default `50`), `max_edges` (default `100`), and wall-clock deadline (`2.0 s`), reconstructing shortest/highest-confidence paths and active chunk scores. |
| Graph Search | [graph_search.py](file:///C:/Projects/NEXUS/backend/app/graph/graph_search.py) | `GraphSearchService.query` — validates strict KB scope, executes multi-hop traversal, and hydrates supporting SQLite chunks via `ResultHydrator.hydrate_chunks_by_ids` with `graph_hops`, `graph_path`, and `matched_entities`. |
| ORM & Repository | [knowledge_graph.py](file:///C:/Projects/NEXUS/backend/app/database/models/knowledge_graph.py), [graph_repository.py](file:///C:/Projects/NEXUS/backend/app/database/repositories/graph_repository.py) | `KGEntity`, `KGEntityMention`, `KGRelation`, `KGRelationEvidence`, plus `GraphRepository` (canonical alias merging, generation pruning, cascading orphan deletion, `audit_and_repair_orphans`). |
| Service & API | [graph_service.py](file:///C:/Projects/NEXUS/backend/app/services/graph_service.py), [graph.py](file:///C:/Projects/NEXUS/backend/app/api/v1/graph.py), [schemas/graph.py](file:///C:/Projects/NEXUS/backend/app/schemas/graph.py) | Exposes `GET /api/v1/graph/stats`, `GET /api/v1/graph/entities`, `GET /api/v1/graph/entities/{entity_id}/neighbors`, and `POST /api/v1/graph/query`. |

## 3. Graph Indexing, Traversal & Lifecycle Flow

```mermaid
flowchart TD
    Ingest["Ingestion / OCR / Audio / Video Commit"] --> Builder["GraphBuilder.index_source_chunks"]
    Builder --> Ext["EntityExtractor + RelationExtractor (0 Neural Models)"]
    Ext --> Upsert["GraphRepository (Canonicalize & Merge Aliases in KB)"]
    Upsert --> SQLiteKG[("kg_entities, kg_entity_mentions, kg_relations, kg_relation_evidence")]

    Reproc["Reprocess / Delete Source / Delete KB"] --> Prune["prune_below_generation / delete_for_source -> Prune 0-mention Orphans"]
    Prune --> SQLiteKG
    Reconcile["GraphReconciliationService / POST /api/v1/vectors/reconcile"] --> SQLiteKG

    Query["POST /api/v1/graph/query or RAGEngine Multi-Hop Expansion"] --> Seeds["EntityExtractor.extract_query_candidates -> KB Seeds"]
    Seeds --> BFS["GraphTraversalEngine (BFS: max_hops <= 3, max_nodes, max_edges)"]
    BFS --> Hydrate["ResultHydrator (Active Source & Current Generation Only)"]
    Hydrate --> Out["RetrievedEvidence (graph_hops, graph_path, matched_entities)"]
```

## 4. Schema (`0016_knowledge_graph_schema`)

Four KB-scoped tables enforce referential integrity with `PRAGMA foreign_keys=ON`:
- `kg_entities` (`UNIQUE(knowledge_base_id, normalized_key, entity_type)`)
- `kg_entity_mentions` (FKs to `knowledge_bases`, `kg_entities`, `sources`, `chunks` with `content_generation`, `modality`, `char_start`, `char_end`, `metadata_json`)
- `kg_relations` (`UNIQUE(knowledge_base_id, source_entity_id, target_entity_id, relation_type)`)
- `kg_relation_evidence` (FKs to `knowledge_bases`, `kg_relations`, `sources`, `chunks` with `content_generation`, `modality`, `evidence_snippet`)

## 5. Privacy, Lifecycle Consistency & Resource Controls

- **Zero Neural Model Loads**: Neither graph extraction nor traversal acquires `ModelManager` slots (`loaded_neural_models == 0`).
- **Zero External Network Transmission**: Local-first extraction and querying respect `NEXUS_ALLOW_EXTERNAL_GENERATION=false`; RAG citations preserve `PrivacyGate` protections.
- **Zero Cross-KB & Post-Delete Leakage**: All lookups filter by `knowledge_base_id` (returning `404` on foreign entities); reprocessing (`prune_below_generation`), deletion (`delete_for_source`, `delete_for_knowledge_base`), and read-time `Source.status` + `content_generation` joins ensure deleted or stale evidence cannot resurface.
- **Configuration ([config.py](file:///C:/Projects/NEXUS/backend/app/core/config.py))**:
  - `NEXUS_KNOWLEDGE_GRAPH_ENABLED=true`
  - `NEXUS_KG_MAX_HOPS=2` (hard cap `3`)
  - `NEXUS_KG_MAX_NODES_PER_QUERY=50`
  - `NEXUS_KG_MAX_EDGES_PER_QUERY=100`
  - `NEXUS_KG_MAX_RELATIONS_PER_CHUNK=25`
