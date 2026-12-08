"""Persistent SQLite FTS5 BM25 lexical search engine with strict query sanitization & scoping."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import EntityNotFoundError, RetrievalScopeError, ValidationError
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.session import DatabaseManager
from backend.app.retrieval.result_hydrator import ResultHydrator

_COMPOUND_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)+")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "list",
        "near",
        "not",
        "of",
        "on",
        "or",
        "show",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


@dataclass(frozen=True)
class SanitizedLexicalQuery:
    """Safely escaped FTS5 query representation immune to syntax injection."""

    raw_query: str
    tokens: list[str]
    identifier_tokens: list[str]
    compound_phrases: list[str]
    match_expression: str


def _quote_fts_token(token: str) -> str:
    cleaned = token.replace('"', "")
    return f'"{cleaned}"'


def sanitize_fts5_query(query: str, *, max_terms: int = 32) -> SanitizedLexicalQuery:
    """Convert arbitrary user text into a safe, bounded SQLite FTS5 MATCH expression."""
    raw = (query or "").strip()
    if not raw:
        return SanitizedLexicalQuery(
            raw_query="",
            tokens=[],
            identifier_tokens=[],
            compound_phrases=[],
            match_expression="",
        )

    # Extract compound technical terms (e.g., ERR-409, CLIP-ViT-B/32, RTX-3050, 0013_video)
    compound_phrases: list[str] = []
    identifier_tokens: list[str] = []
    seen_phrases: set[str] = set()
    seen_ids: set[str] = set()

    for m in _COMPOUND_RE.finditer(raw):
        comp_raw = m.group(0)
        parts = [p.lower() for p in _TOKEN_RE.findall(comp_raw) if p]
        if len(parts) >= 2:
            phrase = " ".join(parts)
            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                compound_phrases.append(phrase)
            comp_norm = comp_raw.lower()
            if comp_norm not in seen_ids:
                seen_ids.add(comp_norm)
                identifier_tokens.append(comp_norm)

    # Extract all alphanumeric tokens (Unicode-aware)
    all_raw_tokens: list[str] = []
    for m in _TOKEN_RE.finditer(raw):
        tok_orig = m.group(0)
        tok = tok_orig.lower()
        if not tok:
            continue
        all_raw_tokens.append(tok)
        has_digit = any(ch.isdigit() for ch in tok_orig)
        is_acronym = tok_orig.isupper() and len(tok_orig) >= 2
        if (has_digit or is_acronym) and tok not in seen_ids:
            seen_ids.add(tok)
            identifier_tokens.append(tok)

    if not all_raw_tokens:
        return SanitizedLexicalQuery(
            raw_query=raw,
            tokens=[],
            identifier_tokens=[],
            compound_phrases=[],
            match_expression="",
        )

    # Prefer non-stopwords (while always keeping numeric or identifier tokens); fall back cleanly
    filtered: list[str] = []
    seen_tokens: set[str] = set()
    for tok in all_raw_tokens:
        is_meaningful = tok not in _STOPWORDS or any(ch.isdigit() for ch in tok)
        if is_meaningful and tok not in seen_tokens:
            seen_tokens.add(tok)
            filtered.append(tok)

    if not filtered:
        for tok in all_raw_tokens:
            if tok not in seen_tokens:
                seen_tokens.add(tok)
                filtered.append(tok)

    bounded_tokens = filtered[: max(1, int(max_terms))]
    # Build safe quoted OR clauses so BM25 naturally rewards multi-term intersections highest
    # without breaking when one conversational filler word is absent from a chunk.
    clauses: list[str] = [_quote_fts_token(t) for t in bounded_tokens]
    for phrase in compound_phrases[:8]:
        quoted_phrase = _quote_fts_token(phrase)
        if quoted_phrase not in clauses:
            clauses.append(quoted_phrase)

    return SanitizedLexicalQuery(
        raw_query=raw,
        tokens=bounded_tokens,
        identifier_tokens=identifier_tokens,
        compound_phrases=compound_phrases,
        match_expression=" OR ".join(clauses),
    )


def validate_retrieval_scope(
    db: DatabaseManager,
    *,
    knowledge_base_id: str | None,
    source_ids: list[str] | None,
    require_kb_scope: bool,
    scope_label: str = "retrieval",
) -> set[str] | None:
    """Validate KB existence and source ownership cleanly across retrieval channels."""
    if require_kb_scope and not knowledge_base_id:
        raise RetrievalScopeError(
            f"knowledge_base_id is required for scoped {scope_label}.",
            details={"require_kb_scope": True},
        )
    clean_source_ids = [s for s in (source_ids or []) if s]
    with db.session_scope() as session:
        if knowledge_base_id is not None and session.get(KnowledgeBase, knowledge_base_id) is None:
            raise EntityNotFoundError(
                f"Knowledge base '{knowledge_base_id}' not found.",
                details={"knowledge_base_id": knowledge_base_id},
            )
        if clean_source_ids:
            stmt = select(Source).where(Source.id.in_(clean_source_ids))
            rows = list(session.scalars(stmt).all())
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


class LexicalSearchService:
    """Executes KB-scoped BM25 search over SQLite FTS5 with zero ML model loads."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        resource_guard: ResourceGuard | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._guard = resource_guard
        self._lex_repo = LexicalRepository()
        self._hydrator = ResultHydrator(settings=settings, db=db)

    def search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        modalities: list[str] | None = None,
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValidationError("Lexical search query must be a non-empty string.")

        allowed_source_ids = validate_retrieval_scope(
            self._db,
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
            scope_label="lexical retrieval",
        )

        limit = top_k if top_k is not None else self._settings.semantic_search_default_top_k
        if limit < 1 or limit > self._settings.semantic_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.semantic_search_max_top_k}."
            )

        sanitized = sanitize_fts5_query(
            cleaned_query, max_terms=self._settings.lexical_max_query_terms
        )
        if not sanitized.match_expression:
            return {
                "query": cleaned_query,
                "retrieval_mode": "lexical",
                "sanitized_match_expression": "",
                "knowledge_base_id": knowledge_base_id,
                "top_k": limit,
                "total_results": 0,
                "total_candidates": 0,
                "filtered_stale_or_orphaned": 0,
                "partial_results": False,
                "model_version": "fts5-unicode61",
                "collection_name": "chunk_fts_v1",
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "results": [],
            }

        scan_limit = min(
            self._settings.retrieval_max_scan_candidates,
            max(limit * self._settings.hybrid_candidate_multiplier, limit + 15),
        )

        def _run_fts() -> list[Any]:
            with self._db.session_scope() as session:
                return self._lex_repo.search_bm25(
                    session,
                    match_expr=sanitized.match_expression,
                    knowledge_base_id=knowledge_base_id,
                    source_ids=list(allowed_source_ids) if allowed_source_ids else None,
                    modalities=modalities,
                    limit=scan_limit,
                )

        if self._guard is not None:
            with self._guard.inference_admission(is_heavy=False):
                raw_matches = _run_fts()
        else:
            raw_matches = _run_fts()

        bm25_scores = {m.chunk_id: m.bm25_score for m in raw_matches}
        raw_bm25_map = {m.chunk_id: m.raw_bm25 for m in raw_matches}
        matched_ids = [m.chunk_id for m in raw_matches]

        hydrated = self._hydrator.hydrate_chunks_by_ids(
            matched_ids,
            bm25_scores_by_chunk=bm25_scores,
            raw_bm25_by_chunk=raw_bm25_map,
            required_kb_id=knowledge_base_id,
            allowed_source_ids=allowed_source_ids,
            file_types=file_types,
            modalities=modalities,
        )

        results: list[dict[str, Any]] = []
        for cand in hydrated.candidates:
            if min_score is not None and float(cand.get("score") or 0.0) < min_score:
                continue
            cand_copy = dict(cand)
            cand_copy["bm25_rank"] = len(results) + 1
            cand_copy["rank"] = len(results) + 1
            results.append(cand_copy)
            if len(results) >= limit:
                break

        return {
            "query": cleaned_query,
            "retrieval_mode": "lexical",
            "sanitized_match_expression": sanitized.match_expression,
            "knowledge_base_id": knowledge_base_id,
            "top_k": limit,
            "total_results": len(results),
            "total_candidates": len(raw_matches),
            "filtered_stale_or_orphaned": hydrated.filtered_count,
            "partial_results": False,
            "model_version": "fts5-unicode61",
            "collection_name": "chunk_fts_v1",
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "results": results,
        }
