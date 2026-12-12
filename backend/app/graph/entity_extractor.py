"""Deterministic CPU-only entity extraction and cross-source canonicalization."""

from __future__ import annotations

import re

from backend.app.graph.contracts import EntityType, ExtractedEntity

_STOP_PHRASES = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "however",
        "therefore",
        "additionally",
        "moreover",
        "furthermore",
        "although",
        "meanwhile",
        "finally",
        "section",
        "chapter",
        "figure",
        "table",
        "page",
        "summary",
        "overview",
        "note",
        "notes",
        "warning",
        "error",
        "document",
    }
)

_IDENTIFIER_PATTERNS = (
    # Technical fault / SKU / CVE / hex / schema migration IDs
    re.compile(r"\bCVE-\d{4}-\d{3,6}\b"),
    re.compile(r"\b0x[0-9A-Fa-f]{4,16}\b"),
    re.compile(r"\b[A-Z]{2,8}(?:[-_][A-Z0-9]{1,10})+\b"),
    re.compile(r"\b\d{4}_[a-z][a-z0-9_]{3,40}\b"),
    re.compile(r"\bv\d+\.\d+(?:\.\d+)?\b"),
)

_DATE_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|"
        r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}(?:,\s*\d{4})?\b"
    ),
    re.compile(r"\bQ[1-4]\s+\d{4}\b"),
)

_DOC_NOUNS = (
    r"Architecture|Specification|Overview|Documentation|Topology|Report|Guide|Notes|Summary"
)
_PROJECT_RE = re.compile(
    rf"\b(?:Project|Initiative|Operation|Program|Codename)[ \t]+"
    rf"((?!(?:{_DOC_NOUNS})\b)[A-Z][A-Za-z0-9-]*"
    rf"(?:[ \t]+(?!(?:{_DOC_NOUNS})\b)[A-Z0-9][A-Za-z0-9-]*){{0,1}})\b"
)

_ORG_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&-]+(?:[ \t]+[A-Z][A-Za-z0-9&-]+){0,3}[ \t]+"
    r"(?:Corp|Corporation|Inc|LLC|Ltd|GmbH|Labs|Systems|Foundation|Institute|"
    r"Group|Technologies|Dynamics|Networks|University|Consortium))\b"
)

_ORG_CONTEXT_RE = re.compile(
    r"\b(?:works[ \t]+at|employed[ \t]+by|employed[ \t]+at|joined)[ \t]+"
    r"([A-Z][A-Za-z0-9&-]+(?:[ \t]+[A-Z][A-Za-z0-9&-]+){0,3})\b"
)

_LOCATION_RE = re.compile(
    r"\b(?:located[ \t]+in|based[ \t]+in|headquartered[ \t]+in|deployed[ \t]+in)[ \t]+"
    r"([A-Z][A-Za-z-]+(?:[ \t]+[A-Z][A-Za-z-]+){0,2})\b"
)
_SECTOR_LOC_RE = re.compile(
    r"\b((?:Sector|Zone|Facility|Campus|Region|Building|Site)[ \t-][A-Z0-9][A-Za-z0-9-]*)\b"
)

_PERSON_HONORIFIC_RE = re.compile(
    r"\b(?:Dr\.|Prof\.|Mr\.|Ms\.|Mrs\.|Eng\.)[ \t]+([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){1,2})\b"
)
_PERSON_ACTION_RE = re.compile(
    r"\b([A-Z][a-z]{1,20}[ \t]+[A-Z][a-z]{1,20})[ \t]+"
    r"(?:works[ \t]+at|authored|wrote|designed|created|leads|built|maintains)\b"
)
_AUTHORED_BY_PERSON_RE = re.compile(
    r"\b(?:authored[ \t]+by|written[ \t]+by|created[ \t]+by|designed[ \t]+by)[ \t]+"
    r"([A-Z][a-z]{1,20}(?:[ \t]+[A-Z][a-z]{1,20}){1,2})\b"
)

_EVENT_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9-]+[ \t]+){1,3}"
    r"(?:Summit|Incident|Conference|Outage|Audit|Symposium|Workshop|Migration|Sprint))\b"
)

_KNOWN_TECH = frozenset(
    {
        "NEXUS",
        "SQLite",
        "Qdrant",
        "FastAPI",
        "PyTorch",
        "Transformers",
        "MiniLM",
        "Whisper",
        "CLIP",
        "Tesseract",
        "PyAV",
        "PyMuPDF",
        "FTS5",
        "BM25",
        "SQLAlchemy",
        "Alembic",
        "Pillow",
        "Gemini",
    }
)

_TECH_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9-]*(?:[ \t]+[A-Z0-9][A-Za-z0-9-]*){0,2}[ \t]+"
    r"(?:Engine|Module|System|Platform|Service|Framework|Database|Server|Store|"
    r"Router|Pipeline|Model|Protocol|Gateway|Controller|Sensor|Valve|Turbine|"
    r"Kernel|Node|Cluster|Index|Registry|Bus|Adapter|Processor))\b"
)

# Catches two-token uppercase/single-letter code systems like "Engine X", "Module Z", "Valve V9"
_TECH_PREFIX_CODE_RE = re.compile(
    r"\b((?:Engine|Module|Service|Subsystem|Component|Gateway|Sensor|Valve|Node|"
    r"Router|Model|Agent|Unit|Worker|Cluster|Protocol|Schema)[ \t]+[A-Z0-9][A-Za-z0-9-]{0,12})\b"
)

_ALIAS_PAREN_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9-]*(?:[ \t]+[A-Z][A-Za-z0-9-]*){1,4})[ \t]*\(([A-Z0-9][A-Z0-9-]{1,15})\)"
)

_TITLE_PHRASE_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[ \t]+[A-Z][A-Za-z0-9-]+){1,3})\b")


def normalize_entity_key(text: str, *, entity_type: EntityType | None = None) -> str:
    """Produce a deterministic canonical key preserving technical hyphenation for identifiers."""
    cleaned = (text or "").strip().strip(".,;:!?\"'()[]{}")
    cleaned = re.sub(r"'s\b", "", cleaned, flags=re.I)
    if entity_type in (EntityType.IDENTIFIER, EntityType.DATE) or re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", cleaned
    ):
        return re.sub(r"\s+", "-", cleaned).lower()
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.I)
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()


def _clean_surface(surface: str) -> str:
    s = re.sub(r"\s+", " ", (surface or "").strip().strip(".,;:!?\"'()[]{}"))
    s = re.sub(r"'s\b", "", s, flags=re.I)
    return s.strip()


class EntityExtractor:
    """Deterministic zero-neural local entity extractor and canonicalizer."""

    def extract(self, text: str) -> list[ExtractedEntity]:
        """Extract non-overlapping typed entities with character offsets cleanly."""
        raw = text or ""
        if not raw.strip():
            return []

        alias_by_name_norm: dict[str, list[str]] = {}
        for m in _ALIAS_PAREN_RE.finditer(raw):
            full_name = _clean_surface(m.group(1))
            abbr = _clean_surface(m.group(2))
            if full_name and abbr:
                alias_by_name_norm.setdefault(normalize_entity_key(full_name), []).append(abbr)

        # (priority, span_len, start, end, entity_type, surface, confidence)
        candidates: list[tuple[int, int, int, int, EntityType, str, float]] = []

        def _add(
            start: int,
            end: int,
            surface: str,
            etype: EntityType,
            priority: int,
            conf: float,
        ) -> None:
            surf = _clean_surface(surface)
            if not surf or len(surf) < 2:
                return
            if surf.lower() in _STOP_PHRASES:
                return
            candidates.append((priority, len(surf), start, end, etype, surf, conf))

        for pat in _IDENTIFIER_PATTERNS:
            for m in pat.finditer(raw):
                _add(m.start(), m.end(), m.group(0), EntityType.IDENTIFIER, 95, 0.94)

        for pat in _DATE_PATTERNS:
            for m in pat.finditer(raw):
                _add(m.start(), m.end(), m.group(0), EntityType.DATE, 92, 0.92)

        for m in _PROJECT_RE.finditer(raw):
            _add(m.start(), m.end(), m.group(0), EntityType.PROJECT, 90, 0.91)

        for m in _ORG_SUFFIX_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.ORGANIZATION, 88, 0.90)

        for m in _ORG_CONTEXT_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.ORGANIZATION, 86, 0.86)

        for m in _PERSON_HONORIFIC_RE.finditer(raw):
            _add(m.start(), m.end(), m.group(0), EntityType.PERSON, 89, 0.91)

        for m in _AUTHORED_BY_PERSON_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.PERSON, 85, 0.87)

        for m in _PERSON_ACTION_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.PERSON, 84, 0.86)

        for m in _LOCATION_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.LOCATION, 85, 0.87)

        for m in _SECTOR_LOC_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.LOCATION, 83, 0.85)

        for m in _EVENT_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.EVENT, 82, 0.85)

        for m in _TECH_PREFIX_CODE_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.TECHNOLOGY, 87, 0.90)

        for m in _TECH_SUFFIX_RE.finditer(raw):
            _add(m.start(1), m.end(1), m.group(1), EntityType.TECHNOLOGY, 80, 0.86)

        for tok in _KNOWN_TECH:
            for m in re.finditer(rf"\b{re.escape(tok)}\b", raw):
                _add(m.start(), m.end(), m.group(0), EntityType.TECHNOLOGY, 78, 0.88)

        for m in _TITLE_PHRASE_RE.finditer(raw):
            phrase = _clean_surface(m.group(1))
            if phrase.split()[0].lower() in _STOP_PHRASES:
                continue
            _add(m.start(1), m.end(1), phrase, EntityType.CONCEPT, 50, 0.72)

        # Resolve overlapping spans: highest priority, longest span, earliest offset
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        chosen: list[tuple[int, int, EntityType, str, float]] = []
        occupied: list[tuple[int, int]] = []
        for _prio, _slen, s_off, e_off, etype, surf, conf in candidates:
            if any(not (e_off <= o_start or s_off >= o_end) for o_start, o_end in occupied):
                continue
            occupied.append((s_off, e_off))
            chosen.append((s_off, e_off, etype, surf, conf))

        chosen.sort(key=lambda item: item[0])
        out: list[ExtractedEntity] = []
        for s_off, e_off, etype, surf, conf in chosen:
            norm = normalize_entity_key(surf, entity_type=etype)
            if not norm or norm in _STOP_PHRASES:
                continue
            aliases = list(dict.fromkeys([surf, *alias_by_name_norm.get(norm, [])]))
            out.append(
                ExtractedEntity(
                    canonical_name=surf,
                    normalized_key=norm,
                    entity_type=etype,
                    surface_form=surf,
                    char_start=s_off,
                    char_end=e_off,
                    confidence=conf,
                    aliases=aliases,
                )
            )
        return out

    def extract_query_candidates(self, query: str) -> list[str]:
        """Extract normalized seed lookup keys from a natural-language user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            return []
        keys: list[str] = []
        for ent in self.extract(cleaned):
            keys.append(ent.normalized_key)
        # Also include n-grams (3, 2, 1 words) excluding common question stopwords for recall
        q_stop = _STOP_PHRASES | {
            "what",
            "which",
            "who",
            "where",
            "when",
            "why",
            "how",
            "does",
            "did",
            "is",
            "are",
            "was",
            "were",
            "use",
            "uses",
            "using",
            "depend",
            "depends",
            "connect",
            "connected",
            "relate",
            "related",
            "between",
            "and",
            "for",
            "from",
            "with",
            "show",
            "find",
            "list",
            "tell",
            "me",
            "about",
            "in",
            "on",
            "of",
            "to",
        }
        raw_tokens = [t.strip(".,;:!?\"'()[]{}") for t in cleaned.split()]
        tokens = [t for t in raw_tokens if t and t.lower() not in q_stop]
        for n in (3, 2):
            for i in range(max(0, len(tokens) - n + 1)):
                ngram = normalize_entity_key(" ".join(tokens[i : i + n]))
                if ngram and ngram not in keys:
                    keys.append(ngram)
        for tok in tokens:
            if len(tok) >= 3:
                nk = normalize_entity_key(tok)
                if nk and nk not in keys:
                    keys.append(nk)
                # Preserve dashed identifier lower variant too
                dk = tok.lower()
                if dk not in keys:
                    keys.append(dk)
        return keys[:24]
