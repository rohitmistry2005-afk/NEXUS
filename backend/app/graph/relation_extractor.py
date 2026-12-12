"""Deterministic sentence-level directional relationship extractor."""

from __future__ import annotations

import re

from backend.app.graph.contracts import (
    EntityType,
    ExtractedEntity,
    ExtractedRelation,
    RelationType,
)

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])(?<!Dr\.)(?<!Prof\.)(?<!Mr\.)(?<!Ms\.)(?<!Mrs\.)(?<!Eng\.)\s+|\n+"
)

# Ordered (compiled pattern, RelationType, reverse_direction, confidence)
_RELATION_RULES: tuple[tuple[re.Pattern[str], RelationType, bool, float], ...] = (
    (
        re.compile(r"\b(?:works\s+at|employed\s+at|employed\s+by|joined)\b", re.I),
        RelationType.WORKS_AT,
        False,
        0.92,
    ),
    (
        re.compile(
            r"\b(?:is\s+(?:a\s+)?part\s+of|part\s+of|component\s+of|belongs\s+to|subsystem\s+of)\b",
            re.I,
        ),
        RelationType.PART_OF,
        False,
        0.90,
    ),
    (
        re.compile(r"\b(?:contains|includes|comprises)\b", re.I),
        RelationType.PART_OF,
        True,
        0.84,
    ),
    (
        re.compile(r"\b(?:depends\s+on|relies\s+on|requires|backed\s+by)\b", re.I),
        RelationType.DEPENDS_ON,
        False,
        0.91,
    ),
    (
        re.compile(
            r"\b(?:uses|utilizes|leverages|powered\s+by|runs\s+on|built\s+(?:with|on))\b",
            re.I,
        ),
        RelationType.USES,
        False,
        0.90,
    ),
    (
        re.compile(r"\b(?:used\s+by|utilized\s+by)\b", re.I),
        RelationType.USES,
        True,
        0.87,
    ),
    (
        re.compile(
            r"\b(?:authored\s+by|written\s+by|created\s+by|designed\s+by|published\s+by)\b",
            re.I,
        ),
        RelationType.AUTHORED_BY,
        False,
        0.91,
    ),
    (
        re.compile(r"\b(?:authored|wrote|designed|created)\b", re.I),
        RelationType.AUTHORED_BY,
        True,
        0.88,
    ),
    (
        re.compile(
            r"\b(?:references|cites|links\s+to|mentions|refers\s+to|documented\s+in)\b",
            re.I,
        ),
        RelationType.REFERENCES,
        False,
        0.86,
    ),
    (
        re.compile(
            r"\b(?:occurred\s+on|happened\s+on|scheduled\s+on|released\s+on|started\s+on)\b",
            re.I,
        ),
        RelationType.OCCURRED_ON,
        False,
        0.89,
    ),
    (
        re.compile(
            r"\b(?:located\s+in|based\s+in|headquartered\s+in|deployed\s+in|hosted\s+in)\b",
            re.I,
        ),
        RelationType.LOCATED_IN,
        False,
        0.90,
    ),
)


class RelationExtractor:
    """Extracts typed directional relations & bounded sentence co-occurrences."""

    def extract(
        self,
        text: str,
        entities: list[ExtractedEntity],
        *,
        max_relations: int = 25,
    ) -> list[ExtractedRelation]:
        raw = text or ""
        if not raw.strip() or len(entities) < 2:
            return []

        results: list[ExtractedRelation] = []
        seen_keys: set[tuple[str, str, str, str, str]] = set()

        def _append_rel(
            src: ExtractedEntity,
            tgt: ExtractedEntity,
            rtype: RelationType,
            snippet: str,
            conf: float,
        ) -> None:
            if len(results) >= max_relations:
                return
            if (
                src.normalized_key == tgt.normalized_key
                and src.entity_type == tgt.entity_type
            ):
                return
            key = (
                src.normalized_key,
                src.entity_type.value,
                tgt.normalized_key,
                tgt.entity_type.value,
                rtype.value,
            )
            if key in seen_keys:
                return
            seen_keys.add(key)
            results.append(
                ExtractedRelation(
                    source_normalized_key=src.normalized_key,
                    source_entity_type=src.entity_type,
                    source_canonical_name=src.canonical_name,
                    target_normalized_key=tgt.normalized_key,
                    target_entity_type=tgt.entity_type,
                    target_canonical_name=tgt.canonical_name,
                    relation_type=rtype,
                    evidence_snippet=snippet[:500],
                    confidence=conf,
                )
            )

        # Compute sentence spans so offsets align strictly with ExtractedEntity offsets
        sentence_spans: list[tuple[int, int, str]] = []
        cursor = 0
        for part in _SENTENCE_SPLIT_RE.split(raw):
            if not part.strip():
                cursor = raw.find(part, cursor) + len(part)
                continue
            idx = raw.find(part, cursor)
            if idx < 0:
                continue
            sentence_spans.append((idx, idx + len(part), part.strip()))
            cursor = idx + len(part)

        for s_start, s_end, sent_text in sentence_spans:
            if len(results) >= max_relations:
                break
            sent_ents = [
                e for e in entities if e.char_start >= s_start and e.char_end <= s_end
            ]
            if len(sent_ents) < 2:
                continue

            matched_typed_in_sentence = False
            for i in range(len(sent_ents) - 1):
                e1 = sent_ents[i]
                for j in range(i + 1, min(len(sent_ents), i + 3)):
                    e2 = sent_ents[j]
                    # Only bridge across an intervening entity for simple coordination ("and" / ",")
                    if j > i + 1:
                        mid = raw[sent_ents[i + 1].char_end : e2.char_start]
                        if not re.fullmatch(r"\s*(?:,|and|&)\s*", mid, re.I):
                            continue
                        between = raw[e1.char_end : sent_ents[i + 1].char_start]
                    else:
                        between = raw[e1.char_end : e2.char_start]
                    if len(between) > 100:
                        continue
                    matched_rule = False
                    for pat, rtype, reverse, conf in _RELATION_RULES:
                        if pat.search(between):
                            if reverse:
                                _append_rel(e2, e1, rtype, sent_text, conf)
                            else:
                                _append_rel(e1, e2, rtype, sent_text, conf)
                            matched_rule = True
                            matched_typed_in_sentence = True
                            break
                    if not matched_rule and e2.entity_type == EntityType.DATE:
                        if re.search(r"\b(?:on|during|in)\b", between, re.I):
                            _append_rel(e1, e2, RelationType.OCCURRED_ON, sent_text, 0.82)
                            matched_typed_in_sentence = True
                    elif (
                        not matched_rule
                        and e2.entity_type == EntityType.LOCATION
                        and re.search(r"\b(?:in|at|near)\b", between, re.I)
                    ):
                        _append_rel(e1, e2, RelationType.LOCATED_IN, sent_text, 0.80)
                        matched_typed_in_sentence = True

            # Bounded adjacent co-occurrence if no explicit verb predicate matched in the sentence
            if not matched_typed_in_sentence:
                for i in range(min(len(sent_ents) - 1, 3)):
                    _append_rel(
                        sent_ents[i],
                        sent_ents[i + 1],
                        RelationType.RELATED_TO,
                        sent_text,
                        0.68,
                    )

        return results
