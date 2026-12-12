"""Deterministic linguistic and structural query feature extraction (zero ML load)."""

from __future__ import annotations

import re

from backend.app.routing.contracts import ExtractedQueryFeatures

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_HYPHEN_CODE_RE = re.compile(
    r"\b(?:[A-Za-z]{1,8}[-_][A-Za-z0-9]{1,8}(?:[-_./][A-Za-z0-9]{1,12})*"
    r"|0x[0-9A-Fa-f]{4,}|CVE-\d{4}-\d{3,6})\b"
)
_ALNUM_CODE_RE = re.compile(r"\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{3,}\b")
_CLOCK_RE = re.compile(r"\b(?:\d{1,2}:)?\d{1,2}:\d{2}\b")
_CLAUSE_SPLIT_RE = re.compile(r"(?:[;,]|\band\b|\bor\b|\bthen\b|\bwhile\b|\bwhereas\b)", re.I)

_MATH_AGG_CUES = frozenset(
    {
        "sum",
        "total",
        "totals",
        "average",
        "avg",
        "mean",
        "median",
        "min",
        "minimum",
        "max",
        "maximum",
        "highest",
        "lowest",
        "count",
        "percentage",
        "percent",
        "ratio",
        "calculate",
        "compute",
        "aggregate",
        "grouped",
        "revenue",
        "sales",
        "budget",
        "variance",
        "spreadsheet",
        "csv",
        "xlsx",
        "tsv",
        "table",
        "tables",
        "rows",
        "row",
        "column",
        "columns",
        "ledger",
        "kpi",
    }
)
_MATH_PHRASES = ("group by", "how many", "how much", "sum of", "total of", "average of")

_TEMPORAL_CUES = frozenset(
    {
        "timestamp",
        "timestamps",
        "minute",
        "minutes",
        "second",
        "seconds",
        "duration",
        "timeline",
        "earliest",
        "latest",
        "when",
    }
)
_TEMPORAL_PHRASES = ("first minute", "between ", "at what time", "which timestamp")

_VISUAL_CUES = frozenset(
    {
        "image",
        "images",
        "photo",
        "photos",
        "picture",
        "pictures",
        "screenshot",
        "screenshots",
        "diagram",
        "diagrams",
        "flowchart",
        "flowcharts",
        "chart",
        "charts",
        "figure",
        "figures",
        "illustration",
        "schematic",
        "schematics",
        "scanned",
        "scan",
        "visual",
        "thumbnail",
        "blueprint",
        "png",
        "jpg",
        "jpeg",
        "webp",
        "color",
        "rectangle",
    }
)

_AUDIO_CUES = frozenset(
    {
        "audio",
        "podcast",
        "podcasts",
        "recording",
        "recordings",
        "voice",
        "spoken",
        "speaker",
        "speakers",
        "said",
        "say",
        "transcript",
        "transcripts",
        "voicemail",
        "briefing",
        "interview",
        "wav",
        "mp3",
        "flac",
        "m4a",
        "ogg",
        "microphone",
    }
)

_VIDEO_CUES = frozenset(
    {
        "video",
        "videos",
        "frame",
        "frames",
        "keyframe",
        "keyframes",
        "scene",
        "scenes",
        "slide",
        "slides",
        "footage",
        "webcam",
        "subtitle",
        "subtitles",
        "mp4",
        "mov",
        "mkv",
        "webm",
        "on-screen",
        "onscreen",
    }
)
_VIDEO_PHRASES = ("on screen", "in the video", "video clip", "shown at", "appears in frame")

_COMPARATIVE_CUES = frozenset(
    {
        "compare",
        "comparison",
        "contrast",
        "difference",
        "differences",
        "differ",
        "versus",
        "vs",
        "correlate",
        "reconcile",
        "combine",
        "synthesize",
        "synthesis",
        "tradeoff",
        "tradeoffs",
        "relationship",
        "both",
    }
)

_FACTUAL_STARTERS = (
    "what is ",
    "who is ",
    "where is ",
    "when was ",
    "which ",
    "define ",
    "what's ",
)
_SEMANTIC_PHRASES = (
    "how does ",
    "why does ",
    "why do ",
    "explain ",
    "describe ",
    "architecture ",
    "mechanism ",
    "purpose of ",
    "overview of ",
    "work internally",
)


class QueryFeatureExtractor:
    """Extracts structured linguistic, code, math, temporal, and modality features."""

    def extract(self, query: str) -> ExtractedQueryFeatures:
        raw = (query or "").strip()
        low = raw.lower()
        tokens = _TOKEN_RE.findall(raw)
        low_words = [t.lower().strip(".,?!:;()[]\"'") for t in tokens if t.strip(".,?!:;()[]\"'")]
        word_set = set(low_words)

        identifiers: list[str] = []
        seen_ids: set[str] = set()
        for pat in (_HYPHEN_CODE_RE, _ALNUM_CODE_RE):
            for match in pat.finditer(raw):
                tok = match.group(0)
                if _CLOCK_RE.fullmatch(tok):
                    continue
                norm = tok.lower()
                if norm not in seen_ids:
                    seen_ids.add(norm)
                    identifiers.append(tok)

        uppercase_acronyms = [
            t.strip(".,?!:;()[]\"'")
            for t in tokens
            if len(t.strip(".,?!:;()[]\"'")) >= 3
            and t.strip(".,?!:;()[]\"'").isalpha()
            and t.strip(".,?!:;()[]\"'").isupper()
            and t.strip(".,?!:;()[]\"'").lower() not in {"and", "the", "for", "are", "how", "why"}
        ]
        numeric_tokens = [t for t in low_words if t.isdigit()]

        math_hits = len(word_set & _MATH_AGG_CUES) + sum(
            1 for p in _MATH_PHRASES if p in low
        )
        has_clock = bool(_CLOCK_RE.search(raw))
        has_temporal = has_clock or bool(word_set & _TEMPORAL_CUES) or any(
            p in low for p in _TEMPORAL_PHRASES
        )
        has_visual = bool(word_set & _VISUAL_CUES)
        has_audio = bool(word_set & _AUDIO_CUES)
        has_video = bool(word_set & _VIDEO_CUES) or any(p in low for p in _VIDEO_PHRASES)
        has_comp = bool(word_set & _COMPARATIVE_CUES) or (
            " between " in f" {low} " and not has_clock and " and " in f" {low} "
        )
        has_factual = any(low.startswith(p) for p in _FACTUAL_STARTERS) or any(
            k in word_set for k in ("version", "port", "limit", "threshold", "default", "path")
        )
        has_semantic = any(p in low for p in _SEMANTIC_PHRASES)

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c.strip()]
        return ExtractedQueryFeatures(
            token_count=len(low_words),
            char_count=len(raw),
            clause_count=max(1, len(clauses)),
            has_exact_identifier=bool(identifiers),
            identifier_count=len(identifiers),
            has_math_or_aggregation=math_hits > 0,
            math_keyword_count=math_hits,
            has_temporal_cue=has_temporal,
            has_clock_timestamp=has_clock,
            has_visual_cue=has_visual,
            has_audio_cue=has_audio,
            has_video_cue=has_video,
            has_comparative_cue=has_comp,
            has_factual_wh_cue=has_factual,
            has_semantic_how_why_cue=has_semantic,
            uppercase_acronym_count=len(uppercase_acronyms),
            numeric_token_count=len(numeric_tokens),
            question_mark_count=raw.count("?"),
            matched_identifiers=tuple(identifiers[:8]),
        )
