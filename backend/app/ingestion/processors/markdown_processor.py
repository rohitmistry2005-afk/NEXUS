"""Markdown (.md, .markdown) structural processor without external fetching or HTML execution."""

from __future__ import annotations

import re
from pathlib import Path

from backend.app.core.exceptions import EmptyDocumentError, ExtractionLimitExceededError
from backend.app.ingestion.contracts import ExtractedContentUnit, ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.ingestion.validator import decode_text_bytes

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+)$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def _extract_links(text: str) -> list[dict[str, str]]:
    return [{"text": m.group(1), "url": m.group(2)} for m in _LINK_RE.finditer(text)]


class MarkdownDocumentProcessor(BaseDocumentProcessor):
    """Extracts Markdown headings, paragraphs, lists, fenced code blocks, tables, and links."""

    document_type = "markdown"
    supported_extensions = (".md", ".markdown")
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        raw_bytes = file_path.read_bytes()
        decoded, encoding = decode_text_bytes(raw_bytes)
        lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        total_lines = len(lines)

        units: list[ExtractedContentUnit] = []
        heading_stack: list[tuple[int, str]] = []
        seq = 0
        total_bytes = 0

        def _append_unit(
            *,
            unit_type: str,
            raw_text: str,
            line_start: int,
            line_end: int,
            preserve_formatting: bool = False,
            extra_meta: dict | None = None,
        ) -> None:
            nonlocal seq, total_bytes
            norm = normalize_text(raw_text, preserve_formatting=preserve_formatting)
            if not norm:
                return
            total_bytes += len(norm.encode("utf-8"))
            if total_bytes > ctx.settings.max_extracted_text_bytes:
                raise ExtractionLimitExceededError(
                    "Extracted Markdown text exceeds per-document byte limit."
                )
            if seq >= ctx.settings.max_content_units_per_source:
                raise ExtractionLimitExceededError(
                    "Extracted Markdown unit count exceeds per-source limit."
                )
            meta = {
                "processor": "markdown",
                "processor_version": self.processor_version,
                "encoding": encoding,
            }
            links = _extract_links(raw_text) if not preserve_formatting else []
            if links:
                meta["links"] = links
            if extra_meta:
                meta.update(extra_meta)

            units.append(
                ExtractedContentUnit(
                    unit_type=unit_type,
                    sequence_index=seq,
                    raw_text=raw_text,
                    normalized_text=norm,
                    line_start=line_start,
                    line_end=line_end,
                    heading_path=[h[1] for h in heading_stack],
                    metadata=meta,
                    extraction_status="COMPLETE",
                    processor_version=self.processor_version,
                )
            )
            seq += 1

        i = 0
        while i < total_lines:
            ctx.check_cancelled()
            line = lines[i]
            line_num = i + 1

            # 1. Fenced code block
            fence_m = _FENCE_RE.match(line)
            if fence_m:
                fence_marker = fence_m.group(1)[0]
                fence_len = len(fence_m.group(1))
                lang = fence_m.group(2).strip()
                code_lines: list[str] = []
                start_ln = line_num
                i += 1
                while i < total_lines:
                    cur = lines[i]
                    close_m = _FENCE_RE.match(cur)
                    if (
                        close_m
                        and close_m.group(1)[0] == fence_marker
                        and len(close_m.group(1)) >= fence_len
                        and not close_m.group(2).strip()
                    ):
                        i += 1
                        break
                    code_lines.append(cur)
                    i += 1
                _append_unit(
                    unit_type="code_block",
                    raw_text="\n".join(code_lines),
                    line_start=start_ln,
                    line_end=min(i, total_lines),
                    preserve_formatting=True,
                    extra_meta={"language": lang or None},
                )
                continue

            # 2. Blank line
            if not line.strip():
                i += 1
                continue

            # 3. ATX Heading
            head_m = _ATX_HEADING_RE.match(line)
            if head_m:
                level = len(head_m.group(1))
                title = head_m.group(2).strip()
                heading_stack = [h for h in heading_stack if h[0] < level]
                heading_stack.append((level, title))
                _append_unit(
                    unit_type="heading",
                    raw_text=title,
                    line_start=line_num,
                    line_end=line_num,
                    extra_meta={"heading_level": level},
                )
                i += 1
                continue

            # 4. Markdown table (pipe-delimited block with separator row)
            if (
                "|" in line
                and i + 1 < total_lines
                and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1])
            ):
                table_lines: list[str] = [line]
                start_ln = line_num
                i += 1
                while i < total_lines and "|" in lines[i] and lines[i].strip():
                    # Skip pure separator row for cleaner text while preserving header + data rows
                    if not re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i]):
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        table_lines.append(" | ".join(cells))
                    i += 1
                # Format header row cleanly too
                header_cells = [c.strip() for c in table_lines[0].strip().strip("|").split("|")]
                table_lines[0] = " | ".join(header_cells)
                _append_unit(
                    unit_type="table",
                    raw_text="\n".join(table_lines),
                    line_start=start_ln,
                    line_end=i,
                    preserve_formatting=True,
                )
                continue

            # 5. List block
            if _LIST_ITEM_RE.match(line):
                list_lines: list[str] = []
                start_ln = line_num
                while i < total_lines and _LIST_ITEM_RE.match(lines[i]):
                    list_lines.append(lines[i].strip())
                    i += 1
                _append_unit(
                    unit_type="list_item",
                    raw_text="\n".join(list_lines),
                    line_start=start_ln,
                    line_end=i,
                )
                continue

            # 6. Paragraph block until blank line or block starter
            para_lines: list[str] = []
            start_ln = line_num
            while i < total_lines:
                cur = lines[i]
                if (
                    not cur.strip()
                    or _ATX_HEADING_RE.match(cur)
                    or _FENCE_RE.match(cur)
                    or _LIST_ITEM_RE.match(cur)
                ):
                    break
                para_lines.append(cur)
                i += 1
            _append_unit(
                unit_type="paragraph",
                raw_text="\n".join(para_lines),
                line_start=start_ln,
                line_end=i,
            )
            ctx.report_work(min(i, total_lines), total_lines)

        ctx.report_work(total_lines, total_lines)
        if not units:
            raise EmptyDocumentError("Markdown document contains no extractable content.")

        doc_title = next(
            (u.normalized_text for u in units if u.unit_type == "heading"), None
        )
        return ExtractionResult(
            source_id=source_id,
            document_type="markdown",
            document_metadata={
                "encoding": encoding,
                "line_count": total_lines,
                **({"title": doc_title} if doc_title else {}),
            },
            units=units,
            page_count=None,
            ocr_required=False,
            ocr_pages=[],
            extraction_completeness="COMPLETE",
            warnings=[],
            stats={
                "line_count": total_lines,
                "unit_count": len(units),
                "extracted_text_bytes": total_bytes,
            },
        )
