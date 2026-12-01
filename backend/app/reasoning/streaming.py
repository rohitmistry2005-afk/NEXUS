"""Validated Server-Sent Events (SSE) streamer for NEXUS RAG chat generation."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import Request

from backend.app.core.exceptions import GenerationCancelledError, NexusError
from backend.app.core.privacy import sanitize_secret_text
from backend.app.services.generation_manager import GenerationManager


def format_sse_event(
    *,
    event: str,
    request_id: str,
    sequence: int,
    payload: dict[str, Any],
) -> str:
    body = {
        "event": event,
        "request_id": request_id,
        "sequence": sequence,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "payload": payload,
    }
    return f"event: {event}\ndata: {json.dumps(body, default=str)}\n\n"


async def stream_rag_events(
    *,
    request: Request,
    generation_manager: GenerationManager,
    chat_kwargs: dict[str, Any],
) -> AsyncIterator[str]:
    """Stream progress events followed by validated answer/citations or single terminal event."""
    req_id = str(chat_kwargs["request_id"])
    cancel_ev = threading.Event()
    progress_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
    seq = 1
    terminal_sent = False

    yield format_sse_event(
        event="start",
        request_id=req_id,
        sequence=seq,
        payload={"knowledge_base_id": chat_kwargs["knowledge_base_id"]},
    )
    seq += 1

    def _on_progress(stage: str, meta: dict[str, Any]) -> None:
        stage_map = {
            "RETRIEVING": "retrieval_started",
            "RETRIEVAL_COMPLETED": "retrieval_completed",
            "BUILDING_CONTEXT": "context_ready",
            "CONTEXT_READY": "context_ready",
            "GENERATING": "generation_started",
            "VALIDATING": "validation_started",
        }
        ev_name = stage_map.get(stage)
        if ev_name:
            progress_q.put((ev_name, meta))

    result_holder: list[dict[str, Any]] = []
    err_holder: list[BaseException] = []
    done_ev = threading.Event()

    def _worker() -> None:
        try:
            res = generation_manager.execute_chat(
                **chat_kwargs,
                external_cancel_event=cancel_ev,
                progress_cb=_on_progress,
            )
            result_holder.append(res)
        except BaseException as exc:
            err_holder.append(exc)
        finally:
            done_ev.set()

    worker = threading.Thread(target=_worker, name=f"nexus-sse-{req_id[:8]}", daemon=False)
    worker.start()

    try:
        while not done_ev.is_set() or not progress_q.empty():
            if await request.is_disconnected():
                cancel_ev.set()
                break

            try:
                ev_name, meta = progress_q.get_nowait()
                yield format_sse_event(
                    event=ev_name,
                    request_id=req_id,
                    sequence=seq,
                    payload=meta,
                )
                seq += 1
            except queue.Empty:
                await asyncio.sleep(0.02)

        worker.join(timeout=2.0)

        if cancel_ev.is_set() and not result_holder and not err_holder:
            terminal_sent = True
            yield format_sse_event(
                event="cancelled",
                request_id=req_id,
                sequence=seq,
                payload={"reason": "Client disconnected"},
            )
            return

        if err_holder:
            exc = err_holder[0]
            terminal_sent = True
            if isinstance(exc, GenerationCancelledError):
                yield format_sse_event(
                    event="cancelled",
                    request_id=req_id,
                    sequence=seq,
                    payload={"error_code": exc.error_code, "message": exc.message},
                )
            elif isinstance(exc, NexusError):
                yield format_sse_event(
                    event="error",
                    request_id=req_id,
                    sequence=seq,
                    payload={
                        "error_code": exc.error_code,
                        "message": sanitize_secret_text(exc.message),
                    },
                )
            else:
                yield format_sse_event(
                    event="error",
                    request_id=req_id,
                    sequence=seq,
                    payload={
                        "error_code": "STREAM_GENERATION_FAILED",
                        "message": sanitize_secret_text(str(exc)),
                    },
                )
            return

        if result_holder:
            res = result_holder[0]
            # Deliver validated answer text only AFTER structural grounding passed
            answer_text = res["answer"]
            chunk_step = 180
            for start in range(0, len(answer_text), chunk_step):
                if await request.is_disconnected():
                    cancel_ev.set()
                    return
                yield format_sse_event(
                    event="text_delta",
                    request_id=req_id,
                    sequence=seq,
                    payload={"delta": answer_text[start : start + chunk_step]},
                )
                seq += 1

            for cit in res.get("citations", []):
                yield format_sse_event(
                    event="citation",
                    request_id=req_id,
                    sequence=seq,
                    payload={
                        "citation_id": cit["citation_id"],
                        "evidence_id": cit["evidence_id"],
                        "source_id": cit["source_id"],
                        "filename": cit["filename"],
                        "page_number": cit.get("page_number"),
                        "excerpt": cit.get("excerpt"),
                    },
                )
                seq += 1

            terminal_event = "abstained" if res["status"] == "ABSTAINED" else "completed"
            terminal_sent = True
            yield format_sse_event(
                event=terminal_event,
                request_id=req_id,
                sequence=seq,
                payload={
                    "conversation_id": res["conversation_id"],
                    "message_id": res["message_id"],
                    "generation_run_id": res["generation_run_id"],
                    "status": res["status"],
                    "provider": res["provider"],
                    "generation_mode": res["generation_mode"],
                    "grounding_status": res["grounding_status"],
                    "external_data_transmitted": res["external_data_transmitted"],
                    "external_transmission_status": res.get("external_transmission_status"),
                    "fallback_reason": res["fallback_reason"],
                    "timings": res["timings"],
                    "usage": res["usage"],
                    "warnings": res["warnings"],
                    "abstention_reason": res.get("abstention_reason"),
                },
            )
    finally:
        if not terminal_sent:
            cancel_ev.set()
