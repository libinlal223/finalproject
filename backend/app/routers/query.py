"""
app/routers/query.py
────────────────────
Multi-agent debate endpoint: POST /api/query
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.llm.base import BaseLLMClient, LLMConfig, build_llm_client, sanitize_error_message
from app.models.schemas import DebateStreamEvent, QueryRequest, QueryResponse
from app.orchestrator.orchestrator import DebateOrchestrator

logger = logging.getLogger(__name__)

router = APIRouter()


def _build_orchestrator(request: QueryRequest, settings: Settings) -> DebateOrchestrator:
    """Instantiate DebateOrchestrator using optional request-level provider override."""
    llm_client: BaseLLMClient | None = None
    if request.llm_provider:
        provider_name = request.llm_provider.value
        model_override = (
            settings.llm_model_id
            or (settings.groq_model_id if provider_name == "groq" else "")
            or (settings.gemini_model_id if provider_name == "gemini" else "")
        )
        config = LLMConfig(
            model_id=model_override,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        llm_client = build_llm_client(provider_name, config)

    return DebateOrchestrator(
        llm_client=llm_client,
        settings=settings,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Run multi-agent debate",
    description=(
        "Submits a user question to the VADER multi-agent system. "
        "The Planner decomposes the problem, Executors generate distinct candidate answers, "
        "evidence is retrieved and verified, the Critic evaluates flaws and contradictions, "
        "revisions are bounded by max_rounds, and the Judge adjudicates the final answer."
    ),
    tags=["debate"],
)
async def submit_query(
    request: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryResponse:
    orchestrator = _build_orchestrator(request, settings)
    return await orchestrator.run_debate(
        query=request.query,
        max_rounds=request.max_rounds,
    )


@router.post(
    "/query/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream multi-agent debate via SSE",
    description=(
        "Streams real-time execution events from the VADER multi-agent debate orchestrator "
        "using Server-Sent Events (text/event-stream) without adding any extra LLM calls."
    ),
    tags=["debate"],
)
async def stream_query(
    request: QueryRequest,
    raw_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    orchestrator = _build_orchestrator(request, settings)

    async def _event_generator():
        queue: asyncio.Queue[DebateStreamEvent | None] = asyncio.Queue()

        async def _on_event(ev: DebateStreamEvent) -> None:
            await queue.put(ev)

        async def _run_pipeline() -> None:
            try:
                await orchestrator.run_debate(
                    query=request.query,
                    max_rounds=request.max_rounds,
                    event_callback=_on_event,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                sanitized = sanitize_error_message(str(exc))
                await queue.put(
                    DebateStreamEvent(
                        event="query_error",
                        status="error",
                        summary=f"Debate stream failed: {sanitized}",
                        data={"error_message": sanitized},
                    )
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_run_pipeline())
        try:
            while True:
                if await raw_request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    if await raw_request.is_disconnected():
                        break
                    yield ": heartbeat\n\n"
                    continue

                if item is None:
                    break

                yield f"event: {item.event}\ndata: {item.model_dump_json()}\n\n"
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
