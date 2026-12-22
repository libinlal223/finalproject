"""
tests/test_sse_streaming.py
───────────────────────────
Tests for VADER Phase 1B: Live Server-Sent Events (SSE) Streaming.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.llm.base import LLMConfig, LLMError, LLMResponse
from app.llm.mock_adapter import MockLLMClient
from app.models.schemas import DebateStatus, RetrievalResponse, RetrievalStatus
from app.orchestrator.orchestrator import DebateOrchestrator
from app.retrieval.service import EvidenceRetrievalService


def _parse_sse_events(raw_body: str) -> list[dict]:
    """Parse SSE text/event-stream frames into JSON dicts."""
    events: list[dict] = []
    for block in raw_body.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        data_lines = [
            line[5:].strip()
            for line in block.splitlines()
            if line.startswith("data:")
        ]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


class TestSSEStreamingEndpoint:
    """Integration tests for POST /api/query/stream and compatibility with POST /api/query."""

    async def test_sse_stream_event_ordering_and_multi_round_delivery(self, client):
        resp = await client.post(
            "/api/query/stream",
            json={"query": "Analyze quantum error correction", "max_rounds": 2},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        events = _parse_sse_events(resp.text)
        names = [e["event"] for e in events]

        assert names[0] == "query_started"
        assert "planner_started" in names
        assert "planner_completed" in names
        assert "executors_started" in names
        assert names.count("executor_completed") == 2
        assert "critic_started" in names
        assert "critic_completed" in names
        assert "round_completed" in names
        assert "revision_started" in names
        assert names.count("revision_completed") == 2
        assert "judge_started" in names
        assert "judge_completed" in names
        assert "telemetry_updated" in names
        assert names[-1] == "query_completed"

        # Verify ordering invariants
        assert names.index("planner_completed") < names.index("executors_started")
        assert names.index("executors_started") < names.index("critic_started")
        assert names.index("judge_completed") < names.index("query_completed")

        final_payload = events[-1]["data"]["response"]
        assert final_payload["query"] == "Analyze quantum error correction"
        assert final_payload["status"] == "completed"
        assert final_payload["rounds_completed"] == 2
        assert final_payload["telemetry"]["api_calls_made"] > 0

    async def test_non_streaming_post_query_still_works(self, client):
        resp = await client.post(
            "/api/query",
            json={"query": "Compatibility check query", "max_rounds": 1},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in {"completed", "converged", "max_rounds"}
        assert data["final_answer"] is not None

    async def test_concurrent_independent_sse_streams_do_not_cross_contaminate(self, client):
        req_a = client.post("/api/query/stream", json={"query": "Topic Alpha", "max_rounds": 1})
        req_b = client.post("/api/query/stream", json={"query": "Topic Beta", "max_rounds": 1})
        resp_a, resp_b = await asyncio.gather(req_a, req_b)

        assert resp_a.status_code == 200
        assert resp_b.status_code == 200

        events_a = _parse_sse_events(resp_a.text)
        events_b = _parse_sse_events(resp_b.text)

        assert events_a[0]["data"]["query"] == "Topic Alpha"
        assert events_b[0]["data"]["query"] == "Topic Beta"
        assert events_a[-1]["data"]["response"]["query"] == "Topic Alpha"
        assert events_b[-1]["data"]["response"]["query"] == "Topic Beta"


class TestSSEOrchestratorCallbacks:
    """Unit tests for orchestrator event emission, concurrency, errors, and zero extra calls."""

    async def test_faster_executor_emits_before_slower_executor(self):
        fast_client = MockLLMClient(LLMConfig(extra={"simulate_latency_ms": 5.0}))
        slow_client = MockLLMClient(LLMConfig(extra={"simulate_latency_ms": 80.0}))

        from app.agents.executor_a import ExecutorAAgent
        from app.agents.executor_b import ExecutorBAgent

        mock_provider = AsyncMock()
        mock_provider.provider_name = lambda: "mock"
        mock_provider.search.return_value = RetrievalResponse(
            query="t", status=RetrievalStatus.EMPTY, items=[], total_results=0
        )

        orchestrator = DebateOrchestrator(
            executor_a=ExecutorAAgent(client=slow_client),
            executor_b=ExecutorBAgent(client=fast_client),
            llm_client=fast_client,
            retrieval_service=EvidenceRetrievalService(provider=mock_provider),
        )
        # Re-assign slow/fast after __init__ since llm_client overrides shared client
        orchestrator._executor_a = ExecutorAAgent(client=slow_client)
        orchestrator._executor_b = ExecutorBAgent(client=fast_client)

        seen: list[str] = []

        async def _cb(ev):
            if ev.event == "executor_completed":
                seen.append(ev.agent)

        await orchestrator.run_debate("Concurrency order test", max_rounds=1, event_callback=_cb)
        assert seen == ["executor_b", "executor_a"]

    async def test_judge_failure_emits_failed_and_query_error_not_completed(self):
        mock_judge = MagicMock()
        mock_judge.client = MockLLMClient(LLMConfig())
        mock_judge.system_prompt = "Judge"
        mock_judge.config = LLMConfig()
        mock_judge.judge = AsyncMock(side_effect=LLMError("Judge provider failed"))

        mock_provider = AsyncMock()
        mock_provider.provider_name = lambda: "mock"
        mock_provider.search.return_value = RetrievalResponse(
            query="t", status=RetrievalStatus.EMPTY, items=[], total_results=0
        )

        orchestrator = DebateOrchestrator(
            judge=mock_judge,
            llm_client=MockLLMClient(LLMConfig()),
            retrieval_service=EvidenceRetrievalService(provider=mock_provider),
        )

        events: list[dict] = []

        async def _cb(ev):
            events.append({"event": ev.event, "status": ev.status})

        resp = await orchestrator.run_debate("Judge failure stream test", max_rounds=1, event_callback=_cb)
        assert resp.status == DebateStatus.ERROR
        assert any(e["event"] == "judge_completed" and e["status"] == "failed" for e in events)
        assert any(e["event"] == "query_error" for e in events)
        assert not any(e["event"] == "query_completed" for e in events)

    async def test_sse_introduces_zero_additional_llm_calls(self):
        mock_provider = AsyncMock()
        mock_provider.provider_name = lambda: "mock"
        mock_provider.search.return_value = RetrievalResponse(
            query="t", status=RetrievalStatus.EMPTY, items=[], total_results=0
        )
        orch_plain = DebateOrchestrator(
            llm_client=MockLLMClient(LLMConfig()),
            retrieval_service=EvidenceRetrievalService(provider=mock_provider),
        )
        orch_stream = DebateOrchestrator(
            llm_client=MockLLMClient(LLMConfig()),
            retrieval_service=EvidenceRetrievalService(provider=mock_provider),
        )

        async def _noop(_ev):
            return None

        r_plain = await orch_plain.run_debate("Zero extra calls test", max_rounds=1)
        r_stream = await orch_stream.run_debate("Zero extra calls test", max_rounds=1, event_callback=_noop)
        assert r_plain.telemetry.api_calls_made == r_stream.telemetry.api_calls_made
