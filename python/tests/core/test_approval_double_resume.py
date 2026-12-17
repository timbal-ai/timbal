# ruff: noqa: ARG001, ARG005 — test handlers declare params for schema, do not consume them
"""Double-resume protection for approval gates.

The same race can happen in one process or across workers:

    1. a run hits approval_required and persists the parent trace
    2. two queue workers both receive the same approval_id
    3. both call the runnable with parent_id=<gate_run_id> and approved=True

Without an atomic claim on ``(parent_id, approval_id)``, both workers execute
the gated handler. For irreversible tools (charge card, delete data, deploy)
that defeats the point of HITL.

These tests pin the claim contract within each provider's scope:

- first resume claims the approval and executes
- later/concurrent duplicate resumes stop before the handler
- claim works through agent-mediated pending tool execution, not just direct tools
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider
from timbal.state.tracing.providers.jsonl import JsonlTracingProvider
from timbal.state.tracing.providers.sqlite import SqliteTracingProvider
from timbal.types.approval import Cancel
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent, OutputEvent
from timbal.types.message import Message


class _Backend:
    def __init__(self, name: str, path: Path, provider):
        self.name = name
        self.path = path
        self.provider = provider


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def backend(request, tmp_path) -> _Backend:
    if request.param == "memory":
        return _Backend("memory", tmp_path, InMemoryTracingProvider.configured(_storage={}))
    if request.param == "jsonl":
        path = tmp_path / "traces.jsonl"
        return _Backend("jsonl", path, JsonlTracingProvider.configured(_path=path))
    path = tmp_path / "traces.db"
    return _Backend("sqlite", path, SqliteTracingProvider.configured(_path=path))


def _approval_event(events) -> ApprovalEvent:
    return next(e for e in events if isinstance(e, ApprovalEvent))


def _final_output(events) -> OutputEvent:
    return next(e for e in reversed(events) if isinstance(e, OutputEvent))


def _claim_count(backend: _Backend) -> int:
    if backend.name == "memory":
        return len(backend.provider._approval_claims)
    if backend.name == "jsonl":
        claims_path = backend.path.with_suffix(backend.path.suffix + ".approval_claims.json")
        if not claims_path.exists():
            return 0
        return len(json.loads(claims_path.read_text() or "{}"))

    conn = sqlite3.connect(backend.path)
    try:
        return conn.execute("SELECT COUNT(*) FROM approval_claims").fetchone()[0]
    finally:
        conn.close()


class TestDirectToolDoubleResume:
    @pytest.mark.asyncio
    async def test_second_resume_does_not_execute_handler(self, backend):
        calls: list[int] = []

        def charge(amount: int) -> str:
            calls.append(amount)
            return f"charged {amount}"

        tool = Tool(
            name="charge",
            handler=charge,
            requires_approval=True,
            tracing_provider=backend.provider,
        )

        events = [e async for e in tool(amount=100)]
        approval = _approval_event(events)
        parent_id = _final_output(events).run_id

        first = await tool(
            amount=100,
            parent_id=parent_id,
            resume={approval.approval_id: True},
        ).collect()
        second = await tool(
            amount=100,
            parent_id=parent_id,
            resume={approval.approval_id: True},
        ).collect()

        assert first.status.code == "success"
        assert second.status.code == "cancelled"
        assert second.status.reason == "approval_already_claimed"
        assert calls == [100]
        assert _claim_count(backend) == 1

    @pytest.mark.asyncio
    async def test_concurrent_resumes_only_execute_once(self, backend):
        calls: list[int] = []

        async def charge(amount: int) -> str:
            calls.append(amount)
            await asyncio.sleep(0.05)
            return f"charged {amount}"

        tool = Tool(
            name="charge",
            handler=charge,
            requires_approval=True,
            tracing_provider=backend.provider,
        )

        events = [e async for e in tool(amount=200)]
        approval = _approval_event(events)
        parent_id = _final_output(events).run_id

        async def resume_once():
            return await tool(
                amount=200,
                parent_id=parent_id,
                resume={approval.approval_id: True},
            ).collect()

        out_a, out_b = await asyncio.gather(resume_once(), resume_once())
        reasons = sorted((out_a.status.reason, out_b.status.reason), key=lambda x: x or "")
        codes = sorted((out_a.status.code, out_b.status.code))

        assert calls == [200]
        assert codes == ["cancelled", "success"]
        assert reasons == [None, "approval_already_claimed"]
        assert _claim_count(backend) == 1


class TestRefusalClaim:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "decision, reason", [(Cancel(reason="user bailed"), "cancelled"), (False, "approval_denied")]
    )
    async def test_a_later_approval_cannot_override_a_refusal(self, backend, decision, reason):
        calls: list[int] = []

        def charge(amount: int) -> str:
            calls.append(amount)
            return f"charged {amount}"

        tool = Tool(
            name="charge",
            handler=charge,
            requires_approval=True,
            tracing_provider=backend.provider,
        )

        events = [e async for e in tool(amount=100)]
        approval = _approval_event(events)
        parent_id = _final_output(events).run_id

        first = await tool(
            amount=100,
            parent_id=parent_id,
            resume={approval.approval_id: decision},
        ).collect()
        second = await tool(
            amount=100,
            parent_id=parent_id,
            resume={approval.approval_id: True},
        ).collect()

        assert first.status.code == "cancelled"
        assert first.status.reason == reason
        assert second.status.code == "cancelled"
        assert second.status.reason == "approval_already_claimed"
        assert calls == []
        assert _claim_count(backend) == 1


class TestAgentToolDoubleResume:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reviewed", [False, True])
    async def test_reissued_legacy_cards_share_the_original_claim(self, backend, monkeypatch, reviewed):
        import hashlib

        from timbal.core import approval as approval_gate
        from timbal.core import tool_catalog

        from .test_paused_call_binding import Catalog, call

        catalog = Catalog(region="eu", account="ops")
        catalog.offered.append(Tool(name="status", handler=lambda: "ready", requires_approval=True))
        reviewer_approves = False
        agent = Agent(
            name="agent",
            model=TestModel(responses=[call("status"), "done"]),
            tools=[catalog],
            tracing_provider=backend.provider,
            approval_reviewer=lambda _request: "approve" if reviewer_approves else "escalate",
        )
        # Produce the stored record and public card in the pre-upgrade format.
        with monkeypatch.context() as legacy:
            ordered = json.dumps(catalog._provider_identity(), separators=(",", ":"))
            old_key = hashlib.sha256(ordered.encode()).hexdigest()[:16]
            legacy.setattr(tool_catalog, "_provider_keys", lambda _: (old_key, old_key, False))
            legacy.setattr(approval_gate, "_call_bindings", lambda *_: None)
            events = [event async for event in agent(prompt="status")]
        old_card = _approval_event(events)
        replacements = []
        for _ in range(2):
            resumed = agent(prompt="status", parent_id=old_card.run_id, resume={old_card.approval_id: True})
            events = [event async for event in resumed]
            card = _approval_event(events)
            assert card.approval_id != old_card.approval_id
            replacements.append(card)

        first, second = replacements
        assert first.approval_id == second.approval_id
        if reviewed:
            reviewer_approves = True
            won = await agent(prompt="status", parent_id=old_card.run_id).collect()
        else:
            won = await agent(prompt="status", parent_id=first.run_id, resume={first.approval_id: True}).collect()
        assert won.status.code == "success"
        lost = await agent(prompt="status", parent_id=second.run_id, resume={second.approval_id: True}).collect()
        assert lost.status.reason == "approval_already_claimed"
        assert not await backend.provider.claim_approval(old_card.run_id, old_card.approval_id, "legacy-worker")
        assert _claim_count(backend) == 1

    @pytest.mark.asyncio
    async def test_lost_claim_takes_priority_over_a_pause_but_waits_for_the_winner(self, backend):
        release = asyncio.Event()
        charged = []

        async def charge(amount: int) -> str:
            await release.wait()
            charged.append(amount)
            return "paid"

        batch = Message(
            role="assistant",
            content=[ToolUseContent(id=f"c{n}", name="charge", input={"amount": n}) for n in (1, 2, 3)],
            stop_reason="tool_use",
        )
        model = TestModel(responses=[batch, "done"])
        agent = Agent(
            name="agent",
            model=model,
            tools=[Tool(handler=charge, requires_approval=True)],
            tracing_provider=backend.provider,
        )
        events = [event async for event in agent(prompt="pay")]
        cards = {e.input["amount"]: e.approval_id for e in events if isinstance(e, ApprovalEvent)}
        parent = _final_output(events).run_id
        assert await backend.provider.claim_approval(parent, cards[2], "another-run")

        # We won the first gate, lost the second, and still need an answer for the third.
        reasons = set()
        async with asyncio.timeout(10):
            async for event in agent(prompt="pay", parent_id=parent, resume={cards[1]: True, cards[2]: True}):
                if isinstance(event, OutputEvent) and event.path == "agent.charge":
                    reasons.add(event.status.reason)
                    if {"approval_required", "approval_already_claimed"} <= reasons:
                        release.set()

        assert (event.status.code, event.status.reason) == ("cancelled", "approval_already_claimed")
        assert charged == [1]
        assert model.call_count == 1
        assert _claim_count(backend) == 2

    @pytest.mark.asyncio
    async def test_duplicate_agent_resume_does_not_execute_tool_twice(self, backend):
        calls: list[int] = []

        def charge(amount: int) -> str:
            calls.append(amount)
            return f"charged {amount}"

        tool = Tool(name="charge", handler=charge, requires_approval=True)
        agent = Agent(
            name="agent",
            model=TestModel(
                responses=[
                    Message(
                        role="assistant",
                        content=[ToolUseContent(id="t1", name="charge", input={"amount": 300})],
                        stop_reason="tool_use",
                    ),
                    "done",
                ]
            ),
            tools=[tool],
            tracing_provider=backend.provider,
        )

        events = [e async for e in agent(prompt="charge 300")]
        approval = _approval_event(events)
        parent_id = _final_output(events).run_id

        first = await agent(
            prompt="charge 300",
            parent_id=parent_id,
            resume={approval.approval_id: True},
        ).collect()
        second = await agent(
            prompt="charge 300",
            parent_id=parent_id,
            resume={approval.approval_id: True},
        ).collect()

        assert first.status.code == "success"
        # The run that lost the gate stops there, like a tool called directly: the other run is the one
        # continuing the turn, and whatever this one's model would call next would be done twice.
        assert (second.status.code, second.status.reason) == ("cancelled", "approval_already_claimed")
        assert calls == [300]
        assert _claim_count(backend) == 1
