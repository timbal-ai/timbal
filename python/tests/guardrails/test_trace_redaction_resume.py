"""A turn left waiting on a call whose arguments the trace redactor changes, and the run that resumes it.

A turn that pauses (an approval, a question, a slash command that asks) is continued by a run that reads its history
back from the tracing provider and runs the waiting calls with the arguments stored there. With a ``_trace_redactor``
those are the placeholders (``card="[REDACTED]"``): on ``main`` the approval id (the call's path, arguments and
binding) no longer matched the one the person answered, so the gate asked again, and approved there, the tool ran on
the placeholder.

What is stored stays redacted. The agent holds the waiting calls as made, in this process only
(``state/waiting_calls.py``); the stored record names, by id, the calls the store no longer holds as made
(``as_stored``). A resume here runs those as made (the same approval id, claim and grant key); a resume anywhere else
(another worker, a restart, a fork) does not run them on the placeholder, and says why (``arguments_redacted``).
"""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
from pydantic import PrivateAttr
from timbal import Agent, Tool
from timbal.core.runnable import _approval_id_for
from timbal.core.test_model import TestModel
from timbal.core.tool_set import ToolSet
from timbal.guardrails import KeywordGuard, trace_redactor
from timbal.state import (
    RunContext,
    get_run_context,
    set_call_id,
    set_parent_call_id,
    set_run_context,
    suspend,
    waiting_calls,
)
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.state.tracing.providers.base import Exporter
from timbal.state.tracing.providers.jsonl import JsonlTracingProvider
from timbal.state.tracing.providers.sqlite import SqliteTracingProvider
from timbal.types.approval import APPROVAL_GRANTS_SESSION_KEY, Cancel
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent, OutputEvent
from timbal.types.message import Message

DEADLINE_S = 30  # a hang guard: these runs take milliseconds

CARD = "4111-1111-SECRET"
PLACEHOLDER = "[REDACTED]"
KINDS = ["memory", "jsonl", "sqlite"]
CLAIMING = ["jsonl", "sqlite"]  # the in-memory provider keeps no approval claims


@pytest.fixture(autouse=True)
def _new_conversation():
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)
    yield
    set_run_context(None)


def _redactor():
    return trace_redactor(KeywordGuard(banned=[CARD], action="redact"))


def _swapping(old: str, new: str):
    """The card redactor, then every string equal to ``old`` (an id, a tool's name) replaced by ``new``."""
    base = _redactor()

    def swap(value: Any) -> Any:
        if isinstance(value, str):
            return new if value == old else value
        if isinstance(value, dict):
            return {key: swap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [swap(item) for item in value]
        return value

    return lambda value: swap(base(value))


def _provider(kind, tmp_path, redactor=..., **kwargs):
    redactor = _redactor() if redactor is ... else redactor
    if kind == "memory":
        return InMemoryTracingProvider.configured(_trace_redactor=redactor, **kwargs)
    tmp_path.mkdir(parents=True, exist_ok=True)
    if kind == "jsonl":
        return JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl", _trace_redactor=redactor, **kwargs)
    return SqliteTracingProvider.configured(_path=tmp_path / "traces.db", _trace_redactor=redactor, **kwargs)


def _stored_bytes(kind, tmp_path) -> str:
    """Everything the provider wrote (nothing for the in-memory one)."""
    if kind == "jsonl":
        return (tmp_path / "traces.jsonl").read_text()
    if kind == "sqlite":
        connection = sqlite3.connect(tmp_path / "traces.db")
        try:
            rows = []
            for (table,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                rows.extend(repr(row) for row in connection.execute(f"SELECT * FROM {table}").fetchall())
            return "\n".join(rows)
        finally:
            connection.close()
    return ""


def _elsewhere(monkeypatch):
    """What another process holds (another worker, a restart): none of what this one holds."""
    monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())


async def _run(agent, **kwargs) -> list:
    async def events() -> list:
        return [event async for event in agent(**kwargs)]

    return await asyncio.wait_for(events(), DEADLINE_S)


def _final(events) -> OutputEvent:
    return next(event for event in reversed(events) if isinstance(event, OutputEvent) and event.path == "agent")


def _approvals(events) -> list[ApprovalEvent]:
    return [event for event in events if isinstance(event, ApprovalEvent)]


def _refused(events) -> list[OutputEvent]:
    return [event for event in events if isinstance(event, OutputEvent) and event.status.reason == "arguments_redacted"]


async def _stored_span(provider, run_id, path="agent"):
    trace = await provider.get(RunContext(parent_id=run_id, tracing_provider=provider))
    (span,) = trace.get_path(path)
    return span


def _history(span) -> list[Message]:
    return [Message.validate(json.loads(json.dumps(m)) if isinstance(m, dict) else m) for m in span.memory]


def _charge_call(card=CARD, call_id="call-charge") -> Message:
    return Message(
        role="assistant",
        content=[ToolUseContent(id=call_id, name="charge", input={"card": card})],
        stop_reason="tool_use",
    )


def _answering_model(first: Message) -> TestModel:
    """Asks for ``first``, then answers with the text of the tool results it got."""

    def handler(messages):
        last = messages[-1]
        if last.role == "tool":
            texts = []
            for message in messages[::-1]:
                if message.role != "tool":
                    break
                for result in message.content:
                    if isinstance(result, ToolResultContent):
                        texts.append("".join(getattr(c, "text", "") for c in result.content))
            return "result: " + " | ".join(reversed(texts))
        return first

    return TestModel(handler=handler)


class _Charges:
    def __init__(self):
        self.made: list[str] = []

    def tool(self, **kwargs) -> Tool:
        def charge(card: str) -> str:
            self.made.append(card)
            return f"charged {card}"

        return Tool(name="charge", handler=charge, requires_approval=True, **kwargs)


def _agent(provider, charges, model=None, **kwargs) -> Agent:
    return Agent(
        name="agent",
        model=model or _answering_model(_charge_call()),
        tools=[charges.tool()],
        tracing_provider=provider,
        **kwargs,
    )


async def _pause(agent) -> tuple[list, ApprovalEvent]:
    first = await _run(agent, prompt="pay")
    (asked,) = _approvals(first)
    assert asked.input == {"card": CARD}, "the person is asked about the call as the model made it"
    assert (_final(first).status.code, _final(first).status.reason) == ("cancelled", "approval_required")
    return first, asked


class TestAnApprovedCall:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_made(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        stored = await _stored_span(agent.tracing_provider, _final(first).run_id)
        assert stored.metadata["paused_calls"]["as_stored"]["changed"] == ["call-charge"]
        assert _history(stored)[-1].content[0].input == {"card": PLACEHOLDER}, "what is stored stays redacted"

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [], "the answer given is the answer to this gate: it is not asked again"
        assert charges.made == [CARD], "the tool runs on the arguments it was approved with, not the placeholder"
        assert (_final(resumed).status.code, _final(resumed).output.collect_text()) == (
            "success",
            f"result: charged {CARD}",
        )
        assert CARD not in _stored_bytes(kind, tmp_path)

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_second_resume_stops_at_the_claim(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        parent = _final(first).run_id

        once = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})
        twice = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})

        assert _final(once).status.code == "success"
        assert (_final(twice).status.code, _final(twice).status.reason) == ("cancelled", "approval_already_claimed")
        assert charges.made == [CARD]

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_denial_runs_nothing(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: False})

        assert _approvals(resumed) == [] and charges.made == []
        assert "[Approval denied]" in _final(resumed).output.collect_text()

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_cancel_ends_the_run(self, kind, tmp_path):
        charges = _Charges()
        model = _answering_model(_charge_call())
        agent = _agent(_provider(kind, tmp_path), charges, model=model)
        first, asked = await _pause(agent)
        calls = model.call_count

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel(reason="no")}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert _approvals(resumed) == [] and charges.made == [] and model.call_count == calls

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_partial_resume_keeps_the_rest_as_made(self, kind, tmp_path):
        """Two cards, one answered: the resume runs it and asks again about the other (as made, the same gate),
        which waits in the resumed run; the next resume runs that one as made."""
        charges = _Charges()
        both = Message(
            role="assistant",
            content=[
                ToolUseContent(id="call-a", name="charge", input={"card": CARD}),
                ToolUseContent(id="call-b", name="charge", input={"card": CARD + "-2"}),
            ],
            stop_reason="tool_use",
        )
        agent = _agent(_provider(kind, tmp_path), charges, model=_answering_model(both))
        first = await _run(agent, prompt="pay")
        asked = {event.input["card"]: event.approval_id for event in _approvals(first)}
        assert set(asked) == {CARD, CARD + "-2"}

        partly = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked[CARD]: True})
        assert charges.made == [CARD]
        assert [event.input["card"] for event in _approvals(partly)] == [CARD + "-2"]
        assert _approvals(partly)[0].approval_id == asked[CARD + "-2"], "the same gate as before"
        stored = await _stored_span(agent.tracing_provider, _final(partly).run_id)
        assert stored.metadata["paused_calls"]["as_stored"]["changed"] == ["call-b"]

        rest = await _run(agent, prompt="pay", parent_id=_final(partly).run_id, resume={asked[CARD + "-2"]: True})
        assert charges.made == [CARD, CARD + "-2"]
        assert _approvals(rest) == [] and _final(rest).status.code == "success"
        assert CARD not in _stored_bytes(kind, tmp_path)


class TestElsewhere:
    """A resume in a process that does not hold the calls: the stored ones are placeholders."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_is_refused_not_run_on_its_placeholder(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [], "not asked again about the placeholder"
        assert charges.made == []
        (refused,) = _refused(resumed)
        assert refused.status.code == "error" and "redacted" in refused.status.message
        final = _final(resumed)
        assert final.status.code == "success" and "redacted" in final.output.collect_text()
        stored = await _stored_span(agent.tracing_provider, final.run_id)
        assert stored.metadata["calls_not_resumed"] == [
            {"tool_call_id": "call-charge", "tool": "charge", "made_for": "tool", "arguments_redacted": True}
        ]

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_cancel_ends_the_run(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        model = _answering_model(_charge_call())
        agent = _agent(_provider(kind, tmp_path), charges, model=model)
        first, asked = await _pause(agent)
        calls = model.call_count
        _elsewhere(monkeypatch)

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel(reason="no")}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert charges.made == [] and model.call_count == calls

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_turn_pushed_out_of_what_is_held_is_refused(self, kind, tmp_path, monkeypatch):
        """The process holds the latest paused turns only: an older one is refused like another process's."""
        monkeypatch.setattr(waiting_calls, "_MAX_TURNS", 1)
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        await _pause(_agent(_provider(kind, tmp_path / "other"), _Charges()))  # a later pause, of another run

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert charges.made == [] and len(_refused(resumed)) == 1


class TestAQuestion:
    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_answer_reaches_the_question_once(self, kind, elsewhere, tmp_path, monkeypatch):
        answers: list[str] = []

        def confirm(card: str) -> str:
            answer = suspend({"question": f"Charge {card}?"})
            answers.append(answer)
            return f"{card}: {answer}"

        model = _answering_model(
            Message(
                role="assistant",
                content=[ToolUseContent(id="call-confirm", name="confirm", input={"card": CARD})],
                stop_reason="tool_use",
            )
        )
        agent = Agent(
            name="agent",
            model=model,
            tools=[Tool(name="confirm", handler=confirm)],
            tracing_provider=_provider(kind, tmp_path),
        )

        first = await _run(agent, prompt="pay")
        (question,) = [event for event in first if isinstance(event, InteractionEvent)]
        assert question.payload == {"question": f"Charge {CARD}?"}
        if elsewhere:
            _elsewhere(monkeypatch)
        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={question.interaction_id: "yes"}
        )

        assert not [event for event in resumed if isinstance(event, InteractionEvent)], "not asked again"
        assert _final(resumed).status.code == "success"
        if elsewhere:
            assert answers == [] and len(_refused(resumed)) == 1
        else:
            assert answers == ["yes"] and _final(resumed).output.collect_text() == f"result: {CARD}: yes"
        assert CARD not in _stored_bytes(kind, tmp_path)


class TestASlashCommand:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_typed(self, kind, tmp_path):
        charges = _Charges()
        model = TestModel(responses=["must not be requested"])
        agent = Agent(
            name="agent",
            model=model,
            tools=[charges.tool(command="charge")],
            tracing_provider=_provider(kind, tmp_path),
        )

        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)
        assert asked.input == {"card": CARD}
        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == []
        assert charges.made == [CARD]
        assert model.call_count == 0, "a command is not answered by the model"
        assert (_final(resumed).status.code, _final(resumed).output) == ("success", f"charged {CARD}")
        assert CARD not in _stored_bytes(kind, tmp_path)

    @pytest.mark.parametrize("kind", KINDS)
    async def test_elsewhere_it_is_refused(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        agent = Agent(
            name="agent",
            model=TestModel(responses=["noted"]),
            tools=[charges.tool(command="charge")],
            tracing_provider=_provider(kind, tmp_path),
        )
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)
        _elsewhere(monkeypatch)

        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == [] and charges.made == []
        assert len(_refused(resumed)) == 1

    @pytest.mark.parametrize("kind", KINDS)
    async def test_masked_text_runs_from_the_recorded_call(self, kind, tmp_path):
        """A redactor that masks what the user typed and leaves the command's call as recorded: the command runs
        again from its call, not from the text, which ``main`` parsed again (and asked about ``[hidden]``)."""

        def mask_typed(value: Any) -> Any:
            if isinstance(value, dict):
                if value.get("role") == "user" and isinstance(value.get("content"), list):
                    return {**value, "content": [{"type": "text", "text": "/charge [hidden]"}]}
                return {key: mask_typed(item) for key, item in value.items()}
            if isinstance(value, list):
                return [mask_typed(item) for item in value]
            return value

        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=mask_typed)
        agent = Agent(
            name="agent",
            model=TestModel(responses=["must not be requested"]),
            tools=[charges.tool(command="charge")],
            tracing_provider=provider,
        )
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)
        stored = await _stored_span(provider, _final(first).run_id)
        assert _history(stored)[-2].collect_text() == "/charge [hidden]"

        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == [] and charges.made == [CARD]
        assert (_final(resumed).status.code, _final(resumed).output) == ("success", f"charged {CARD}")


class TestTheCallersHistory:
    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_stored_history(self, kind, elsewhere, tmp_path, monkeypatch):
        """A caller that reads the paused turn's history from the store and passes it as ``messages``."""
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        history = _history(await _stored_span(provider, _final(first).run_id))
        assert history[-1].content[0].input == {"card": PLACEHOLDER}
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = await _run(agent, messages=history, parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == []
        assert charges.made == ([] if elsewhere else [CARD])
        assert len(_refused(resumed)) == (1 if elsewhere else 0)

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_history_without_metadata(self, kind, tmp_path):
        """Passed through ``Message.to_anthropic_input()``, which keeps no message metadata: what the store changed is
        in the paused turn's record, read through ``parent_id``, not on the messages."""
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        history = [
            Message.validate(message.to_anthropic_input())
            for message in _history(await _stored_span(provider, _final(first).run_id))
        ]

        resumed = await _run(agent, messages=history, parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]

    @pytest.mark.parametrize("how", ["pre_hook", "override"])
    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_an_application_loaded_history(self, kind, elsewhere, how, tmp_path, monkeypatch):
        """Memory the application loads (the stored, redacted history), from a ``pre_hook`` or a ``resolve_memory``
        override after ``super()``: checked against the paused turn's record through ``parent_id``, as a caller's
        ``messages`` are. Given back here, refused elsewhere."""
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        loaded: list[Message] = []

        def from_the_store():
            if loaded:
                get_run_context().current_span().memory = list(loaded)

        class _Loading(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                from_the_store()

        if how == "pre_hook":
            agent = _agent(provider, charges, pre_hook=from_the_store)
        else:
            agent = _Loading(
                name="agent", model=_answering_model(_charge_call()), tools=[charges.tool()], tracing_provider=provider
            )
        first, asked = await _pause(agent)
        loaded.extend(_history(await _stored_span(provider, _final(first).run_id)))
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == []
        assert charges.made == ([] if elsewhere else [CARD])
        assert len(_refused(resumed)) == (1 if elsewhere else 0)


class TestABatch:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_only_the_waiting_call_is_given_back(self, kind, tmp_path):
        """One call of the batch finished and one waits, and the redactor changes the finished call's id (in its
        call and its result). Only the waiting call is given back: the history has one result per call."""
        charges = _Charges()
        seen: list[list[Message]] = []
        batch = Message(
            role="assistant",
            content=[
                ToolUseContent(id="call-lookup", name="lookup", input={"card": CARD}),
                ToolUseContent(id="call-charge", name="charge", input={"card": CARD}),
            ],
            stop_reason="tool_use",
        )

        def handler(messages):
            seen.append(list(messages))
            return "done" if messages[-1].role == "tool" else batch

        provider = _provider(kind, tmp_path, redactor=_swapping("call-lookup", "call-lookup-renamed"))
        agent = Agent(
            name="agent",
            model=TestModel(handler=handler),
            tools=[Tool(name="lookup", handler=lambda card: f"found {len(card)} digits"), charges.tool()],
            tracing_provider=provider,
        )
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        stored = await _stored_span(provider, _final(first).run_id)
        assert stored.metadata["paused_calls"]["as_stored"] == {
            "made_in": stored.call_id,
            "intact": [],
            "changed": ["call-charge"],
            "lost": 0,
        }, "the finished call is not one that waits"

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]
        assert _final(resumed).status.code == "success"
        history = seen[-1]
        calls = [c.id for m in history for c in m.content if isinstance(c, ToolUseContent)]
        results = [c.id for m in history for c in m.content if isinstance(c, ToolResultContent)]
        assert sorted(calls) == sorted(results) == ["call-charge", "call-lookup-renamed"], "one result per call"

    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_record_lists_intact_and_changed(self, kind, tmp_path):
        charges = _Charges()
        both = Message(
            role="assistant",
            content=[
                ToolUseContent(id="call-a", name="charge", input={"card": "plain"}),
                ToolUseContent(id="call-b", name="charge", input={"card": CARD}),
            ],
            stop_reason="tool_use",
        )
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges, model=_answering_model(both))
        first = await _run(agent, prompt="pay")
        stored = await _stored_span(provider, _final(first).run_id)
        section = stored.metadata["paused_calls"]["as_stored"]
        assert (section["intact"], section["changed"], section["lost"]) == (["call-a"], ["call-b"], 0)

        resumed = await _run(
            agent,
            prompt="pay",
            parent_id=_final(first).run_id,
            resume={asked.approval_id: True for asked in _approvals(first)},
        )

        assert sorted(charges.made) == sorted(["plain", CARD])
        assert _approvals(resumed) == []


class TestARedactorThatRenames:
    """A redactor that changes a waiting call's id or name: the store no longer holds that call as made, by any
    measure the resume can check. Refused, never run."""

    @pytest.mark.parametrize(("old", "new"), [("call-charge", "call-elsewhere"), ("charge", "charge_renamed")])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_is_refused(self, kind, old, new, tmp_path):
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=_swapping(old, new))
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        stored = await _stored_span(provider, _final(first).run_id)
        section = stored.metadata["paused_calls"]["as_stored"]
        assert (section["intact"], section["changed"], section["lost"]) == ([], [], 1)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        assert len(_refused(resumed)) == 1


class TestARedactorThatReshapesHistory:
    """A redactor that removes or adds earlier messages: the calls that wait are found by id in the last assistant
    message, whatever came before it."""

    @pytest.mark.parametrize("how", ["removes", "adds"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_made(self, kind, how, tmp_path):
        base = _redactor()

        def reshape(value: Any) -> Any:
            value = base(value)
            if isinstance(value, list) and value and all(isinstance(m, dict) and "role" in m for m in value):
                if how == "removes" and len(value) > 1:
                    return value[1:]
                if how == "adds":
                    return [{"role": "user", "content": [{"type": "text", "text": "(a note)"}]}, *value]
            return value

        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=reshape)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        stored = await _stored_span(provider, _final(first).run_id)
        assert len(stored.memory) == (1 if how == "removes" else 3)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]


class TestCompactionOnResume:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_folded_batch_runs_as_made(self, kind, tmp_path):
        """A compactor that leaves the head of the history ending in an assistant message: the resume folds it into
        the waiting batch (a new message, with no metadata). The calls that wait are still found by id."""
        folding: list[bool] = []

        def compactor(memory):
            if folding:
                return [Message(role="assistant", content=[TextContent(text="(earlier turns)")])]
            return memory

        charges = _Charges()
        seen: list[list[Message]] = []
        first_call = _charge_call()

        def handler(messages):
            seen.append(list(messages))
            return "done" if messages[-1].role == "tool" else first_call

        agent = _agent(
            _provider(kind, tmp_path),
            charges,
            model=TestModel(handler=handler),
            memory_compaction=compactor,
            memory_compaction_ratio=0.0,
        )
        first, asked = await _pause(agent)
        folding.append(True)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]
        folded = next(m for m in seen[-1] if m.role == "assistant")
        assert [type(c).__name__ for c in folded.content] == ["TextContent", "ToolUseContent"], "it was folded"


class _ChargeSet(ToolSet):
    """A tool set that offers ``charge``: its calls are bound to it, and so are their approval ids."""

    _tool: Any = PrivateAttr(default=None)

    async def resolve(self):
        return [self._tool]


def _bound_agent(provider, charges, how, model=None) -> Agent:
    """``charge`` as a tool set's (bound ``tool@<provider>``), called directly or, deferred, through ``call_tool``
    (a dispatch: bound as a direct call of its target, and stored as the ``call_tool`` call whose ``arguments`` the
    redactor changes): a call whose approval id carries its binding (``runnable._approval_id_for``)."""
    tool_set = _ChargeSet()
    if how == "tool_set":
        tool_set._tool = charges.tool()
        return Agent(
            name="agent",
            model=model or _answering_model(_charge_call()),
            tools=[tool_set],
            tracing_provider=provider,
        )
    tool_set._tool = charges.tool(defer_loading=True)
    dispatch = Message(
        role="assistant",
        content=[
            ToolUseContent(id="call-charge", name="call_tool", input={"name": "charge", "arguments": {"card": CARD}})
        ],
        stop_reason="tool_use",
    )
    return Agent(
        name="agent",
        model=model or _answering_model(dispatch),
        tools=[tool_set],
        tool_search="dispatch",
        tracing_provider=provider,
    )


def _grants(span) -> list[str]:
    session = span.session if isinstance(span.session, dict) else getattr(span, "_session_dump", None)
    return sorted((session or {}).get(APPROVAL_GRANTS_SESSION_KEY) or {})


class TestABoundCall:
    """A call of a tool set's tool, directly or one ``call_tool`` dispatches, whose arguments the redactor changes:
    its approval id hashes its binding with its path and arguments. Given back its arguments, the resumed call is
    bound as the paused one was (stamped as it runs, from the tool it resolves to), so it reaches the same gate."""

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_made_under_the_id_it_was_asked_with(self, kind, how, tmp_path):
        charges = _Charges()
        agent = _bound_agent(_provider(kind, tmp_path), charges, how)
        first, asked = await _pause(agent)
        assert asked.approval_id != _approval_id_for("agent.charge", {"card": CARD}), "the binding is in the id"

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [], "the same gate: not asked again"
        assert charges.made == [CARD]
        assert _final(resumed).status.code == "success"
        assert CARD not in _stored_bytes(kind, tmp_path)

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_second_resume_stops_at_the_claim(self, kind, how, tmp_path):
        charges = _Charges()
        agent = _bound_agent(_provider(kind, tmp_path), charges, how)
        first, asked = await _pause(agent)
        parent = _final(first).run_id

        once = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})
        twice = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})

        assert _final(once).status.code == "success"
        assert (_final(twice).status.reason, charges.made) == ("approval_already_claimed", [CARD])

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_elsewhere_it_is_refused(self, kind, how, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _bound_agent(_provider(kind, tmp_path), charges, how)
        first, asked = await _pause(agent)
        _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        assert len(_refused(resumed)) == 1

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", CLAIMING)  # the in-memory provider's redacted copies keep no session data
    async def test_a_session_grant_keeps_its_key(self, kind, how, tmp_path):
        """ "Don't ask again" given at the resume: remembered under the key a turn nothing redacted remembers it
        under, and the next turn's call is not asked."""

        def handler(messages):
            if messages[-1].role == "tool":
                return "done"
            call_id = f"call-{len(messages)}"
            if how == "tool_set":
                return _charge_call(call_id=call_id)
            dispatch = {"name": "charge", "arguments": {"card": CARD}}
            content = [ToolUseContent(id=call_id, name="call_tool", input=dispatch)]
            return Message(role="assistant", content=content, stop_reason="tool_use")

        grants = {}
        for redacted in (False, True):
            set_run_context(None)  # a conversation of its own: not the run the previous one left current
            set_call_id(None)
            set_parent_call_id(None)
            charges = _Charges()
            provider = _provider(kind, tmp_path / str(redacted), redactor=_redactor() if redacted else None)
            agent = _bound_agent(provider, charges, how, model=TestModel(handler=handler))
            first, asked = await _pause(agent)

            resumed = await _run(
                agent,
                prompt="pay",
                parent_id=_final(first).run_id,
                resume={asked.approval_id: {"approved": True, "scope": "session"}},
            )
            again = await _run(agent, prompt="pay again", parent_id=_final(resumed).run_id)

            assert _approvals(resumed) == [] and _approvals(again) == [], "remembered: not asked again"
            assert charges.made == [CARD, CARD]
            grants[redacted] = _grants(await _stored_span(provider, _final(again).run_id))
        assert grants[True] == grants[False] and len(grants[True]) == 1


class TestASubAgent:
    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_call_to_the_sub_agent_runs_as_made(self, kind, elsewhere, tmp_path, monkeypatch):
        """The parent's call to a sub-agent waits (the sub-agent's own call asks): the parent's call is the one the
        resume gives back, and the sub-agent runs again from the prompt as made."""
        charges = _Charges()

        def payer_model(messages):
            last = messages[-1]
            if last.role == "tool":
                return "paid"
            return _charge_call(card=last.collect_text().split()[-1])

        payer = Agent(name="payer", description="Pays.", model=TestModel(handler=payer_model), tools=[charges.tool()])
        provider = _provider(kind, tmp_path)
        agent = Agent(
            name="agent",
            model=_answering_model(
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="call-pay", name="payer", input={"prompt": f"pay with {CARD}"})],
                    stop_reason="tool_use",
                )
            ),
            tools=[payer],
            tracing_provider=provider,
        )
        first, asked = await _pause(agent)
        stored = await _stored_span(provider, _final(first).run_id)
        assert stored.metadata["paused_calls"]["as_stored"]["changed"] == ["call-pay"]
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == []
        assert charges.made == ([] if elsewhere else [CARD])
        assert len(_refused(resumed)) == (1 if elsewhere else 0)
        assert CARD not in _stored_bytes(kind, tmp_path)


class _Forward(Exporter):
    """An exporter that hands what it gets (the first provider's redacted copy) to a second provider."""

    def __init__(self, provider):
        self.provider = provider

    async def export(self, run_context) -> None:
        await self.provider.put(run_context)


class _Capture(Exporter):
    """An exporter that keeps the serialized form of everything it gets."""

    def __init__(self):
        self.seen: list[str] = []

    async def export(self, run_context) -> None:
        for span in run_context._trace.data.values():
            self.seen.append(json.dumps(span.model_dump(), default=str))


class TestAForwardingExporter:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_each_provider_resumes_it_as_made(self, kind, tmp_path):
        """The second provider redacts the first one's copy again (its own redactor): neither writes what the agent
        holds, so a resume through either runs the call as made."""
        second = SqliteTracingProvider.configured(
            _path=tmp_path / "second.db",
            _trace_redactor=trace_redactor(KeywordGuard(banned=["REDACTED"], action="redact")),
        )
        capture = _Capture()
        charges = _Charges()
        first_provider = _provider(kind, tmp_path / "first", _exporters=[_Forward(second), capture])
        agent = _agent(first_provider, charges)
        first, asked = await _pause(agent)
        run_id = _final(first).run_id
        made_in = (await _stored_span(first_provider, run_id)).metadata["paused_calls"]["as_stored"]["made_in"]
        assert waiting_calls.held(made_in, "call-charge", "charge") == {"card": CARD}, "neither provider wrote it"
        twice = await _stored_span(second, run_id)
        assert twice.metadata["paused_calls"]["as_stored"]["changed"] == ["call-charge"]
        assert _history(twice)[-1].content[0].input != {"card": PLACEHOLDER}, "the second redactor changed it again"

        through_second = _agent(second, charges)
        resumed_second = await _run(through_second, prompt="pay", parent_id=run_id, resume={asked.approval_id: True})
        resumed_first = await _run(agent, prompt="pay", parent_id=run_id, resume={asked.approval_id: True})

        assert _approvals(resumed_second) == [] and _approvals(resumed_first) == []
        assert charges.made == [CARD, CARD]
        assert capture.seen and not any(CARD in seen for seen in capture.seen), "nothing exported holds the value"
        assert CARD.encode() not in (tmp_path / "second.db").read_bytes()


class TestTheRecord:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_holds_ids_only(self, kind, tmp_path):
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first, _ = await _pause(agent)
        stored = await _stored_span(provider, _final(first).run_id)
        record = stored.metadata["paused_calls"]

        assert record["as_stored"] == {"made_in": stored.call_id, "intact": [], "changed": ["call-charge"], "lost": 0}
        assert CARD not in json.dumps(record, default=str)
        assert CARD not in _stored_bytes(kind, tmp_path)

    @pytest.mark.parametrize("kind", KINDS)
    async def test_nothing_changed_nothing_added(self, kind, tmp_path):
        """A pause nothing redacted: the record is what it always was (and a provider with no redactor adds none)."""
        for provider in (_provider(kind, tmp_path / "a"), _provider(kind, tmp_path / "b", redactor=None)):
            agent = _agent(provider, _Charges(), model=_answering_model(_charge_call(card="plain")))
            first = await _run(agent, prompt="pay")
            record = (await _stored_span(provider, _final(first).run_id)).metadata["paused_calls"]
            assert "as_stored" not in record and set(record) == {"bindings", "tool_names", "waiting_on", "call_id"}


class TestOverHttp:
    """``POST /run`` / ``/stream`` with ``resume`` and ``context.parent_id``: the same resume, through the server.

    The server resolves a request's provider itself (the platform's, else the in-memory one), not the agent's, so
    the default one is the redacted provider here and the agent leaves its own unset: both requests store and read
    the same trace."""

    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_runs_once_as_made(self, route, elsewhere, monkeypatch):
        from fastapi.testclient import TestClient
        from timbal.server.http import create_app
        from timbal.server.jobs import JobStore
        from timbal.state import context as context_module
        from timbal.state.tracing.providers import TRACING_UNSET

        for name in ("TIMBAL_ORG_ID", "TIMBAL_APP_ID", "TIMBAL_API_KEY", "TIMBAL_API_TOKEN"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(context_module, "InMemoryTracingProvider", _provider("memory", None))
        fixtures = Path(__file__).parent.parent / "server" / "fixtures"
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{fixtures / 'policy_agent_fixture.py'}::policy_agent")
        charges = _Charges()
        asked_once = []

        def handler(messages):
            last = messages[-1]
            if last.role == "tool":
                result = next(c for c in last.content if isinstance(c, ToolResultContent))
                return "result: " + "".join(getattr(c, "text", "") for c in result.content)
            if asked_once:  # a resume that lost the paused turn's history must not pass by asking afresh
                return "nothing to charge"
            asked_once.append(True)
            return _charge_call()

        app = create_app()
        app.state.runnable = _agent(TRACING_UNSET, charges, model=TestModel(handler=handler))
        app.state.job_store = JobStore()
        client = TestClient(app)

        paused = client.post("/stream", json={"prompt": "pay"})
        events = [json.loads(line[len("data: ") :]) for line in paused.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["status"]["reason"] == "approval_required"
        run_id, approval_id = events[0]["run_id"], next(e["approval_id"] for e in events if e.get("approval_id"))
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = client.post(
            route, json={"prompt": "pay", "resume": {approval_id: True}, "context": {"parent_id": run_id}}
        )

        assert resumed.status_code == 200, resumed.text
        assert "approval_required" not in resumed.text, "not asked again"
        if elsewhere:
            assert charges.made == [] and "arguments_redacted" in resumed.text
        else:
            assert charges.made == [CARD] and f"charged {CARD}" in resumed.text


FORKED = textwrap.dedent(
    """
    import asyncio, json, os, sys
    from pathlib import Path
    from timbal import Agent, Tool
    from timbal.core.test_model import TestModel
    from timbal.guardrails import KeywordGuard, trace_redactor
    from timbal.state.tracing.providers.jsonl import JsonlTracingProvider
    from timbal.types.content import ToolUseContent
    from timbal.types.events import ApprovalEvent, OutputEvent
    from timbal.types.message import Message

    CARD = "4111-1111-SECRET"
    made = []

    def charge(card: str) -> str:
        made.append(card)
        return f"charged {card}"

    def model(messages):
        if messages[-1].role == "tool":
            return "done"
        call = ToolUseContent(id="call-charge", name="charge", input={"card": CARD})
        return Message(role="assistant", content=[call], stop_reason="tool_use")

    redactor = trace_redactor(KeywordGuard(banned=[CARD], action="redact"))
    provider = JsonlTracingProvider.configured(_path=Path(sys.argv[1]), _trace_redactor=redactor)
    agent = Agent(
        name="agent",
        model=TestModel(handler=model),
        tools=[Tool(name="charge", handler=charge, requires_approval=True)],
        tracing_provider=provider,
    )

    async def run(**kwargs):
        return [event async for event in agent(**kwargs)]

    first = asyncio.run(run(prompt="pay"))
    asked = next(event for event in first if isinstance(event, ApprovalEvent))
    parent = next(e for e in reversed(first) if isinstance(e, OutputEvent) and e.path == "agent").run_id

    def resume():
        events = asyncio.run(run(prompt="pay", parent_id=parent, resume={asked.approval_id: True}))
        return {
            "made": made,
            "asked": sum(isinstance(event, ApprovalEvent) for event in events),
            "refused": sum(isinstance(e, OutputEvent) and e.status.reason == "arguments_redacted" for e in events),
        }

    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        os.write(write, json.dumps(resume()).encode())
        os.close(write)
        os._exit(0)
    os.close(write)
    child = json.loads(os.read(read, 65536).decode())
    os.waitpid(pid, 0)
    print(json.dumps({"child": child, "parent": resume()}))
    """
)


class TestAFork:
    @pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is POSIX only")
    def test_a_child_does_not_hold_the_arguments(self, tmp_path):
        """A worker forked after the pause is another process: it refuses the call. The parent runs it as made."""
        out = subprocess.run(
            [sys.executable, "-c", FORKED, str(tmp_path / "traces.jsonl")], capture_output=True, text=True, timeout=60
        )
        assert out.returncode == 0, out.stderr[-2000:]
        report = json.loads(out.stdout.strip().splitlines()[-1])
        assert report["child"] == {"made": [], "asked": 0, "refused": 1}
        assert report["parent"] == {"made": [CARD], "asked": 0, "refused": 0}
        assert CARD not in (tmp_path / "traces.jsonl").read_text()


class TestWaitingCalls:
    def test_holds_the_latest_turns(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_MAX_TURNS", 2)
        for turn in ("a", "b", "c"):
            waiting_calls.hold(turn, [ToolUseContent(id="call", name="charge", input={"card": turn})])
        assert waiting_calls.held("a", "call", "charge") is None
        assert waiting_calls.held("c", "call", "charge") == {"card": "c"}

    def test_a_copy_under_one_id_and_name(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        made = {"card": {"number": CARD}}
        waiting_calls.hold(
            "turn",
            [
                ToolUseContent(id="call", name="charge", input=made),
                ToolUseContent(id="twice", name="charge", input={}),
                ToolUseContent(id="twice", name="charge", input={}),
            ],
        )
        made["card"]["number"] = "changed afterwards"
        given = waiting_calls.held("turn", "call", "charge")
        assert given == {"card": {"number": CARD}}
        given["card"]["number"] = "changed by a run"
        assert waiting_calls.held("turn", "call", "charge") == {"card": {"number": CARD}}
        assert waiting_calls.held("turn", "call", "refund") is None, "another tool's name"
        assert waiting_calls.held("turn", "twice", "charge") is None, "two calls under one id"

    def test_a_forked_child_holds_nothing(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        waiting_calls.hold("turn", [ToolUseContent(id="call", name="charge", input={"card": CARD})])
        lock = waiting_calls._LOCK
        monkeypatch.setattr(waiting_calls, "_LOCK", lock)  # put back at teardown
        waiting_calls._forget_after_fork()
        assert waiting_calls.held("turn", "call", "charge") is None and waiting_calls._LOCK is not lock

    def test_a_section_carried_on_keeps_what_it_did_not_list_unlisted(self):
        """A copy of a copy (an exporter's second provider): a call the first copy lost is never made intact by
        the second, and one the second changes leaves ``intact``."""

        class _Span:
            def __init__(self, call_id, metadata, dump):
                self.call_id, self.metadata, self._memory_dump = call_id, metadata, dump

        def batch(*calls):
            content = [{"type": "tool_use", "id": i, "name": "charge", "input": {"card": c}} for i, c in calls]
            return [
                {"role": "user", "content": [{"type": "text", "text": "pay"}]},
                {"role": "assistant", "content": content},
            ]

        section = {"made_in": "turn", "intact": ["call-a"], "changed": ["call-b"], "lost": 1}
        record = {"bindings": {}, "call_id": "span", "as_stored": section}
        first_copy = _Span("span", {"paused_calls": record}, batch(("call-a", "x"), ("call-b", "y"), ("call-c", "z")))
        second_copy = _Span(
            "span", {"paused_calls": dict(record)}, batch(("call-a", "x2"), ("call-b", "y"), ("call-c", "z"))
        )
        waiting_calls.mark_stored(first_copy, second_copy)
        assert second_copy.metadata["paused_calls"]["as_stored"] == {
            "made_in": "turn",
            "intact": [],
            "changed": ["call-b", "call-a"],
            "lost": 1,
        }
        assert first_copy.metadata["paused_calls"]["as_stored"] is section, "what it reads is never written"
