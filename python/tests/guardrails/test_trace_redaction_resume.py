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
from timbal import Agent, Tool, Workflow
from timbal.core.runnable import _approval_id_for
from timbal.core.test_model import TestModel
from timbal.core.tool_set import ToolSet
from timbal.errors import ApprovalStateUnreadable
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


def _section(span) -> dict:
    """The ``as_stored`` section of a stored paused turn's record."""
    return span.metadata["paused_calls"]["as_stored"]


def _changed(section) -> list[str]:
    """The ids of the waiting calls the store holds changed."""
    return sorted(i for i, entries in section["calls"].items() if any(entry is not None for entry in entries))


def _intact(section) -> list[str]:
    """The ids of the waiting calls the store holds as made."""
    return sorted(i for i, entries in section["calls"].items() if all(entry is None for entry in entries))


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
    monkeypatch.setattr(waiting_calls, "_held_bytes", 0)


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


def _unplaced(events) -> list[OutputEvent]:
    """Waiting calls the paused turn's record cannot place (a call the store lost may be this one): not run."""
    return [
        event
        for event in events
        if isinstance(event, OutputEvent) and event.path != "agent" and event.status.reason == "tool_not_found"
    ]


def _shows(events, value=CARD) -> bool:
    return value in json.dumps([event.model_dump() for event in events], default=str)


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
        assert _changed(_section(stored)) == ["call-charge"]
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
        assert _changed(_section(stored)) == ["call-b"], "the call that ran waits no more"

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
        set_run_context(None)  # a conversation of its own: not the run the previous one left current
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

    @pytest.mark.parametrize("masked", ["/charge [hidden]", "[hidden]"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_masked_text_runs_from_the_recorded_call(self, kind, masked, tmp_path):
        """A redactor that masks what the user typed and leaves the command's call as recorded: the command runs
        again from its call, not from the text, which ``main`` parsed again (and asked about ``[hidden]``)."""

        def mask_typed(value: Any) -> Any:
            if isinstance(value, dict):
                if value.get("role") == "user" and isinstance(value.get("content"), list):
                    return {**value, "content": [{"type": "text", "text": masked}]}
                return {key: mask_typed(item) for key, item in value.items()}
            if isinstance(value, list):
                return [mask_typed(item) for item in value]
            return value

        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=mask_typed)
        model = TestModel(responses=["must not be requested"])
        agent = Agent(name="agent", model=model, tools=[charges.tool(command="charge")], tracing_provider=provider)
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)
        stored = await _stored_span(provider, _final(first).run_id)
        assert _history(stored)[-2].collect_text() == masked

        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == [] and charges.made == [CARD]
        assert (_final(resumed).status.code, _final(resumed).output) == ("success", f"charged {CARD}")
        assert model.call_count == 0, "run again as the command: its output is the answer"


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
        assert _section(stored) == {"calls": {"call-charge": [True]}, "lost": 0}, "the finished call does not wait"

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
        section = _section(stored)
        assert (_intact(section), _changed(section), section["lost"]) == (["call-a"], ["call-b"], 0)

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
        section = _section(stored)
        assert (section["calls"], section["lost"]) == ({}, 1)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        (refused,) = _unplaced(resumed)
        assert "could not be checked" in refused.status.message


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
        assert _changed(_section(stored)) == ["call-pay"]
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
    @pytest.mark.parametrize("through", ["first", "second"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_each_provider_resumes_it_as_made(self, kind, through, tmp_path):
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
        made_in = (await _stored_span(first_provider, run_id)).metadata["paused_calls"]["made_in"]
        assert waiting_calls.held(made_in, "call-charge", 0, "charge") == {"card": CARD}, "neither provider wrote it"
        twice = await _stored_span(second, run_id)
        assert _changed(_section(twice)) == ["call-charge"] and twice.metadata["paused_calls"]["made_in"] == made_in
        assert _history(twice)[-1].content[0].input != {"card": PLACEHOLDER}, "the second redactor changed it again"

        resuming = agent if through == "first" else _agent(second, charges)
        resumed = await _run(resuming, prompt="pay", parent_id=run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]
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

        assert record["as_stored"] == {"calls": {"call-charge": [True]}, "lost": 0}, "ids only: never a value"
        assert record["made_in"] == stored.call_id, "where the calls are held: the span's own id"
        assert CARD not in json.dumps(record, default=str)
        assert CARD not in _stored_bytes(kind, tmp_path)

    @pytest.mark.parametrize("kind", KINDS)
    async def test_nothing_changed_nothing_added(self, kind, tmp_path):
        """A pause nothing redacted: the record is what it always was. Where the provider redacts, it says where the
        calls are held; a provider with no redactor (and no exporter) holds nothing, and its record is main's."""
        main = {"bindings", "tool_names", "waiting_on", "call_id"}
        for provider, record_keys in (
            (_provider(kind, tmp_path / "a"), {*main, "made_in"}),
            (_provider(kind, tmp_path / "b", redactor=None), main),
        ):
            agent = _agent(provider, _Charges(), model=_answering_model(_charge_call(card="plain")))
            first = await _run(agent, prompt="pay")
            stored = await _stored_span(provider, _final(first).run_id)
            record = stored.metadata["paused_calls"]
            assert "as_stored" not in record
            assert set(record) == record_keys
            held = waiting_calls.held(stored.call_id, "call-charge", 0, "charge")
            assert held == ({"card": "plain"} if "made_in" in record_keys else None)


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
            "ended": next(e for e in reversed(events) if isinstance(e, OutputEvent) and e.path == "agent").status.reason,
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
        """A worker forked after the pause is another process: it refuses the call, and its refusal is the answer's
        use (claimed): the parent, which holds the call, then stops at the claim instead of running it too."""
        out = subprocess.run(
            [sys.executable, "-c", FORKED, str(tmp_path / "traces.jsonl")], capture_output=True, text=True, timeout=60
        )
        assert out.returncode == 0, out.stderr[-2000:]
        report = json.loads(out.stdout.strip().splitlines()[-1])
        assert report["child"] == {"made": [], "asked": 0, "refused": 1, "ended": "end_turn"}
        assert report["parent"] == {"made": [], "asked": 0, "refused": 0, "ended": "approval_already_claimed"}
        assert CARD not in (tmp_path / "traces.jsonl").read_text()


def _dropping_the_call():
    """The card redactor, then every tool call taken out of the stored assistant messages."""
    base = _redactor()

    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            out = {key: drop(item) for key, item in value.items()}
            if out.get("role") == "assistant" and isinstance(out.get("content"), list):
                out["content"] = [
                    block
                    for block in out["content"]
                    if not (isinstance(block, dict) and block.get("type") == "tool_use")
                ]
            return out
        if isinstance(value, list):
            return [drop(item) for item in value]
        return value

    return lambda value: drop(base(value))


def _again():
    """A new top-level run in the same test: not the context the previous one left current."""
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)


class TestACallTheStoreLost:
    """A redactor that takes the waiting call out of the stored history: the record counts it as lost, and what was
    answered for it is never used (review: a ``Cancel`` called the model again and the run ended well)."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_cancel_ends_the_run_before_any_model_call(self, kind, tmp_path):
        charges = _Charges()
        model = _answering_model(_charge_call())
        provider = _provider(kind, tmp_path, redactor=_dropping_the_call())
        agent = _agent(provider, charges, model=model)
        first, asked = await _pause(agent)
        assert _section(await _stored_span(provider, _final(first).run_id)) == {"calls": {}, "lost": 1}
        calls = model.call_count

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel(reason="no")}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert charges.made == [] and model.call_count == calls

    @pytest.mark.parametrize("kind", KINDS)
    async def test_its_approval_is_not_used_by_the_call_made_again(self, kind, tmp_path):
        """The model, which no longer sees the call, makes it again: that one is asked about, not approved by the
        answer given for the call the store lost."""
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=_dropping_the_call())
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        (again,) = _approvals(resumed)
        assert again.approval_id == asked.approval_id and charges.made == []
        stored = await _stored_span(provider, _final(resumed).run_id)
        assert stored.metadata["calls_not_resumed"] == [
            {"tool_call_id": "call-charge", "tool": None, "made_for": None, "not_stored": True}
        ]


class TestATraceFromBefore:
    """A turn paused by a version before calls were held as made: its record has no ``made_in`` and no section."""

    async def test_a_command_main_left_waiting(self, tmp_path):
        """A JSONL trace ``origin/main`` (85367a0a) wrote: ``/charge original`` paused at its approval, stored by a
        redactor that masked the command's recorded call (``python/tests/fixtures/paused_command_main.jsonl``). Resumed by this
        version, with the same redactor, it runs as it would have on ``main``: once, on what the user typed, and
        without asking again."""

        def mask_the_call(value: Any) -> Any:
            if isinstance(value, dict):
                if value.get("type") == "tool_use":
                    return {**value, "input": {"card": "[hidden]"}}
                return {key: mask_the_call(item) for key, item in value.items()}
            if isinstance(value, list):
                return [mask_the_call(item) for item in value]
            return value

        path = tmp_path / "traces.jsonl"
        path.write_text((Path(__file__).parent.parent / "fixtures" / "paused_command_main.jsonl").read_text())
        (paused,) = [json.loads(line) for line in path.read_text().splitlines()]
        (record,) = [span["metadata"]["paused_calls"] for span in paused["spans"] if span["path"] == "agent"]
        assert "made_in" not in record and "as_stored" not in record, "written before either existed"
        ((approval_id,),) = record["waiting_on"].values()
        charges = _Charges()
        model = TestModel(responses=["must not be requested"])
        agent = Agent(
            name="agent",
            model=model,
            tools=[charges.tool(command="charge")],
            tracing_provider=JsonlTracingProvider.configured(_path=path, _trace_redactor=mask_the_call),
        )

        resumed = await _run(agent, prompt="/charge original", parent_id=paused["run_id"], resume={approval_id: True})

        assert _approvals(resumed) == [] and charges.made == ["original"]
        assert (_final(resumed).status.code, _final(resumed).output) == ("success", "charged original")
        assert model.call_count == 0

    @pytest.mark.parametrize("written_by", ["main", "this"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_command_whose_call_was_masked(self, kind, written_by, tmp_path, monkeypatch):
        """A redactor that masked the command's recorded call and left what the user typed. ``main`` ran such a
        command again from the text, and a trace it wrote still is (review: #402 asked about ``[hidden]``); one this
        version wrote runs from the recorded call, as made."""

        def mask_the_call(value: Any) -> Any:
            if isinstance(value, dict):
                if value.get("type") == "tool_use":
                    return {**value, "input": {"card": "[hidden]"}}
                return {
                    key: mask_the_call(item)
                    for key, item in value.items()
                    if not (written_by == "main" and key == "made_in")
                }
            if isinstance(value, list):
                return [mask_the_call(item) for item in value]
            return value

        if written_by == "main":
            monkeypatch.setattr("timbal.state.tracing.providers.base.mark_stored", lambda *_: None)
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=mask_the_call)
        model = TestModel(responses=["must not be requested"])
        agent = Agent(name="agent", model=model, tools=[charges.tool(command="charge")], tracing_provider=provider)
        first = await _run(agent, prompt="/charge original")
        (asked,) = _approvals(first)
        record = (await _stored_span(provider, _final(first).run_id)).metadata["paused_calls"]
        assert ("made_in" in record, "as_stored" in record) == (
            (False, False) if written_by == "main" else (True, True)
        )

        resumed = await _run(
            agent, prompt="/charge original", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == [] and charges.made == ["original"]
        assert model.call_count == 0


class TestAValueItsRedactorRetyped:
    """A redactor that turns ``1`` into ``true``: the same to Python's ``==``, another call to the approval id."""

    @pytest.mark.parametrize("given", [1, {"n": 1}, [1.0]], ids=["scalar", "nested", "float"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_made(self, kind, given, tmp_path):
        made: list[Any] = []

        def set_value(value: Any) -> str:
            made.append(value)
            return "set"

        def retype(value: Any) -> Any:
            if isinstance(value, bool):
                return value
            if isinstance(value, int | float) and value == 1:
                return True
            if isinstance(value, dict):
                return {key: retype(item) for key, item in value.items()}
            if isinstance(value, list):
                return [retype(item) for item in value]
            return value

        def in_calls(value: Any) -> Any:
            if isinstance(value, dict):
                if value.get("type") == "tool_use":
                    return {**value, "input": retype(value.get("input"))}
                return {key: in_calls(item) for key, item in value.items()}
            if isinstance(value, list):
                return [in_calls(item) for item in value]
            return value

        call = Message(
            role="assistant",
            content=[ToolUseContent(id="call-set", name="set_value", input={"value": given})],
            stop_reason="tool_use",
        )
        provider = _provider(kind, tmp_path, redactor=in_calls)
        agent = Agent(
            name="agent",
            model=_answering_model(call),
            tools=[Tool(name="set_value", handler=set_value, requires_approval=True)],
            tracing_provider=provider,
        )
        first = await _run(agent, prompt="set it")
        (asked,) = _approvals(first)
        assert _changed(_section(await _stored_span(provider, _final(first).run_id))) == ["call-set"]

        resumed = await _run(agent, prompt="set it", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and json.dumps(made) == json.dumps([given])


class TestTwoResumesOfOneTurn:
    @pytest.mark.parametrize("first_here", [True, False], ids=["here_first", "elsewhere_first"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_only_the_first_uses_the_answer(self, kind, first_here, tmp_path, monkeypatch):
        """A resume here (which runs the call as made) and one elsewhere (which refuses it) continue the same turn
        with the same approval: whichever comes first uses it (claimed), the other stops at the claim. So the call
        runs at most once, and never after another run has told the model it was not run."""
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        held = waiting_calls._HELD
        ended = {}
        for here in [first_here, not first_here]:
            if here:
                monkeypatch.setattr(waiting_calls, "_HELD", held)
            else:
                _elsewhere(monkeypatch)
            _again()
            resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
            assert _approvals(resumed) == []
            ended["here" if here else "elsewhere"] = (_final(resumed).status.reason, len(_refused(resumed)))

        if first_here:
            assert charges.made == [CARD]
            assert ended == {"here": ("end_turn", 0), "elsewhere": ("approval_already_claimed", 0)}
        else:
            assert charges.made == []
            assert ended == {"elsewhere": ("end_turn", 1), "here": ("approval_already_claimed", 0)}


class TestAResumeThatDoesNotAnswer:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_is_shown_nothing_and_runs_nothing(self, kind, tmp_path):
        """A run that continues the paused turn with no answer (a new prompt): the call is not given back, so no
        approval card or event shows what the store kept out, and it does not run."""
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, _ = await _pause(agent)

        resumed = await _run(agent, prompt="never mind", parent_id=_final(first).run_id)

        assert not _shows(resumed) and _approvals(resumed) == [] and charges.made == []
        assert len(_refused(resumed)) == 1


class TestCallsThatShareAnId:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_each_runs_once_as_made(self, kind, tmp_path):
        """Two calls under one id (a provider whose ids repeat): each is held, and given back, by its place."""
        charges = _Charges()
        cards = [CARD, CARD + "-2"]
        call = Message(
            role="assistant",
            content=[ToolUseContent(id="call-x", name="charge", input={"card": card}) for card in cards],
            stop_reason="tool_use",
        )
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges, model=_answering_model(call))
        first = await _run(agent, prompt="pay")
        asked = _approvals(first)
        assert sorted(event.input["card"] for event in asked) == sorted(cards)
        assert len(_section(await _stored_span(provider, _final(first).run_id))["calls"]["call-x"]) == 2

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={event.approval_id: True for event in asked}
        )

        assert _approvals(resumed) == [] and sorted(charges.made) == sorted(cards)


class TestACallersOwnHistory:
    @pytest.mark.parametrize("elsewhere", [False, True])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_as_made_runs_as_given(self, kind, elsewhere, tmp_path, monkeypatch):
        """A caller that kept the conversation as made (its own copy, not the store's) and passes it as
        ``messages``: its call is not the store's placeholder, so it runs as given, through the usual checks, in
        any process."""
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        if elsewhere:
            _elsewhere(monkeypatch)

        history = [Message(role="user", content=[TextContent(text="pay")]), _charge_call()]
        resumed = await _run(agent, messages=history, parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD] and _refused(resumed) == []


class TestARecordTheRedactorTook:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_call_is_refused_not_run_on_its_placeholder(self, kind, tmp_path):
        """A redactor that drops the paused turn's record: the copy gets one that says what changed and not where
        it is held, so the call is refused, here too, rather than run on the placeholder."""
        base = _redactor()

        def drop_record(value: Any) -> Any:
            value = base(value)
            if isinstance(value, dict) and "paused_calls" in value:
                return {key: item for key, item in value.items() if key != "paused_calls"}
            return value

        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=drop_record)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        record = (await _stored_span(provider, _final(first).run_id)).metadata["paused_calls"]
        assert set(record) == {"call_id", "as_stored"}

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [] and len(_refused(resumed)) == 1

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_comparison_that_fails_refuses_every_call(self, kind, tmp_path, monkeypatch):
        """The comparison itself failing (a history it cannot read): the save goes on, and the record says the calls
        cannot be placed, so none of them runs on what the store holds."""

        def broken(*_):
            raise RuntimeError("unexpected history")

        monkeypatch.setattr(waiting_calls, "_mark", broken)
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        assert _section(await _stored_span(provider, _final(first).run_id)) == {"calls": {}, "lost": 1}

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        (refused,) = _unplaced(resumed)
        assert "could not be checked" in refused.status.message


def _scrubbing(old: str, new: str):
    """The card redactor, then ``old`` replaced by ``new`` wherever it is a string: a dict's keys and values."""
    base = _redactor()

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            return new if value == old else value
        if isinstance(value, dict):
            return {scrub(key): scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return lambda value: scrub(base(value))


@pytest.mark.skipif(not hasattr(Agent, "_resumed_read"), reason="needs #401: a record carried onto a later pause")
class TestARecordCarriedOntoALaterPause:
    """With #401, a turn that resumes a paused one and pauses again before its calls run (a question in an override
    of ``resolve_memory``) carries the paused turn's record onto its own span, or says the record is that turn's
    (``from_parent``). Where the calls are held is the span that paused with them, whichever turn's store first
    changed them; and no provider's store gets back a value its own redactor took out."""

    @pytest.mark.parametrize("kind", CLAIMING)  # (configured in-memory providers share one store)
    async def test_a_second_providers_redaction_stays(self, kind, tmp_path):
        """A provider fed by an exporter, whose redactor scrubs the call's id (keys and values): its copy of the
        turn that paused again, with no history of its own, holds no trace of the id either."""
        from timbal.errors import Suspend

        asking: list[str] = []

        class Forgets(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                for question in asking:
                    try:
                        suspend({"question": question})
                    except Suspend:
                        get_run_context().current_span().memory = None
                        raise

        second = _provider(kind, tmp_path / "second", redactor=_scrubbing("call-charge", "[ID]"))
        provider = _provider(kind, tmp_path / "first", _exporters=[_Forward(second)])
        charges = _Charges()
        agent = Forgets(
            name="agent", model=_answering_model(_charge_call()), tools=[charges.tool()], tracing_provider=provider
        )
        first, asked = await _pause(agent)
        assert "call-charge" not in json.dumps((await _stored_span(second, _final(first).run_id)).metadata)
        asking.append("Go on?")
        _again()
        events = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [event for event in events if isinstance(event, InteractionEvent)]
        assert "call-charge" not in json.dumps((await _stored_span(second, _final(events).run_id)).metadata)

        _again()
        resumed = await _run(
            agent,
            prompt="pay",
            parent_id=_final(events).run_id,
            resume={asked.approval_id: True, question.interaction_id: "yes"},
        )

        assert _approvals(resumed) == [] and charges.made == [CARD]

    @pytest.mark.parametrize("how", ["override", "pre_hook"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_first_changed_by_the_later_pauses_store(self, kind, how, tmp_path):
        """The calls stored as made when the turn paused, then masked when the turn that resumed it paused again
        (masking turned on in between): given back from the span that paused with them, and run once as made."""
        masking: list[bool] = []
        base = _redactor()
        loaded: list[Message] = []
        asking: list[str] = []

        def from_the_app():
            if loaded:
                get_run_context().current_span().memory = list(loaded)

        class AsksAfterIt(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                for question in asking:
                    suspend({"question": question})

        provider = _provider(kind, tmp_path, redactor=lambda value: base(value) if masking else value)
        charges = _Charges()
        agent = AsksAfterIt(
            name="agent",
            model=_answering_model(_charge_call()),
            tools=[charges.tool()],
            tracing_provider=provider,
            pre_hook=from_the_app if how == "pre_hook" else None,
        )
        first, asked = await _pause(agent)
        assert "as_stored" not in (await _stored_span(provider, _final(first).run_id)).metadata["paused_calls"]
        if how == "pre_hook":
            loaded.extend(_history(await _stored_span(provider, _final(first).run_id)))
        masking.append(True)
        asking.append("Go on?")
        _again()
        events = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [event for event in events if isinstance(event, InteractionEvent)]
        assert _history(await _stored_span(provider, _final(events).run_id))[-1].content[0].input == {
            "card": PLACEHOLDER
        }
        loaded.clear()
        asking.clear()

        _again()
        resumed = await _run(
            agent,
            prompt="pay",
            parent_id=_final(events).run_id,
            resume={asked.approval_id: True, question.interaction_id: "yes"},
        )

        assert _approvals(resumed) == [] and charges.made == [CARD]

    @pytest.mark.parametrize("given", ["as_made", "edited"])
    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_callers_own_history_after_it(self, kind, elsewhere, given, tmp_path, monkeypatch):
        """The turn that paused again says its record is its parent's (``from_parent``); a caller then answers both
        with a history of its own (``messages=``): its call is not the stored placeholder, and runs as given, through
        the usual checks (review: the stored history was read from the turn in between, which holds none, so the
        caller's call was taken for the store's: refused elsewhere, swapped for the held input here)."""
        loaded: list[Message] = []
        asking: list[str] = []

        def from_the_app():
            if loaded:
                get_run_context().current_span().memory = list(loaded)

        class AsksAfterIt(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                for question in asking:
                    suspend({"question": question})

        provider = _provider(kind, tmp_path)
        charges = _Charges()
        agent = AsksAfterIt(
            name="agent",
            model=_answering_model(_charge_call()),
            tools=[charges.tool()],
            tracing_provider=provider,
            pre_hook=from_the_app,
        )
        first, asked = await _pause(agent)
        loaded.extend(_history(await _stored_span(provider, _final(first).run_id)))
        asking.append("Go on?")
        _again()
        second = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [event for event in second if isinstance(event, InteractionEvent)]
        assert (await _stored_span(provider, _final(second).run_id)).metadata["paused_calls"].get("from_parent")
        loaded.clear()
        if elsewhere:
            _elsewhere(monkeypatch)
        _again()

        card = CARD if given == "as_made" else "5555-OTHER"
        own = [Message(role="user", content=[TextContent(text="pay")]), _charge_call(card=card)]
        third = await _run(
            agent,
            messages=own,
            parent_id=_final(second).run_id,
            resume={asked.approval_id: True, question.interaction_id: "yes"},
        )

        assert _refused(third) == []
        if given == "as_made":
            assert charges.made == [CARD]
        else:  # another call than the one approved: asked about, never run on the held input
            assert CARD not in charges.made


@pytest.mark.skipif(not hasattr(Agent, "_resumed_read"), reason="needs #401: a record carried onto a later pause")
class TestATurnInBetweenWithNoMemory:
    """With #401: the turn that paused again stored no memory of its own (its override left it None) and carries the
    paused turn's record. A caller's own history then answers both: it is checked against the history a resume of
    that turn loads, the turn's before it (review: it was checked against none, so the caller's call was taken for
    the store's)."""

    @pytest.mark.parametrize("given", ["as_made", "edited"])
    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_callers_own_history(self, kind, elsewhere, given, tmp_path, monkeypatch):
        from timbal.errors import Suspend

        asking: list[str] = []

        class Forgets(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                for question in asking:
                    try:
                        suspend({"question": question})
                    except Suspend:
                        get_run_context().current_span().memory = None
                        raise

        provider = _provider(kind, tmp_path)
        charges = _Charges()
        agent = Forgets(
            name="agent", model=_answering_model(_charge_call()), tools=[charges.tool()], tracing_provider=provider
        )
        first, asked = await _pause(agent)
        asking.append("Go on?")
        _again()
        second = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [event for event in second if isinstance(event, InteractionEvent)]
        asking.clear()
        if elsewhere:
            _elsewhere(monkeypatch)
        _again()

        card = CARD if given == "as_made" else "5555-OTHER"
        own = [Message(role="user", content=[TextContent(text="pay")]), _charge_call(card=card)]
        third = await _run(
            agent,
            messages=own,
            parent_id=_final(second).run_id,
            resume={asked.approval_id: True, question.interaction_id: "yes"},
        )

        assert _refused(third) == []
        if given == "as_made":
            assert charges.made == [CARD]
        else:
            assert CARD not in charges.made


def _dropping(key: str):
    """A redactor that drops every value under ``key`` (``paused_calls``: the record; ``as_stored``: its section)."""

    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: drop(v) for k, v in value.items() if k != key}
        if isinstance(value, list):
            return [drop(v) for v in value]
        return value

    return drop


def _hiding_inputs(value: Any) -> Any:
    """A redactor that stores every tool call's input as ``null`` (which loads as ``{}``)."""
    if isinstance(value, dict):
        if value.get("type") == "tool_use":
            return {**value, "input": None}
        return {k: _hiding_inputs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_hiding_inputs(v) for v in value]
    return value


class TestASecondProvidersRedaction:
    """A provider fed by an exporter compares its copy with the trace as the agent made it, not with the copy it was
    given (review: its redactor dropped the section the first provider wrote, and its copy then said nothing of the
    placeholder it held)."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_dropped_section_is_written_again(self, kind, tmp_path):
        second = SqliteTracingProvider.configured(_path=tmp_path / "second.db", _trace_redactor=_dropping("as_stored"))
        charges = _Charges()
        first_provider = _provider(kind, tmp_path / "first", _exporters=[_Forward(second)])
        agent = _agent(first_provider, charges)
        first, asked = await _pause(agent)
        run_id = _final(first).run_id
        assert _changed(_section(await _stored_span(second, run_id))) == ["call-charge"]

        resumed = await _run(_agent(second, charges), prompt="pay", parent_id=run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_dropped_record_refuses_the_call(self, kind, tmp_path):
        """A redactor that drops the record leaves nothing to tell which cards the call waited on: it is refused,
        in this process too, and never asked about again on the placeholder."""
        second = SqliteTracingProvider.configured(
            _path=tmp_path / "second.db", _trace_redactor=_dropping("paused_calls")
        )
        charges = _Charges()
        first_provider = _provider(kind, tmp_path / "first", _exporters=[_Forward(second)])
        first, asked = await _pause(_agent(first_provider, charges))
        run_id = _final(first).run_id
        assert (await _stored_span(second, run_id)).metadata["paused_calls"] == {
            "call_id": (await _stored_span(second, run_id)).call_id,
            "as_stored": {"calls": {"call-charge": [True]}, "lost": 0},
        }

        resumed = await _run(_agent(second, charges), prompt="pay", parent_id=run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [] and len(_refused(resumed)) == 1

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_only_the_second_redacts(self, kind, elsewhere, tmp_path, monkeypatch):
        """The run's provider redacts nothing and hands the run on to one that does: the calls are held all the same
        (review: nothing was held, and the resume through the second provider was refused in this process too)."""
        second = SqliteTracingProvider.configured(_path=tmp_path / "second.db", _trace_redactor=_redactor())
        charges = _Charges()
        first_provider = _provider(kind, tmp_path / "first", redactor=None, _exporters=[_Forward(second)])
        first, asked = await _pause(_agent(first_provider, charges))
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = await _run(
            _agent(second, charges), prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == []
        assert (charges.made, len(_refused(resumed))) == (([], 1) if elsewhere else ([CARD], 0))


class TestAStoredNullInput:
    """A redactor that stores a call's input as ``null``, which loads as ``{}``: the ``{}`` is the store's, and the call
    is one the store changed (review: it was taken for a caller's own input, asked about again and, approved, run on
    the tool's defaults)."""

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_approved(self, kind, elsewhere, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path, redactor=_hiding_inputs), charges)
        first, asked = await _pause(agent)
        if elsewhere:
            _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == []
        assert (charges.made, len(_refused(resumed))) == (([], 1) if elsewhere else ([CARD], 0))

    @pytest.mark.parametrize("kind", KINDS)
    async def test_cancelled(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path, redactor=_hiding_inputs), charges)
        first, asked = await _pause(agent)

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel(reason="no")}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert charges.made == [] and _approvals(resumed) == []


class TestACommandTheStoreLost:
    """A slash command that paused, stored by a redactor that takes its recorded call out of the history: the resume
    does not read the command again from the stored text (review: it parsed the masked text and asked about the
    placeholder)."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_cancel_ends_the_run_before_any_model_call(self, kind, tmp_path):
        charges = _Charges()
        model = TestModel(responses=["done"])
        agent = Agent(
            name="agent",
            model=model,
            tools=[charges.tool(command="charge")],
            tracing_provider=_provider(kind, tmp_path, redactor=_dropping_the_call()),
        )
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)

        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel()}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert charges.made == [] and _approvals(resumed) == [] and model.call_count == 0

    @pytest.mark.parametrize("kind", KINDS)
    async def test_its_approval_runs_nothing(self, kind, tmp_path):
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=_dropping_the_call())
        agent = Agent(
            name="agent",
            model=TestModel(responses=["done"]),
            tools=[charges.tool(command="charge")],
            tracing_provider=provider,
        )
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)

        resumed = await _run(
            agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True}
        )

        assert _approvals(resumed) == [] and charges.made == []
        stored = await _stored_span(provider, _final(resumed).run_id)
        assert [entry["not_stored"] for entry in stored.metadata["calls_not_resumed"]] == [True]


class TestAStopGivenElsewhere:
    """A ``Cancel`` given for a call the store changed is claimed before it ends the run, as at the call's gate: a
    resume of the same turn that would run the call as made then stops at the claim (review: the refusing run ended
    before claiming, and the approval that came after ran the call)."""

    @pytest.mark.parametrize("redacted", [True, False])
    @pytest.mark.parametrize("cancel_here", [False, True], ids=["cancel_elsewhere", "cancel_here"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_only_the_first_answer_counts(self, kind, cancel_here, redacted, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path, redactor=... if redacted else None), charges)
        first, asked = await _pause(agent)
        parent = _final(first).run_id
        held = waiting_calls._HELD
        if not cancel_here:
            _elsewhere(monkeypatch)

        cancelled = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: Cancel(reason="no")})
        monkeypatch.setattr(waiting_calls, "_HELD", held)
        _again()
        approved = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})

        assert (_final(cancelled).status.code, _final(cancelled).status.reason) == ("cancelled", "cancelled")
        assert (_final(approved).status.code, _final(approved).status.reason) == (
            "cancelled",
            "approval_already_claimed",
        )
        assert charges.made == []

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_stop_after_the_call_ran_here(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first, asked = await _pause(agent)
        parent = _final(first).run_id

        approved = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})
        _elsewhere(monkeypatch)
        _again()
        cancelled = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: Cancel(reason="no")})

        assert charges.made == [CARD] and _final(approved).status.code == "success"
        assert (_final(cancelled).status.code, _final(cancelled).status.reason) == (
            "cancelled",
            "approval_already_claimed",
        )


class TestAnApprovalStateThatCannotBeRead:
    """The run continued cannot be read when the resume claims the answer of a call the store changed: the call fails
    as at its gate (not run, not claimed) and the turn goes on (review: ``ApprovalStateUnreadable`` failed the run)."""

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_the_call_fails_and_the_turn_goes_on(self, kind, elsewhere, tmp_path, monkeypatch):
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        model = _answering_model(_charge_call())
        agent = _agent(provider, charges, model=model)
        first, asked = await _pause(agent)
        if elsewhere:
            _elsewhere(monkeypatch)

        async def unreadable(*_):
            raise ApprovalStateUnreadable("store away")

        monkeypatch.setattr(RunContext, "_left_waiting", unreadable)
        calls = model.call_count
        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        # The model is called again (it may make the call again: its gate cannot read the state either, and fails).
        assert _final(resumed).status.code == "success" and model.call_count > calls
        assert charges.made == [] and _approvals(resumed) == []
        result = next(e for e in resumed if isinstance(e, OutputEvent) and e.path == "agent.charge")
        assert result.status.reason == ("arguments_redacted" if elsewhere else "approval_state_unreadable")
        assert not _shows(resumed)

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_cancel_given_then_is_not_acted_on(self, kind, redacted, tmp_path, monkeypatch):
        """As at the gate it answers, where nothing is redacted: a ``Cancel`` whose claim cannot be made ends nothing
        and is used up; a later resume that approves the card, the state readable again, runs the call once (review:
        the ``Cancel`` ended the run unclaimed, and the later approval ran the call after it)."""
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path, redactor=... if redacted else None), charges)
        first, asked = await _pause(agent)
        parent = _final(first).run_id
        readable = RunContext._left_waiting

        async def unreadable(*_):
            raise ApprovalStateUnreadable("store away")

        monkeypatch.setattr(RunContext, "_left_waiting", unreadable)
        _again()
        cancelled = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: Cancel(reason="no")})
        assert _final(cancelled).status.code == "success" and charges.made == []

        monkeypatch.setattr(RunContext, "_left_waiting", readable)
        _again()
        approved = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})
        assert _final(approved).status.code == "success"
        assert charges.made == [CARD]

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_claim_that_fails_fails_the_call_alone(self, kind, redacted, elsewhere, tmp_path, monkeypatch):
        """The provider's claim fails (a locked file, a platform error): as at the gate, the call fails, not the run
        (review: anything but ``ApprovalStateUnreadable`` escaped the run)."""
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=... if redacted else None)
        agent = _agent(provider, charges)
        first, asked = await _pause(agent)
        if elsewhere:
            _elsewhere(monkeypatch)

        async def broken(*_args, **_kwargs):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(provider, "claim_approval", classmethod(broken))
        _again()
        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        assert _final(resumed).status.code == "success", _final(resumed).error
        assert charges.made == []
        assert not redacted or not _shows(resumed)


class TestACallItsToolLeftThatCannotBeClaimed:
    """A call given back as made whose tool another provider has now (its binding no longer matches) and whose
    claim cannot be made: it is answered once, as refused (review: two results for one tool_use, which the next
    model call would be refused for)."""

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_one_result(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        seen: list[list[Message]] = []

        def handler(messages):
            seen.append(messages)
            return "ok" if messages[-1].role == "tool" else _charge_call()

        first, asked = await _pause(_agent(provider, charges, model=TestModel(handler=handler)))
        tool_set = _ChargeSet()
        tool_set._tool = charges.tool()
        moved = Agent(name="agent", model=TestModel(handler=handler), tools=[tool_set], tracing_provider=provider)

        async def unreadable(*_):
            raise ApprovalStateUnreadable("store away")

        monkeypatch.setattr(RunContext, "_left_waiting", unreadable)
        _again()
        resumed = await _run(moved, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert charges.made == []
        assert len([e for e in resumed if isinstance(e, OutputEvent) and e.path == "agent.charge"]) == 1
        results = [
            block.id
            for message in seen[-1]
            if message.role == "tool"
            for block in message.content
            if isinstance(block, ToolResultContent)
        ]
        assert results.count("call-charge") == 1


def _confirming(ran: list[str], provider, model=None) -> Agent:
    def confirm(card: str) -> str:
        answer = suspend({"question": "Charge it?"})
        ran.append(card)
        return f"{card}: {answer}"

    return Agent(
        name="agent",
        model=model or TestModel(responses=["noted"]),
        tools=[Tool(name="confirm", handler=confirm, command="confirm" if model is None else None)],
        tracing_provider=provider,
    )


class TestACommandsAnswers:
    """A slash command given back as made claims its answers first, as a call the model made does: a question's
    and a ``Cancel``, which no gate of the command's claims (review: an answer acted on elsewhere, or a ``Cancel``
    accepted, then the same card answered here ran the command)."""

    @pytest.mark.parametrize("first_here", [True, False], ids=["here_first", "elsewhere_first"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_only_the_first_resume_acts(self, kind, first_here, tmp_path, monkeypatch):
        ran: list[str] = []
        agent = _confirming(ran, _provider(kind, tmp_path))
        first = await _run(agent, prompt=f"/confirm {CARD}")
        (question,) = [event for event in first if isinstance(event, InteractionEvent)]
        held = waiting_calls._HELD
        ended = {}
        for here in (first_here, not first_here):
            if here:
                monkeypatch.setattr(waiting_calls, "_HELD", held)
            else:
                _elsewhere(monkeypatch)
            _again()
            resumed = await _run(
                agent,
                prompt=f"/confirm {CARD}",
                parent_id=_final(first).run_id,
                resume={question.interaction_id: "yes"},
            )
            ended[here] = _final(resumed).status.reason

        assert ran == ([CARD] if first_here else [])
        assert ended[not first_here] == "approval_already_claimed"

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_cancel_then_an_answer(self, kind, elsewhere, tmp_path, monkeypatch):
        ran: list[str] = []
        agent = _confirming(ran, _provider(kind, tmp_path))
        first = await _run(agent, prompt=f"/confirm {CARD}")
        (question,) = [event for event in first if isinstance(event, InteractionEvent)]
        parent = _final(first).run_id
        held = waiting_calls._HELD
        if elsewhere:
            _elsewhere(monkeypatch)
        _again()
        stopped = await _run(
            agent, prompt=f"/confirm {CARD}", parent_id=parent, resume={question.interaction_id: Cancel(reason="no")}
        )
        assert _final(stopped).status.code == "cancelled"

        monkeypatch.setattr(waiting_calls, "_HELD", held)
        _again()
        resumed = await _run(
            agent, prompt=f"/confirm {CARD}", parent_id=parent, resume={question.interaction_id: "yes"}
        )
        assert ran == []
        assert _final(resumed).status.reason == "approval_already_claimed"

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_claim_that_cannot_be_made_calls_no_model(self, kind, redacted, tmp_path, monkeypatch):
        """As at its gate where nothing is redacted: the command is decided on there, and no model runs (review: it
        went back as a pending call and the model was called after it)."""
        charges = _Charges()
        model = TestModel(responses=["the model answered"])
        agent = Agent(
            name="agent",
            model=model,
            tools=[charges.tool(command="charge")],
            tracing_provider=_provider(kind, tmp_path, redactor=... if redacted else None),
        )
        first = await _run(agent, prompt=f"/charge {CARD}")
        (asked,) = _approvals(first)

        async def unreadable(*_):
            raise ApprovalStateUnreadable("store away")

        monkeypatch.setattr(RunContext, "_left_waiting", unreadable)
        _again()
        await _run(agent, prompt=f"/charge {CARD}", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        assert charges.made == [] and model.call_count == 0

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_as_a_call_the_model_made(self, kind, tmp_path):
        ran: list[str] = []
        call = Message(
            role="assistant",
            content=[ToolUseContent(id="call-c", name="confirm", input={"card": CARD})],
            stop_reason="tool_use",
        )
        agent = _confirming(ran, _provider(kind, tmp_path), model=_answering_model(call))
        first = await _run(agent, prompt="pay")
        (question,) = [event for event in first if isinstance(event, InteractionEvent)]
        parent = _final(first).run_id
        _again()
        stopped = await _run(
            agent, prompt="pay", parent_id=parent, resume={question.interaction_id: Cancel(reason="no")}
        )
        assert _final(stopped).status.code == "cancelled"
        _again()
        resumed = await _run(agent, prompt="pay", parent_id=parent, resume={question.interaction_id: "yes"})
        assert ran == []
        assert _final(resumed).status.reason == "approval_already_claimed"


class TestAPartialResume:
    """A resume answers one of a turn's two changed calls: it runs that one as made and asks again about the other,
    which then waits in both turns. Only the call that ran stops being held (review: the whole turn was let go of,
    and a resume of the first turn that answered the second call refused it)."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_call_asked_again_is_still_held(self, kind, tmp_path):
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
        parent = _final(first).run_id

        _again()
        partly = await _run(agent, prompt="pay", parent_id=parent, resume={asked[CARD]: True})
        assert charges.made == [CARD]
        assert [event.input["card"] for event in _approvals(partly)] == [CARD + "-2"]

        _again()
        through_the_first = await _run(agent, prompt="pay", parent_id=parent, resume={asked[CARD + "-2"]: True})
        assert charges.made == [CARD, CARD + "-2"]
        assert not [event for event in _refused(through_the_first) if event.status.reason != "arguments_redacted"]

    def test_release_lets_go_of_the_calls_that_ran(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_held_bytes", 0)
        waiting_calls.hold(
            "turn",
            [
                ToolUseContent(id="a", name="charge", input={"card": "1"}),
                ToolUseContent(id="b", name="charge", input={"card": "2"}),
            ],
        )
        whole = waiting_calls._held_bytes
        waiting_calls.release("turn", [("a", 0), ("missing", 0), ("b", 3)])
        assert waiting_calls.held("turn", "a", 0, "charge") is None
        assert waiting_calls.held("turn", "b", 0, "charge") == {"card": "2"}
        assert 0 < waiting_calls._held_bytes < whole
        waiting_calls.release("turn", [("b", 0)])
        assert waiting_calls._held_bytes == 0 and not waiting_calls._HELD


class TestAQuestionBeforeTheToolLoop:
    """A turn whose calls the store changed, then a resume that pauses before it has a history of its own (its
    system prompt asks a question), then the run that answers both (review: the record it is bound by is None, and
    the resume failed reading it)."""

    @pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
    @pytest.mark.parametrize("redacted", [True, False])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_answer_to_both(self, kind, redacted, elsewhere, tmp_path, monkeypatch):
        asking: list[bool] = []

        def system_prompt() -> str:
            return f"Use account {suspend({'question': 'Which account?'})}." if asking else "You pay."

        charges = _Charges()
        agent = _agent(
            _provider(kind, tmp_path, redactor=... if redacted else None), charges, system_prompt=system_prompt
        )
        first, asked = await _pause(agent)
        asking.append(True)
        _again()
        second = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [e for e in second if isinstance(e, InteractionEvent)]
        if elsewhere:
            _elsewhere(monkeypatch)
        _again()

        third = await _run(
            agent,
            prompt="pay",
            parent_id=_final(second).run_id,
            resume={asked.approval_id: True, question.interaction_id: "main"},
        )

        assert _final(third).status.code == "success" and _approvals(third) == []
        refused = elsewhere and redacted
        assert (charges.made, len(_refused(third))) == (([], 1) if refused else ([CARD], 0))

    @pytest.mark.parametrize("redacted", [True, False])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_question_answered_alone(self, kind, redacted, tmp_path):
        """A run that answers only the question is a resume of the turn: the call is asked about again, as made, as
        where nothing is redacted (review: it was refused, as for a new prompt)."""
        asking: list[bool] = []

        def system_prompt() -> str:
            return f"Use account {suspend({'question': 'Which account?'})}." if asking else "You pay."

        charges = _Charges()
        agent = _agent(
            _provider(kind, tmp_path, redactor=... if redacted else None), charges, system_prompt=system_prompt
        )
        first, asked = await _pause(agent)
        asking.append(True)
        _again()
        second = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})
        (question,) = [e for e in second if isinstance(e, InteractionEvent)]
        _again()

        third = await _run(
            agent, prompt="pay", parent_id=_final(second).run_id, resume={question.interaction_id: "main"}
        )

        assert _refused(third) == []
        assert [event.approval_id for event in _approvals(third)] == [asked.approval_id]
        assert charges.made == []


def _batch_of_two() -> Message:
    return Message(
        role="assistant",
        content=[
            ToolUseContent(id="call-c", name="charge", input={"card": CARD}),
            ToolUseContent(id="call-g", name="charge", input={"card": "plain"}),
        ],
        stop_reason="tool_use",
    )


class TestACancelOfAnotherCallOfTheBatch:
    """A batch of a call the store changed and one it holds as made, the second answered with a ``Cancel``: the run
    that stops on it claims it first, as that call's gate would (review: it stopped unclaimed, and a later approval
    of the same card ran the call)."""

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_then_an_approval(self, kind, redacted, tmp_path, monkeypatch):
        charges = _Charges()
        provider = _provider(kind, tmp_path, redactor=... if redacted else None)
        agent = _agent(provider, charges, model=_answering_model(_batch_of_two()))
        first = await _run(agent, prompt="pay")
        cards = {event.input["card"]: event.approval_id for event in _approvals(first)}
        parent = _final(first).run_id
        held = waiting_calls._HELD
        _elsewhere(monkeypatch)
        _again()
        stopped = await _run(agent, prompt="pay", parent_id=parent, resume={cards["plain"]: Cancel(reason="no")})
        assert (_final(stopped).status.code, _final(stopped).status.reason) == ("cancelled", "cancelled")

        monkeypatch.setattr(waiting_calls, "_HELD", held)
        _again()
        await _run(agent, prompt="pay", parent_id=parent, resume={cards["plain"]: True, cards[CARD]: True})
        assert "plain" not in charges.made

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_with_the_state_unreadable(self, kind, redacted, tmp_path, monkeypatch):
        """Its claim cannot be made: the ``Cancel`` ends nothing, as at its gate, and nothing runs."""
        charges = _Charges()
        agent = _agent(
            _provider(kind, tmp_path, redactor=... if redacted else None),
            charges,
            model=_answering_model(_batch_of_two()),
        )
        first = await _run(agent, prompt="pay")
        cards = {event.input["card"]: event.approval_id for event in _approvals(first)}

        async def unreadable(*_):
            raise ApprovalStateUnreadable("store away")

        monkeypatch.setattr(RunContext, "_left_waiting", unreadable)
        _again()
        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={cards[CARD]: True, cards["plain"]: Cancel()}
        )
        assert charges.made == []
        assert _final(resumed).status.code != "cancelled"


class TestACommandsStep:
    """A slash command whose workflow step asks, its card waiting in two turns: a resume that gives an answer for
    something else is a resume all the same, so the command is given back and its step asks again (now waiting in
    the first turn and that one). The command's claim is made under the key the step's gate uses (the run the card
    first waited in), so whichever resume acts on the card first, through either turn, the other stops at the claim
    (review: the command claimed under its own call id, which its step's gate does not wait under)."""

    async def _waiting_twice(self, agent):
        first = await _run(agent, prompt=f"/pay {CARD}")
        (asked,) = _approvals(first)
        _again()
        between = await _run(agent, prompt=f"/pay {CARD}", parent_id=_final(first).run_id, resume={"other": True})
        assert [event.approval_id for event in _approvals(between)] == [asked.approval_id]
        return _final(first).run_id, _final(between).run_id, asked.approval_id

    def _agent(self, made, kind, tmp_path, redacted) -> Agent:
        def charge(card: str) -> str:
            made.append(card)
            return "charged"

        pay = Workflow(name="pay", command="pay").step(Tool(name="charge", handler=charge, requires_approval=True))
        return Agent(
            name="agent",
            model=TestModel(responses=["the model answered"]),
            tools=[pay],
            tracing_provider=_provider(kind, tmp_path, redactor=... if redacted else None),
        )

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_cancel_elsewhere_then_an_approval_here(self, kind, redacted, tmp_path, monkeypatch):
        made: list[str] = []
        agent = self._agent(made, kind, tmp_path, redacted)
        first, between, card = await self._waiting_twice(agent)
        held = waiting_calls._HELD
        _elsewhere(monkeypatch)
        _again()
        stopped = await _run(agent, prompt=f"/pay {CARD}", parent_id=between, resume={card: Cancel(reason="no")})
        assert _final(stopped).status.code == "cancelled"

        monkeypatch.setattr(waiting_calls, "_HELD", held)
        _again()
        approved = await _run(agent, prompt=f"/pay {CARD}", parent_id=first, resume={card: True})
        assert made == []
        assert _final(approved).status.reason == "approval_already_claimed"

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_an_approval_here_then_one_elsewhere(self, kind, redacted, tmp_path, monkeypatch):
        made: list[str] = []
        agent = self._agent(made, kind, tmp_path, redacted)
        first, between, card = await self._waiting_twice(agent)
        _again()
        await _run(agent, prompt=f"/pay {CARD}", parent_id=first, resume={card: True})
        assert made == [CARD]

        _elsewhere(monkeypatch)
        _again()
        there = await _run(agent, prompt=f"/pay {CARD}", parent_id=between, resume={card: True})
        assert (_final(there).status.code, _final(there).status.reason) == ("cancelled", "approval_already_claimed")
        assert made == [CARD]


class TestASubAgentsAnswers:
    """A batch of a call to a sub-agent (whose prompt the store changed; its own tool asks) and a root call, partly
    resumed so the sub-agent's card waits in both turns: whichever resume acts on that card first, the other stops at
    the claim, the two claims being made under one key."""

    def _setup(self, kind, tmp_path):
        inner, outer = _Charges(), _Charges()

        def payer_model(messages):
            if messages[-1].role == "tool":
                return "paid"
            card = messages[-1].collect_text().split()[-1]
            return Message(
                role="assistant",
                content=[ToolUseContent(id="call-inner", name="charge", input={"card": card})],
                stop_reason="tool_use",
            )

        payer = Agent(name="payer", description="Pays.", model=TestModel(handler=payer_model), tools=[inner.tool()])
        batch = Message(
            role="assistant",
            content=[
                ToolUseContent(id="call-pay", name="payer", input={"prompt": f"pay with {CARD}"}),
                ToolUseContent(id="call-c", name="charge", input={"card": "plain"}),
            ],
            stop_reason="tool_use",
        )

        def root_model(messages):
            return "done" if messages[-1].role == "tool" else batch

        agent = Agent(
            name="agent",
            model=TestModel(handler=root_model),
            tools=[payer, outer.tool()],
            tracing_provider=_provider(kind, tmp_path),
        )
        return agent, inner, outer

    async def _partly(self, agent):
        first = await _run(agent, prompt="pay")
        cards = {event.path: event.approval_id for event in _approvals(first)}
        partly = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={cards["agent.charge"]: True})
        assert [event.approval_id for event in _approvals(partly)] == [cards["agent.payer.charge"]]
        return _final(first).run_id, _final(partly).run_id, cards["agent.payer.charge"]

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_here_then_elsewhere(self, kind, tmp_path, monkeypatch):
        agent, inner, outer = self._setup(kind, tmp_path)
        first, between, card = await self._partly(agent)
        assert outer.made == ["plain"]
        await _run(agent, prompt="pay", parent_id=first, resume={card: True})
        assert inner.made == [CARD]

        _elsewhere(monkeypatch)
        there = await _run(agent, prompt="pay", parent_id=between, resume={card: True})
        assert inner.made == [CARD]
        assert (_final(there).status.code, _final(there).status.reason) == ("cancelled", "approval_already_claimed")

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_cancel_elsewhere_then_an_approval_here(self, kind, tmp_path, monkeypatch):
        agent, inner, _ = self._setup(kind, tmp_path)
        first, between, card = await self._partly(agent)
        held = waiting_calls._HELD
        _elsewhere(monkeypatch)
        stopped = await _run(agent, prompt="pay", parent_id=between, resume={card: Cancel(reason="no")})
        assert (_final(stopped).status.code, _final(stopped).status.reason) == ("cancelled", "cancelled")

        monkeypatch.setattr(waiting_calls, "_HELD", held)
        here = await _run(agent, prompt="pay", parent_id=first, resume={card: True})
        assert inner.made == []
        assert _final(here).status.reason == "approval_already_claimed"


class TestACallWithTwoCards:
    """A sub-agent call (its prompt changed by the store) waiting on the cards of its two gated calls: the claims a
    resume makes for it are all or nothing, so a card is never left claimed by a run that does not act on it."""

    def _setup(self, kind, tmp_path, redacted):
        inner = _Charges()

        def payer_model(messages):
            if messages[-1].role == "tool":
                return "paid"
            card = messages[-1].collect_text().split()[-1]
            return Message(
                role="assistant",
                content=[
                    ToolUseContent(id="call-i1", name="charge", input={"card": card}),
                    ToolUseContent(id="call-i2", name="charge", input={"card": card + "-2"}),
                ],
                stop_reason="tool_use",
            )

        payer = Agent(name="payer", description="Pays.", model=TestModel(handler=payer_model), tools=[inner.tool()])
        batch = Message(
            role="assistant",
            content=[ToolUseContent(id="call-pay", name="payer", input={"prompt": f"pay with {CARD}"})],
            stop_reason="tool_use",
        )
        provider = _provider(kind, tmp_path, redactor=... if redacted else None)
        agent = Agent(
            name="agent",
            model=TestModel(handler=lambda messages: "done" if messages[-1].role == "tool" else batch),
            tools=[payer],
            tracing_provider=provider,
        )
        return agent, inner, provider

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_claim_that_fails_on_the_second_card(self, kind, redacted, tmp_path, monkeypatch):
        """Rule 19: the resume whose second claim fails acts on neither card and leaves both free, so a later resume
        decides on both as if its answers never came (review: the first card stayed claimed, and never ran)."""
        agent, inner, provider = self._setup(kind, tmp_path, redacted)
        first = await _run(agent, prompt="pay")
        cards = [event.approval_id for event in _approvals(first)]
        assert len(cards) == 2
        real = provider.claim_approval.__func__
        calls = {"n": 0}

        async def flaky(cls, *args):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("database is locked")
            return await real(cls, *args)

        monkeypatch.setattr(provider, "claim_approval", classmethod(flaky))
        _again()
        await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume=dict.fromkeys(cards, True))

        monkeypatch.setattr(provider, "claim_approval", classmethod(real))
        _again()
        await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume=dict.fromkeys(cards, True))
        assert sorted(inner.made) == [CARD, CARD + "-2"]

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_run_that_loses_one_card(self, kind, redacted, tmp_path):
        """P answers the second card only (its charge runs, the first is asked again); Q, a resume of the first turn,
        answers both and loses the second; R, a resume of P, answers the first: each charge runs once (review: Q
        kept the first card claimed and stopped, and R lost it, so it never ran)."""
        agent, inner, _ = self._setup(kind, tmp_path, redacted)
        first = await _run(agent, prompt="pay")
        by_card = {event.input["card"]: event.approval_id for event in _approvals(first)}
        c1, c2 = by_card[CARD], by_card[CARD + "-2"]
        _again()
        p = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={c2: True})
        assert inner.made == [CARD + "-2"] and [event.approval_id for event in _approvals(p)] == [c1]
        _again()
        await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={c1: True, c2: True})
        _again()
        await _run(agent, prompt="pay", parent_id=_final(p).run_id, resume={c1: True})
        assert sorted(inner.made) == [CARD, CARD + "-2"]


class TestACallToldItDidNotRun:
    """Rule 9: a call refused elsewhere (the model is told it did not run) is decided on there, answered or not: its
    cards are claimed, so a resume in the process that holds it does not run it after (review: a card it was not
    answered on stayed free, and the call ran here after the other run told its model it had not)."""

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_then_an_approval_here(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges, model=_answering_model(_batch_of_two()))
        first = await _run(agent, prompt="pay")
        cards = {event.input["card"]: event.approval_id for event in _approvals(first)}
        held = waiting_calls._HELD
        _elsewhere(monkeypatch)
        _again()
        told = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={cards["plain"]: True})
        assert [event.status.reason for event in _refused(told)] == ["arguments_redacted"]
        assert charges.made == ["plain"]

        monkeypatch.setattr(waiting_calls, "_HELD", held)
        _again()
        here = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={cards[CARD]: True})
        assert CARD not in charges.made
        assert _final(here).status.reason == "approval_already_claimed"


class TestARunThatStopsBeforeItsBatch:
    """A run that stops before anything of its batch runs (it lost a card to another run, or a Cancel) lets go of the
    claims it took for the batch and will not act on: the call it approved still runs once, through the turn that
    went on (review: it kept the claim, and the approved call never ran)."""

    @pytest.mark.parametrize("redacted", [True, False], ids=["redacted", "unredacted"])
    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_stale_resume_that_loses_a_card(self, kind, redacted, tmp_path):
        other = CARD + "-2"
        both = Message(
            role="assistant",
            content=[
                ToolUseContent(id="call-a", name="charge", input={"card": CARD}),
                ToolUseContent(id="call-b", name="charge", input={"card": other}),
            ],
            stop_reason="tool_use",
        )
        charges = _Charges()
        agent = _agent(
            _provider(kind, tmp_path, redactor=... if redacted else None), charges, model=_answering_model(both)
        )
        first = await _run(agent, prompt="pay")
        asked = {event.input["card"]: event.approval_id for event in _approvals(first)}
        _again()
        partly = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked[other]: True})
        assert charges.made == [other]
        # A stale client continuing the first turn approves a and cancels b (approved and run already).
        _again()
        await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked[CARD]: True, asked[other]: Cancel()}
        )
        _again()
        await _run(agent, prompt="pay", parent_id=_final(partly).run_id, resume={asked[CARD]: True})
        assert sorted(charges.made) == sorted([CARD, other])


class _Span:
    def __init__(self, call_id, metadata, dump):
        self.call_id, self.metadata, self._memory_dump = call_id, metadata, dump


def _batch_dump(*calls):
    content = [{"type": "tool_use", "id": i, "name": n, "input": {"card": c}} for i, n, c in calls]
    return [{"role": "user", "content": [{"type": "text", "text": "pay"}]}, {"role": "assistant", "content": content}]


class TestWaitingCalls:
    def test_a_stored_history_not_read_tells_no_call_apart(self):
        """A record says a store changed the call, and the stored history it would be told apart by cannot be read:
        it is not run, neither given back nor taken for a caller's own."""
        section = waiting_calls.StoredAs({"call": (True,)}, 0)
        assert waiting_calls.stored_call([section], "call", 0, {"card": "x"}, waiting_calls.NOT_READ) == "unplaced"
        assert waiting_calls.stored_call([section], "call", 0, {"card": "x"}) == "changed"
        intact = waiting_calls.StoredAs({"call": (None,)}, 0)
        assert waiting_calls.stored_call([intact], "call", 0, {"card": "x"}, waiting_calls.NOT_READ) == "given"

    def test_holds_at_most_its_bytes(self, monkeypatch):
        """The latest turns up to ``_MAX_BYTES`` of inputs in all; a turn larger than that alone is not held."""
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_held_bytes", 0)
        monkeypatch.setattr(waiting_calls, "_MAX_BYTES", 40)
        for turn in ("a", "b", "c"):
            waiting_calls.hold(turn, [ToolUseContent(id="call", name="charge", input={"card": turn * 4})])
        assert waiting_calls._held_bytes <= 40
        assert waiting_calls.held("a", "call", 0, "charge") is None, "the oldest went first"
        assert waiting_calls.held("c", "call", 0, "charge") == {"card": "cccc"}
        waiting_calls.hold("big", [ToolUseContent(id="call", name="charge", input={"card": "x" * 50})])
        assert waiting_calls.held("big", "call", 0, "charge") is None
        assert waiting_calls.held("c", "call", 0, "charge") == {"card": "cccc"}, "and pushed nothing out"
        waiting_calls.hold("c", [])
        waiting_calls.release("b")
        assert waiting_calls._held_bytes == 0 and not waiting_calls._HELD

    def test_holds_the_latest_turns(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_held_bytes", 0)
        monkeypatch.setattr(waiting_calls, "_MAX_TURNS", 2)
        for turn in ("a", "b", "c"):
            waiting_calls.hold(turn, [ToolUseContent(id="call", name="charge", input={"card": turn})])
        assert waiting_calls.held("a", "call", 0, "charge") is None
        assert waiting_calls.held("c", "call", 0, "charge") == {"card": "c"}
        waiting_calls.release("c")
        assert waiting_calls.held("c", "call", 0, "charge") is None

    def test_a_copy_by_id_place_and_name(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_held_bytes", 0)
        made = {"card": {"number": CARD}}
        waiting_calls.hold(
            "turn",
            [
                ToolUseContent(id="call", name="charge", input=made),
                ToolUseContent(id="twice", name="charge", input={"card": "first"}),
                ToolUseContent(id="twice", name="charge", input={"card": "second"}),
            ],
        )
        made["card"]["number"] = "changed afterwards"
        given = waiting_calls.held("turn", "call", 0, "charge")
        assert given == {"card": {"number": CARD}}
        given["card"]["number"] = "changed by a run"
        assert waiting_calls.held("turn", "call", 0, "charge") == {"card": {"number": CARD}}
        assert waiting_calls.held("turn", "call", 0, "refund") is None, "another tool's name"
        assert [waiting_calls.held("turn", "twice", k, "charge") for k in (0, 1, 2)] == [
            {"card": "first"},
            {"card": "second"},
            None,
        ], "calls that share an id, each in its place"

    def test_a_forked_child_holds_nothing(self, monkeypatch):
        monkeypatch.setattr(waiting_calls, "_HELD", OrderedDict())
        monkeypatch.setattr(waiting_calls, "_held_bytes", 0)
        waiting_calls.hold("turn", [ToolUseContent(id="call", name="charge", input={"card": CARD})])
        lock = waiting_calls._LOCK
        monkeypatch.setattr(waiting_calls, "_LOCK", lock)  # put back at teardown
        waiting_calls._forget_after_fork()
        assert waiting_calls.held("turn", "call", 0, "charge") is None and waiting_calls._LOCK is not lock

    def test_what_a_resume_does_with_each_call(self):
        section = waiting_calls.StoredAs({"kept": (False,), "masked": (True,)}, 0)
        sections = [section]
        placeholder = {"card": PLACEHOLDER}
        stored = waiting_calls.stored_inputs(_batch_dump(("kept", "charge", "x"), ("masked", "charge", PLACEHOLDER)))
        assert waiting_calls.stored_call(sections, "kept", 0, {"card": "x"}, stored) == "given"
        assert waiting_calls.stored_call(sections, "masked", 0, placeholder, stored) == "changed"
        assert waiting_calls.stored_call(sections, "masked", 0, {"card": CARD}, stored) == "given", "a caller's own"
        assert waiting_calls.stored_call(sections, "masked", 0, {"card": CARD}) == "changed", "nothing to tell it by"
        assert waiting_calls.stored_call(sections, "masked", 1, placeholder) == "unplaced"
        assert waiting_calls.stored_call(sections, "other", 0, {}) == "given", "nothing lost: not one that waited"
        assert waiting_calls.stored_call([section._replace(lost=1)], "other", 0, {}) == "unplaced"
        unreadable = waiting_calls.stored_as({"as_stored": {"calls": [], "lost": 0}})
        assert waiting_calls.stored_call([unreadable], "kept", 0, {}) == "unplaced", "a section it cannot read"
        other = waiting_calls.StoredAs({"kept": (True,)}, 1)
        assert waiting_calls.stored_call([section, other], "kept", 0, {"card": "x"}, stored) == "changed", "any copy's"
        assert waiting_calls.stored_call([section, other], "gone", 0, {}) == "unplaced", "a call a copy lost"

    def test_the_stored_history_is_read_as_the_resume_loads_it(self):
        """A stored ``null`` input loads as ``{}``: that ``{}`` is the store's, not a caller's own (review: it was taken
        for a caller's input and run as given)."""
        dump = _batch_dump(("call", "charge", PLACEHOLDER))
        dump[-1]["content"][0]["input"] = None
        stored = waiting_calls.stored_inputs(dump)
        assert stored == {"call": ("{}",)}
        section = waiting_calls.StoredAs({"call": (True,)}, 0)
        assert waiting_calls.stored_call([section], "call", 0, {}, stored) == "changed"
        unreadable = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": {"x": 1}, "name": "c", "input": {}}]}
        ]
        assert waiting_calls.stored_inputs(unreadable) is None, "a history it cannot load: not known"

    def test_a_section_carried_on_keeps_what_was_lost_lost(self):
        """A copy of a copy (an exporter's second provider): a call the first copy lost is never placed by the
        second, one it changed stays changed, and one the second changes is changed."""
        section = {"calls": {"call-a": [None], "call-b": [True]}, "lost": 1}
        record = {"bindings": {}, "call_id": "span", "as_stored": section}
        dump = _batch_dump(("call-a", "charge", "x"), ("call-b", "charge", "y"), ("call-c", "charge", "z"))
        first_copy = _Span("span", {"paused_calls": record}, dump)
        second_dump = _batch_dump(("call-a", "charge", "x2"), ("call-b", "charge", "y"), ("call-c", "charge", "z"))
        second_copy = _Span("span", {"paused_calls": dict(record)}, second_dump)
        waiting_calls.mark_stored(first_copy, second_copy)
        assert second_copy.metadata["paused_calls"]["as_stored"] == {
            "calls": {"call-a": [True], "call-b": [True]},
            "lost": 1,
        }
        assert first_copy.metadata["paused_calls"]["as_stored"] is section, "what it reads is never written"

    def test_a_copy_it_cannot_read_refuses_every_call(self):
        """A redactor that turns a waiting call's id into an object: the save goes on, and no call of the turn
        runs on what the copy holds."""
        record = {"bindings": {}, "call_id": "span"}
        live = _Span("span", {"paused_calls": record}, _batch_dump(("call-a", "charge", CARD)))
        stored_dump = _batch_dump(("call-a", "charge", PLACEHOLDER))
        stored_dump[1]["content"][0]["id"] = {"redacted": True}
        stored = _Span("span", {"paused_calls": dict(record)}, stored_dump)
        waiting_calls.mark_stored(live, stored)
        assert stored.metadata["paused_calls"]["as_stored"] == {"calls": {}, "lost": 1}

    @pytest.mark.parametrize("how", ["dropped", "rewritten"])
    def test_a_record_the_redactor_took_gets_a_section_of_its_own(self, how):
        """A redactor that drops the paused turn's record, or rewrites it: the copy gets one with the span's id and
        the section alone, so the resume refuses what it cannot give back rather than run the placeholder."""
        live = _Span("span", {"paused_calls": {"bindings": {}, "call_id": "span"}}, _batch_dump(("c", "charge", CARD)))
        copied = {} if how == "dropped" else {"paused_calls": {"call_id": "[REDACTED]", "bindings": {"c": "x"}}}
        stored = _Span("span", copied, _batch_dump(("c", "charge", PLACEHOLDER)))
        waiting_calls.mark_stored(live, stored)
        assert stored.metadata["paused_calls"] == {
            "call_id": "span",
            "as_stored": {"calls": {"c": [True]}, "lost": 0},
        }
