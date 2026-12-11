"""A turn left waiting on a call whose arguments the trace redactor changes, and the run that resumes it.

A turn that pauses (an approval, a question, a slash command that asks) is continued by a run that reads its
history back from the tracing provider and runs the waiting calls with the arguments stored there. With a
``_trace_redactor`` those are the placeholders (``card="[REDACTED]"``): the approval id (the call's path and
arguments, and the tool it is bound to) no longer matched the one the person answered, so the gate asked again,
and approved there, the tool ran on the placeholder. Each resume asked again, or charged ``[REDACTED]``.

What is stored stays redacted. The process that paused the turn keeps the arguments as they were, in memory only,
and a resume there runs the call as it was made (the same approval id, the same claim); a resume anywhere else
(another worker, a restart) does not run it on the placeholder, and says why.
"""

import asyncio
import json
import sqlite3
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
)
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.state.tracing.providers.jsonl import JsonlTracingProvider
from timbal.state.tracing.providers.sqlite import SqliteTracingProvider
from timbal.types.approval import Cancel
from timbal.types.content import ToolResultContent, ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent, OutputEvent
from timbal.types.message import Message

DEADLINE_S = 30  # a hang guard: these runs take milliseconds

CARD = "4111-1111-SECRET"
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


def _provider(kind, tmp_path):
    if kind == "memory":
        return InMemoryTracingProvider.configured(_trace_redactor=_redactor())
    if kind == "jsonl":
        return JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl", _trace_redactor=_redactor())
    return SqliteTracingProvider.configured(_path=tmp_path / "traces.db", _trace_redactor=_redactor())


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
    """What another process has (another worker, a restart): none of what this one held in memory."""
    from collections import OrderedDict

    from timbal.state.tracing import redacted_calls

    monkeypatch.setattr(redacted_calls, "_HELD", OrderedDict())


async def _run(agent, **kwargs) -> list:
    async def events() -> list:
        return [event async for event in agent(**kwargs)]

    return await asyncio.wait_for(events(), DEADLINE_S)


def _final(events) -> OutputEvent:
    return next(event for event in reversed(events) if isinstance(event, OutputEvent) and event.path == "agent")


def _approvals(events) -> list[ApprovalEvent]:
    return [event for event in events if isinstance(event, ApprovalEvent)]


def _charge_call(card=CARD, call_id="call-charge") -> Message:
    return Message(
        role="assistant",
        content=[ToolUseContent(id=call_id, name="charge", input={"card": card})],
        stop_reason="tool_use",
    )


def _answering_model(first: Message) -> TestModel:
    """Asks for ``first``, then answers with the text of the tool result it got."""

    def handler(messages):
        last = messages[-1]
        if last.role == "tool":
            result = next(c for c in last.content if isinstance(c, ToolResultContent))
            return "result: " + "".join(getattr(c, "text", "") for c in result.content)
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


class TestAnApprovedCall:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_with_the_arguments_it_was_asked_with(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)

        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        assert asked.input == {"card": CARD}, "the person approves the call as the model made it"
        assert (_final(first).status.code, _final(first).status.reason) == ("cancelled", "approval_required")

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [], "the answer given is the answer to this gate: it is not asked again"
        assert charges.made == [CARD], "the tool runs on the arguments it was approved with, not the placeholder"
        assert (_final(resumed).status.code, _final(resumed).output.collect_text()) == (
            "success",
            f"result: charged {CARD}",
        )
        assert CARD not in _stored_bytes(kind, tmp_path), "what is stored stays redacted"

    @pytest.mark.parametrize("kind", CLAIMING)
    async def test_a_second_resume_of_the_same_turn_stops_at_the_claim(self, kind, tmp_path):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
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
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: False})

        assert _approvals(resumed) == [] and charges.made == []
        assert "[Approval denied]" in _final(resumed).output.collect_text()

    @pytest.mark.parametrize("kind", KINDS)
    async def test_only_the_calls_the_redactor_changed_are_marked(self, kind, tmp_path):
        """Two waiting calls, one of them with the card: the stored history says which one is not as made."""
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
        trace = await provider.get(RunContext(parent_id=_final(first).run_id, tracing_provider=provider))
        (span,) = trace.get_path("agent")
        last = span.memory[-1]
        last = last if isinstance(last, dict) else {"metadata": dict(last.metadata)}
        assert last["metadata"]["redacted_inputs"] == [1]

        resumed = await _run(
            agent,
            prompt="pay",
            parent_id=_final(first).run_id,
            resume={asked.approval_id: True for asked in _approvals(first)},
        )
        assert sorted(charges.made) == sorted(["plain", CARD])
        assert _approvals(resumed) == []

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_call_left_waiting_by_a_partial_resume_still_runs_as_made(self, kind, tmp_path):
        """Two cards, one answered: the resume runs it and asks again about the other (as made), which waits in
        the resumed run; the next resume runs that one."""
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

        rest = await _run(agent, prompt="pay", parent_id=_final(partly).run_id, resume={asked[CARD + "-2"]: True})
        assert charges.made == [CARD, CARD + "-2"]
        assert _approvals(rest) == [] and _final(rest).status.code == "success"
        assert CARD not in _stored_bytes(kind, tmp_path)


class TestElsewhere:
    """A resume in a process that does not hold the arguments: the stored ones are placeholders."""

    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_call_is_not_run_on_its_placeholder_and_the_model_is_told_why(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _agent(_provider(kind, tmp_path), charges)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [], "not asked again about the placeholder"
        assert charges.made == []
        final = _final(resumed)
        assert final.status.code == "success"
        assert "redacted" in final.output.collect_text()
        refused = next(
            event for event in resumed if isinstance(event, OutputEvent) and event.status.reason == "arguments_redacted"
        )
        assert refused.status.code == "error"
        (not_resumed,) = [
            span.metadata["calls_not_resumed"]
            for span in (
                await agent.tracing_provider.get(
                    RunContext(parent_id=final.run_id, tracing_provider=agent.tracing_provider)
                )
            ).get_path("agent")
        ]
        assert not_resumed == [
            {"tool_call_id": "call-charge", "tool": "charge", "made_for": "tool", "arguments_redacted": True}
        ]

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_stop_ends_the_run(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        model = _answering_model(_charge_call())
        agent = _agent(_provider(kind, tmp_path), charges, model=model)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        calls = model.call_count
        _elsewhere(monkeypatch)

        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: Cancel(reason="no")}
        )

        assert (_final(resumed).status.code, _final(resumed).status.reason) == ("cancelled", "cancelled")
        assert charges.made == [] and model.call_count == calls


class TestAQuestion:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_answer_reaches_the_question_once(self, kind, tmp_path):
        answers: list[str] = []

        def confirm(card: str) -> str:
            answer = suspend({"question": f"Charge {card}?"})
            answers.append(answer)
            return f"{card}: {answer}"

        model = TestModel(
            handler=lambda messages: (
                "done"
                if messages[-1].role == "tool"
                else Message(
                    role="assistant",
                    content=[ToolUseContent(id="call-confirm", name="confirm", input={"card": CARD})],
                    stop_reason="tool_use",
                )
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
        resumed = await _run(
            agent, prompt="pay", parent_id=_final(first).run_id, resume={question.interaction_id: "yes"}
        )

        assert not [event for event in resumed if isinstance(event, InteractionEvent)], "not asked again"
        assert answers == ["yes"]
        assert _final(resumed).status.code == "success"


class TestASlashCommand:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_with_the_arguments_typed(self, kind, tmp_path):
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
    async def test_elsewhere_it_is_not_run_on_its_placeholder(self, kind, tmp_path, monkeypatch):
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
        assert any(isinstance(event, OutputEvent) and event.status.reason == "arguments_redacted" for event in resumed)


class TestTheCallersHistory:
    @pytest.mark.parametrize("kind", KINDS)
    async def test_the_stored_history_passed_back_resumes_as_made(self, kind, tmp_path):
        """A caller that reads the paused turn's history from the store and passes it as ``messages``."""
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        trace = await provider.get(RunContext(parent_id=_final(first).run_id, tracing_provider=provider))
        (span,) = trace.get_path("agent")
        history = [Message.validate(json.loads(json.dumps(m)) if isinstance(m, dict) else m) for m in span.memory]
        assert history[-1].content[0].input == {"card": "[REDACTED]"}

        resumed = await _run(agent, messages=history, parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == [CARD]

    @pytest.mark.parametrize("kind", KINDS)
    async def test_elsewhere_the_placeholder_is_not_run(self, kind, tmp_path, monkeypatch):
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        agent = _agent(provider, charges)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        trace = await provider.get(RunContext(parent_id=_final(first).run_id, tracing_provider=provider))
        (span,) = trace.get_path("agent")
        history = [Message.validate(json.loads(json.dumps(m)) if isinstance(m, dict) else m) for m in span.memory]
        _elsewhere(monkeypatch)

        resumed = await _run(agent, messages=history, parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []

    @pytest.mark.parametrize("kind", KINDS)
    async def test_a_history_a_pre_hook_loads_is_not_run_on_its_placeholder(self, kind, tmp_path):
        """Memory the agent did not resolve itself (a ``pre_hook`` that loads the stored, redacted history) is not
        given back its arguments: its marked call is refused, never run on the placeholder."""
        charges = _Charges()
        provider = _provider(kind, tmp_path)
        loaded: list[Message] = []

        def from_the_store():
            if loaded:
                get_run_context().current_span().memory = list(loaded)

        agent = _agent(provider, charges, pre_hook=from_the_store)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        trace = await provider.get(RunContext(parent_id=_final(first).run_id, tracing_provider=provider))
        (span,) = trace.get_path("agent")
        loaded.extend(Message.validate(json.loads(json.dumps(m)) if isinstance(m, dict) else m) for m in span.memory)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        assert any(isinstance(event, OutputEvent) and event.status.reason == "arguments_redacted" for event in resumed)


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


class TestABoundCall:
    """A call of a tool set's tool, directly or one ``call_tool`` dispatches, whose arguments the redactor changes: its
    approval id hashes its binding with its path and arguments. Given back its arguments, the resumed call is bound
    as the paused one was (stamped as it runs, from the tool it resolves to), so it reaches the same gate."""

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_runs_once_as_made_under_the_id_it_was_asked_with(self, kind, how, tmp_path):
        charges = _Charges()
        agent = _bound_agent(_provider(kind, tmp_path), charges, how)

        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        assert asked.input == {"card": CARD}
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
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        parent = _final(first).run_id

        once = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})
        twice = await _run(agent, prompt="pay", parent_id=parent, resume={asked.approval_id: True})

        assert _final(once).status.code == "success"
        assert (_final(twice).status.reason, charges.made) == ("approval_already_claimed", [CARD])

    @pytest.mark.parametrize("how", ["tool_set", "dispatch"])
    @pytest.mark.parametrize("kind", KINDS)
    async def test_elsewhere_it_is_not_run_on_its_placeholder(self, kind, how, tmp_path, monkeypatch):
        charges = _Charges()
        agent = _bound_agent(_provider(kind, tmp_path), charges, how)
        first = await _run(agent, prompt="pay")
        (asked,) = _approvals(first)
        _elsewhere(monkeypatch)

        resumed = await _run(agent, prompt="pay", parent_id=_final(first).run_id, resume={asked.approval_id: True})

        assert _approvals(resumed) == [] and charges.made == []
        assert any(isinstance(event, OutputEvent) and event.status.reason == "arguments_redacted" for event in resumed)


class TestOverHttp:
    """``POST /run`` / ``/stream`` with ``resume`` and ``context.parent_id``: the same resume, through the server.

    The server resolves a request's provider itself (the platform's, else the in-memory one), not the agent's, so
    the default one is the redacted provider here and the agent leaves its own unset: both requests store and read
    the same trace."""

    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_the_approved_call_runs_once_as_made(self, route, monkeypatch):
        from pathlib import Path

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

        resumed = client.post(
            route, json={"prompt": "pay", "resume": {approval_id: True}, "context": {"parent_id": run_id}}
        )

        assert resumed.status_code == 200, resumed.text
        assert "approval_required" not in resumed.text, "not asked again"
        assert charges.made == [CARD]
        assert f"charged {CARD}" in resumed.text
