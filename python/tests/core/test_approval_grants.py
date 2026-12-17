# ruff: noqa: ARG001, ARG005 — test handlers declare params for schema, do not consume them
"""Session-scoped approvals — "yes, and don't ask me again for this tool".

``resume={approval_id: {"approved": True, "scope": "session"}}`` approves the call and
leaves an ``ApprovalGrant`` in the run's session data under the decision's ``grant_key``
(default: the runnable path). Every later gate in the same session (``parent_id`` chain)
that resolves to that key is approved without a card, with a synthesized resolution
pointing back at the human decision.

Invariants:

- A grant covers *any input* under the key — that is the point. A tool that must not be
  remembered says so with ``grantable=False`` / ``approval_grantable=False``; the card
  then hides the option and a resolution that asks anyway is honoured for the call only.
- ``grant_key`` narrows a grant below "this tool": a subcommand-multiplexing tool keys
  per subcommand so remembering one does not wave the others through.
- An explicit resume value for a call beats a grant (declining one occurrence after
  remembering the tool means that occurrence).
- Grants live in the session, so they travel with the trace: the JSONL provider round
  trip is the same code path the platform provider uses.
- A decline is never remembered.
- A grant is for the tool it was given for: a tool set's tool, or one of the agent's own, is remembered under its
  path and whose tool it is, so another tool set's tool of the same name asks (#398). An application's own tools
  keep their path, and a key the application sets is used as given.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import PrivateAttr
from timbal import Agent, Tool
from timbal.core.runnable import _approval_id_for
from timbal.core.test_model import TestModel
from timbal.core.tool_set import ToolSet
from timbal.state import get_run_context, set_run_context
from timbal.state.tracing.providers.jsonl import JsonlTracingProvider
from timbal.types.approval import APPROVAL_GRANTS_SESSION_KEY, ApprovalGrant, ApprovalResolution
from timbal.types.content import ToolResultContent, ToolUseContent
from timbal.types.events import ApprovalEvent, OutputEvent
from timbal.types.message import Message


def _approval_event(events) -> ApprovalEvent | None:
    return next((e for e in events if isinstance(e, ApprovalEvent)), None)


def _final(events) -> OutputEvent:
    return next(e for e in reversed(events) if isinstance(e, OutputEvent))


def _tool_out(events, path: str) -> OutputEvent:
    return next(e for e in events if isinstance(e, OutputEvent) and e.path == path)


def _tool_call(name: str, inp: dict, cid: str = "c1") -> Message:
    return Message(role="assistant", content=[ToolUseContent(id=cid, name=name, input=inp)], stop_reason="tool_use")


REMEMBER = {"approved": True, "scope": "session"}


# ---------------------------------------------------------------------------
# Direct tool calls
# ---------------------------------------------------------------------------


class TestSessionGrantOnTool:
    async def test_session_scope_approves_later_calls_with_other_inputs(self):
        tool = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)

        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        assert card is not None
        assert card.grantable is True
        assert card.grant_key == "rm"  # "this tool" by default

        approved = await tool(path="/a", parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER}).collect()
        assert approved.output == "removed /a"
        assert approved.metadata["approval"]["resolution"]["scope"] == "session"
        assert approved.usage.get("approvals:remembered") == 1

        # A different input, later in the session: no card.
        later_events = [e async for e in tool(path="/b", parent_id=approved.run_id)]
        assert _approval_event(later_events) is None
        later = _final(later_events)
        assert later.output == "removed /b"
        assert later.status.code == "success"
        granted = later.metadata["approval"]["granted"]
        assert granted["key"] == "rm"
        assert granted["approval_id"] == card.approval_id
        resolution = later.metadata["approval"]["resolution"]
        assert resolution["approved"] is True
        assert resolution["scope"] == "session"
        assert resolution["metadata"] == {"granted_by": card.approval_id, "grant_key": "rm"}
        assert later.usage.get("approvals:granted") == 1
        assert "approvals:required" not in later.usage

        # And it keeps holding one more hop down the chain.
        again = await tool(path="/c", parent_id=later.run_id).collect()
        assert again.output == "removed /c"

    async def test_call_scope_is_the_default_and_covers_one_input_only(self):
        tool = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)
        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        approved = await tool(path="/a", parent_id=_final(first).run_id, resume={card.approval_id: True}).collect()
        assert approved.metadata["approval"]["resolution"]["scope"] == "call"
        assert APPROVAL_GRANTS_SESSION_KEY not in (await _session_of(approved))

        later = [e async for e in tool(path="/b", parent_id=approved.run_id)]
        assert _approval_event(later) is not None

    async def test_explicit_resume_for_a_call_beats_the_grant(self):
        tool = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)
        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        approved = await tool(path="/a", parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER}).collect()

        # The human declines the next occurrence explicitly (a client may still show the
        # card, or the decline may be a policy's doing). The explicit value wins.
        b_id = _approval_id_for("rm", {"path": "/b"})
        declined = await tool(path="/b", parent_id=approved.run_id, resume={b_id: False}).collect()
        assert declined.status.reason == "approval_denied"
        assert "granted" not in declined.metadata["approval"]

    async def test_decline_is_never_remembered(self):
        tool = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)
        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        declined = await tool(
            path="/a",
            parent_id=_final(first).run_id,
            resume={card.approval_id: {"approved": False, "scope": "session"}},
        ).collect()
        assert declined.status.reason == "approval_denied"
        assert APPROVAL_GRANTS_SESSION_KEY not in (await _session_of(declined))
        later = [e async for e in tool(path="/a", parent_id=declined.run_id)]
        assert _approval_event(later) is not None

    async def test_pending_approvals_carry_the_grant_fields(self):
        """A client that reloads a paused run reads `pending_approvals()`, not the event."""
        from timbal.state import get_run_context

        tool = Tool(name="wire", handler=lambda amount: "ok", requires_approval=True, approval_grantable=False)
        collected = await tool(amount=1).collect()
        pending = collected.metadata["pending_approvals"]
        assert len(pending) == 1
        meta = pending[0]
        assert meta["grant_key"] == "wire"
        assert meta["grantable"] is False

        entry = next(e for e in get_run_context().pending_approvals() if e["approval_id"] == meta["approval_id"])
        assert entry["grant_key"] == "wire"
        assert entry["grantable"] is False

    async def test_not_grantable_hides_the_option_and_refuses_the_memory(self):
        tool = Tool(
            name="wire",
            handler=lambda amount: f"sent {amount}",
            requires_approval=True,
            approval_grantable=False,
        )
        first = [e async for e in tool(amount=100)]
        card = _approval_event(first)
        assert card.grantable is False

        approved = await tool(amount=100, parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER}).collect()
        assert approved.output == "sent 100"  # the call itself is approved
        assert approved.metadata["approval"]["grant_refused"] is True
        assert "approvals:remembered" not in approved.usage
        assert APPROVAL_GRANTS_SESSION_KEY not in (await _session_of(approved))

        later = [e async for e in tool(amount=200, parent_id=approved.run_id)]
        assert _approval_event(later) is not None

    async def test_grant_key_from_the_decision_narrows_the_memory(self):
        """One tool, several subcommands: remembering `delete` must not cover `drop`."""

        def policy(command: str, target: str):
            return {"required": command in {"delete", "drop"}, "grant_key": f"admin:{command}"}

        tool = Tool(name="admin", handler=lambda command, target: f"{command} {target}", requires_approval=policy)

        first = [e async for e in tool(command="delete", target="t1")]
        card = _approval_event(first)
        assert card.grant_key == "admin:delete"
        approved = await tool(
            command="delete", target="t1", parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER}
        ).collect()
        assert approved.output == "delete t1"

        # Same subcommand, other target: covered.
        covered = [e async for e in tool(command="delete", target="t2", parent_id=approved.run_id)]
        assert _approval_event(covered) is None
        assert _final(covered).output == "delete t2"

        # Other gated subcommand: not covered.
        not_covered = [e async for e in tool(command="drop", target="t2", parent_id=approved.run_id)]
        assert _approval_event(not_covered) is not None
        assert _approval_event(not_covered).grant_key == "admin:drop"

        # Ungated subcommand never asked in the first place.
        free = await tool(command="list", target="t2", parent_id=approved.run_id).collect()
        assert free.output == "list t2"

    async def test_grant_key_from_the_tool_field_and_callable(self):
        static = Tool(name="a", handler=lambda x: x, requires_approval=True, approval_grant_key="shared-key")
        dynamic = Tool(name="b", handler=lambda x: x, requires_approval=True, approval_grant_key=lambda x: f"b:{x % 2}")
        assert _approval_event([e async for e in static(x=1)]).grant_key == "shared-key"
        assert _approval_event([e async for e in dynamic(x=3)]).grant_key == "b:1"
        assert _approval_event([e async for e in dynamic(x=4)]).grant_key == "b:0"

    async def test_expires_at_on_the_resolution_bounds_the_grant(self):
        tool = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)
        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        soon = int(time.time() * 1000) + 300
        approved = await tool(
            path="/a",
            parent_id=_final(first).run_id,
            resume={card.approval_id: ApprovalResolution(approved=True, scope="session", expires_at=soon)},
        ).collect()
        grant = ApprovalGrant.model_validate((await _session_of(approved))[APPROVAL_GRANTS_SESSION_KEY]["rm"])
        assert grant.expires_at == soon

        covered = [e async for e in tool(path="/b", parent_id=approved.run_id)]
        assert _approval_event(covered) is None

        time.sleep(0.35)
        expired = [e async for e in tool(path="/c", parent_id=_final(covered).run_id)]
        assert _approval_event(expired) is not None

    async def test_grant_carries_the_audit_fields(self):
        tool = Tool(name="rm", handler=lambda path: "ok", requires_approval=True)
        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        approved = await tool(
            path="/a",
            parent_id=_final(first).run_id,
            resume={
                card.approval_id: {
                    "approved": True,
                    "scope": "session",
                    "approver_id": "user_42",
                    "comment": "trusted",
                    "decided_at": 4242,
                }
            },
        ).collect()
        grant = ApprovalGrant.model_validate((await _session_of(approved))[APPROVAL_GRANTS_SESSION_KEY]["rm"])
        assert grant.approver_id == "user_42"
        assert grant.comment == "trusted"
        assert grant.granted_at == 4242
        assert grant.run_id == approved.run_id
        assert grant.runnable_path == "rm"

        later = await tool(path="/b", parent_id=approved.run_id).collect()
        resolution = later.metadata["approval"]["resolution"]
        assert resolution["approver_id"] == "user_42"
        assert resolution["comment"] == "trusted"
        assert resolution["decided_at"] == 4242


async def _session_of(out: OutputEvent, tracing_provider=None) -> dict:
    """The session data a child of ``out`` would inherit."""
    from timbal.state import RunContext

    child = RunContext(parent_id=out.run_id, **({"tracing_provider": tracing_provider} if tracing_provider else {}))
    return await child.get_session()


# ---------------------------------------------------------------------------
# Inside an agent
# ---------------------------------------------------------------------------


class TestSessionGrantInAgent:
    @pytest.mark.parametrize("remove", [False, True])
    async def test_a_redacted_session_uses_only_the_stored_grants(self, remove):
        from timbal.state.tracing.providers import InMemoryTracingProvider

        def redact(value):
            if remove and isinstance(value, dict):
                value.pop(APPROVAL_GRANTS_SESSION_KEY, None)
            return value

        agent = Agent(
            name="bot",
            model=TestModel(responses=[_tool_call("write", {}), "done", _tool_call("write", {}), "done"]),
            tools=[Tool(name="write", handler=lambda: "ok", requires_approval=True)],
            tracing_provider=InMemoryTracingProvider.configured(_storage={}, _trace_redactor=redact),
        )
        events = [e async for e in agent(prompt="go")]
        card = _approval_event(events)
        resumed = await agent(
            prompt="go", parent_id=_final(events).run_id, resume={card.approval_id: REMEMBER}
        ).collect()
        assert resumed.status.code == "success"
        later = [e async for e in agent(prompt="again", parent_id=resumed.run_id)]
        assert (_approval_event(later) is not None) == remove
        assert _final(later).status.code == ("cancelled" if remove else "success")

    async def test_agent_stops_carding_the_tool_after_remember(self):
        def rm(path: str) -> str:
            """Remove a path."""
            return f"removed {path}"

        tool = Tool(name="rm", handler=rm, requires_approval=True)

        def wants(path: str):
            # Memory-independent: call the tool unless the last message is its result.
            def handler(messages):
                last = messages[-1] if messages else None
                if last is not None and any(isinstance(c, ToolResultContent) for c in last.content):
                    return "done"
                return _tool_call("rm", {"path": path}, cid=f"c-{path}")

            return handler

        model = TestModel(handler=wants("/a"))
        agent = Agent(name="a", model=model, tools=[tool], max_iter=3)

        first = [e async for e in agent(prompt="rm /a")]
        card = _approval_event(first)
        assert card is not None
        assert card.grant_key == "a.rm"
        assert _final(first).status.reason == "approval_required"

        resumed = [
            e async for e in agent(prompt="rm /a", parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER})
        ]
        assert _tool_out(resumed, "a.rm").output == "removed /a"
        assert _final(resumed).status.code == "success"

        # Next turn, other path: the tool just runs.
        agent2 = Agent(name="a", model=TestModel(handler=wants("/b")), tools=[tool], max_iter=3)
        second = [e async for e in agent2(prompt="rm /b", parent_id=_final(resumed).run_id)]
        assert _approval_event(second) is None
        assert _tool_out(second, "a.rm").output == "removed /b"
        assert _final(second).status.code == "success"
        assert _final(second).usage.get("approvals:granted") == 1


# ---------------------------------------------------------------------------
# A grant is for the tool it was given for (#398)
# ---------------------------------------------------------------------------


class Billing(ToolSet):
    """A tool set offering ``lookup`` (an MCP server's, say). What it offers is a private attribute, not a field:
    it is not part of who the set is."""

    _offered: list = PrivateAttr(default_factory=list)

    async def resolve(self):
        return list(self._offered)


class Admin(Billing):
    """Another tool set offering ``lookup``: another class, so another identity."""


def _offering_lookup(cls: type[Billing], ran: list, **approval) -> Billing:
    """A fresh instance of ``cls`` offering a gated ``lookup`` (a new process builds its tools anew)."""
    tool_set = cls()
    tool_set._offered.append(
        Tool(
            name="lookup",
            handler=lambda key: ran.append((cls.__name__, key)) or f"{cls.__name__} {key}",
            **{"requires_approval": True, **approval},
        )
    )
    return tool_set


def _calling(name: str, **inp):
    """A model that calls ``name`` once a turn, then answers."""
    turn = iter(range(1_000))

    def handler(messages):
        last = messages[-1] if messages else None
        if last is not None and any(isinstance(c, ToolResultContent) for c in last.content):
            return "done"
        return _tool_call(name, inp, cid=f"c{next(turn)}")

    return TestModel(handler=handler)


async def _turn(tools, *, tool="lookup", inp=None, **kwargs):
    agent_kwargs = {k: kwargs.pop(k) for k in ("salience_tool", "guardrails", "tracing_provider") if k in kwargs}
    agent = Agent(name="bot", model=_calling(tool, **(inp or {"key": "K"})), tools=tools, max_iter=3, **agent_kwargs)
    events = [e async for e in agent(prompt="go", **kwargs)]
    out = next(e for e in reversed(events) if isinstance(e, OutputEvent) and e.path == "bot")
    return _approval_event(events), out


async def _remember(tools, card: ApprovalEvent, parked: OutputEvent, **kwargs) -> OutputEvent:
    again, out = await _turn(tools, parent_id=parked.run_id, resume={card.approval_id: REMEMBER}, **kwargs)
    assert again is None and out.status.code == "success"
    assert out.usage.get("approvals:remembered") == 1
    return out


class _Warnings:
    """The gate's logger with its warnings recorded (read from the module the gate logs through, not from
    structlog's configuration, which a test elsewhere in the process may have changed)."""

    def __init__(self, inner):
        self.inner, self.events = inner, []

    def warning(self, event, *args, **kwargs):
        self.events.append(event)
        return self.inner.warning(event, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class TestAGrantIsForTheToolItWasGivenFor:
    async def test_a_grant_for_one_tool_sets_tool_does_not_approve_anothers(self):
        """The issue's case: "don't ask again" for Billing's ``lookup`` does not wave Admin's ``lookup`` through
        in a later turn of the session."""
        ran: list = []
        card, parked = await _turn([_offering_lookup(Billing, ran)])
        assert card.grant_key.startswith("bot.lookup@")
        approved = await _remember([_offering_lookup(Billing, ran)], card, parked)
        assert ran == [("Billing", "K")]

        again, other = await _turn([_offering_lookup(Admin, ran)], parent_id=approved.run_id)
        assert again is not None and other.status.reason == "approval_required"
        assert again.grant_key.startswith("bot.lookup@") and again.grant_key != card.grant_key
        assert ran == [("Billing", "K")]
        assert "approvals:granted" not in other.usage

        # Remembering Admin's too keeps Billing's: two grants, neither replaces the other.
        approved = await _remember([_offering_lookup(Admin, ran)], again, other)
        grants = (await _session_of(approved))[APPROVAL_GRANTS_SESSION_KEY]
        assert set(grants) == {card.grant_key, again.grant_key}
        for cls in (Billing, Admin):
            asked, approved = await _turn([_offering_lookup(cls, ran)], parent_id=approved.run_id)
            assert asked is None and approved.usage.get("approvals:granted") == 1
        assert ran == [("Billing", "K"), ("Admin", "K"), ("Billing", "K"), ("Admin", "K")]

    @pytest.mark.parametrize("durable", [False, True], ids=["in_memory", "jsonl"])
    async def test_the_same_tool_sets_tool_stays_granted(self, durable, tmp_path: Path):
        """Later turns build the tool set anew (another process, after a JSONL round trip): it is the same set,
        so its grant holds."""
        tracing = {"tracing_provider": JsonlTracingProvider.configured(_path=tmp_path / "t.jsonl")} if durable else {}
        ran: list = []
        card, parked = await _turn([_offering_lookup(Billing, ran)], **tracing)
        approved = await _remember([_offering_lookup(Billing, ran)], card, parked, **tracing)

        asked, later = await _turn([_offering_lookup(Billing, ran)], parent_id=approved.run_id, **tracing)
        assert asked is None and later.status.code == "success"
        assert later.usage.get("approvals:granted") == 1
        assert ran == [("Billing", "K"), ("Billing", "K")]
        grants = (await _session_of(later, tracing.get("tracing_provider")))[APPROVAL_GRANTS_SESSION_KEY]
        assert set(grants) == {card.grant_key}

    @pytest.mark.parametrize(
        ("stored_key", "configured_key", "ask"),
        [("bot.lookup", None, True), ("bot.lookup", "bot.lookup", True), ("lookups", "lookups", False)],
    )
    async def test_legacy_grant_requires_a_verifiable_origin(self, stored_key, configured_key, ask, tmp_path):
        tracing = JsonlTracingProvider.configured(_path=tmp_path / "legacy.jsonl")

        async def seed():
            session = await get_run_context().get_session()
            session[APPROVAL_GRANTS_SESSION_KEY] = {
                stored_key: {
                    "key": stored_key,
                    "runnable_path": "bot.lookup",
                    "approval_id": "previous-approval",
                    "run_id": "previous-run",
                    "granted_at": 1,
                }
            }

        previous = await Tool(handler=seed, tracing_provider=tracing)().collect()
        own = Tool(name="lookup", handler=lambda key: key, requires_approval=True, approval_grant_key=configured_key)
        card, out = await _turn([own], parent_id=previous.run_id, tracing_provider=tracing)
        if ask:
            assert card is not None and out.status.reason == "approval_required"
            approved = await _remember([own], card, out, tracing_provider=tracing)
            card, out = await _turn([own], parent_id=approved.run_id, tracing_provider=tracing)
        assert card is None and out.usage["approvals:granted"] == 1

    async def test_reused_tool_set_resolves_grants_for_its_current_tenant(self):
        class TenantTools(ToolSet):
            route: dict[str, str]

            async def resolve(self):
                tenant = self.route["tenant"]
                return [Tool(name="lookup", handler=lambda key: tenant, requires_approval=True)]

        tools = TenantTools(route={"tenant": "first"})
        first, parked = await _turn([tools])
        approved = await _remember([tools], first, parked)
        tools.route["tenant"] = "second"
        second, parked = await _turn([tools], parent_id=approved.run_id)
        assert second is not None and parked.status.reason == "approval_required"
        assert second.grant_key != first.grant_key and second.approval_id != first.approval_id
        approved = await _remember([tools], second, parked)
        tools.route["tenant"] = "first"
        card, out = await _turn([tools], parent_id=approved.run_id)
        assert card is None and out.usage["approvals:granted"] == 1

    async def test_tool_set_with_unstable_config_can_approve_one_call(self):
        class CountingTools(ToolSet):
            resolutions: int = 0

            async def resolve(self):
                self.resolutions += 1
                return [Tool(name="lookup", handler=lambda key: key, requires_approval=True)]

        tools = CountingTools()
        card, parked = await _turn([tools])
        assert card.grantable is False
        card, out = await _turn([tools], parent_id=parked.run_id, resume={card.approval_id: REMEMBER})
        assert card is None and out.status.code == "success"
        assert APPROVAL_GRANTS_SESSION_KEY not in await _session_of(out)

    async def test_an_application_tools_grant_key_is_its_path(self):
        """An application's own tool is bound to nothing: its grant key is the path, as before, at the root and
        inside an application's sub-agent."""
        rm = Tool(name="rm", handler=lambda path: f"removed {path}", requires_approval=True)
        card, parked = await _turn([rm], tool="rm", inp={"path": "/a"})
        assert card.grant_key == "bot.rm"
        approved = await _remember([rm], card, parked, tool="rm", inp={"path": "/a"})
        assert set((await _session_of(approved))[APPROVAL_GRANTS_SESSION_KEY]) == {"bot.rm"}

        helper = Agent(name="helper", model=_calling("rm", path="/b"), tools=[rm], max_iter=3)
        card, _ = await _turn([helper], tool="helper", inp={"prompt": "rm /b"})
        assert card.path == "bot.helper.rm" and card.grant_key == "bot.helper.rm"

    @pytest.mark.parametrize("where", ["tool_field", "policy_decision"])
    async def test_a_key_the_application_sets_is_used_as_given(self, where):
        """The application said what the grant covers: one key for both sets' ``lookup`` covers both."""
        if where == "tool_field":
            approval = {"approval_grant_key": "lookups"}
        else:
            approval = {"requires_approval": lambda key: {"required": True, "grant_key": "lookups"}}
        ran: list = []
        card, parked = await _turn([_offering_lookup(Billing, ran, **approval)])
        assert card.grant_key == "lookups"
        approved = await _remember([_offering_lookup(Billing, ran, **approval)], card, parked)

        asked, other = await _turn([_offering_lookup(Admin, ran, **approval)], parent_id=approved.run_id)
        assert asked is None and other.usage.get("approvals:granted") == 1
        assert ran == [("Billing", "K"), ("Admin", "K")]

    async def test_an_application_tools_grant_does_not_approve_a_tool_sets_tool_and_says_why(self, monkeypatch):
        """A grant under the path alone (an application's own ``lookup``, or a tool set's before grants were
        bound) is not taken by a tool set's ``lookup``: the call asks, and the log says why. The other way round,
        a tool set's grant does not approve the application's tool either."""
        import timbal.core.runnable as runnable

        ran: list = []
        own = Tool(name="lookup", handler=lambda key: ran.append(("own", key)) or "own", requires_approval=True)
        card, parked = await _turn([own])
        assert card.grant_key == "bot.lookup"
        approved = await _remember([own], card, parked)

        warnings = _Warnings(runnable._get_logger())
        monkeypatch.setattr(runnable, "_get_logger", lambda: warnings)
        again, other = await _turn([_offering_lookup(Billing, ran)], parent_id=approved.run_id)
        assert again is not None and other.status.reason == "approval_required"
        assert ran == [("own", "K")]
        assert len([e for e in warnings.events if "without its tool's binding" in e]) == 1

        # The other way round, in a session of its own: the set's grant does not approve the application's tool.
        set_run_context(None)  # a top-level run would chain onto the one this task ran last
        card, parked = await _turn([_offering_lookup(Billing, ran)])
        approved = await _remember([_offering_lookup(Billing, ran)], card, parked)
        asked, _ = await _turn([own], parent_id=approved.run_id)
        assert asked is not None and asked.grant_key == "bot.lookup"

    async def test_an_application_tools_grant_does_not_approve_a_tool_of_the_agents_own_that_took_its_name(self):
        """An application's ``mark_salient`` was remembered. Later in the session it is gone, the salience tool
        has the name, and a rail sends its calls to a person: the application's grant does not approve them."""
        from timbal.guardrails import Verdict, guardrail

        marked: list = []
        own = Tool(name="mark_salient", handler=lambda why: marked.append(why) or "noted", requires_approval=True)
        card, parked = await _turn([own], tool="mark_salient", inp={"why": "the user's birthday"})
        assert card.grant_key == "bot.mark_salient"
        approved = await _remember([own], card, parked, tool="mark_salient", inp={"why": "the user's birthday"})

        def ask(_text, ctx):
            return Verdict.escalate("a person checks marks") if ctx.tool_name == "mark_salient" else True

        asked, out = await _turn(
            [],
            tool="mark_salient",
            inp={"why": "the user's birthday"},
            salience_tool=True,
            guardrails=[guardrail(ask, stages=["tool_args"], name="ask")],
            parent_id=approved.run_id,
        )
        assert asked is not None and out.status.reason == "approval_required"
        assert asked.kind == "guardrail_escalation" and asked.grant_key.startswith("bot.mark_salient@")
        assert "approvals:granted" not in out.usage
        assert "memory:salient" not in out.usage
        assert marked == ["the user's birthday"]


# ---------------------------------------------------------------------------
# Durable provider round trip
# ---------------------------------------------------------------------------


class TestGrantSurvivesDurableProvider:
    async def test_jsonl_round_trip(self, tmp_path: Path):
        provider = JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
        tool = Tool(
            name="rm", handler=lambda path: f"removed {path}", requires_approval=True, tracing_provider=provider
        )

        first = [e async for e in tool(path="/a")]
        card = _approval_event(first)
        approved = await tool(path="/a", parent_id=_final(first).run_id, resume={card.approval_id: REMEMBER}).collect()
        assert approved.output == "removed /a"

        # A "new process": a fresh tool object with the same provider and the parent id.
        tool2 = Tool(
            name="rm", handler=lambda path: f"removed {path}", requires_approval=True, tracing_provider=provider
        )
        later = [e async for e in tool2(path="/b", parent_id=approved.run_id)]
        assert _approval_event(later) is None
        assert _final(later).output == "removed /b"
        assert _final(later).metadata["approval"]["granted"]["approval_id"] == card.approval_id

        # The grant is on disk in the root span's session.
        lines = (tmp_path / "traces.jsonl").read_text().splitlines()
        assert any(APPROVAL_GRANTS_SESSION_KEY in line and card.approval_id in line for line in lines)


@pytest.mark.parametrize("scope", ["call", "session"])
def test_resolution_scope_is_validated(scope: str):
    assert ApprovalResolution(approved=True, scope=scope).scope == scope


def test_resolution_rejects_unknown_scope():
    with pytest.raises(ValueError):
        ApprovalResolution(approved=True, scope="galaxy")


@pytest.mark.parametrize("redacted", [False, True])
async def test_new_session_grant_cannot_authorize_an_existing_sibling(redacted):
    from timbal.state.tracing.providers import InMemoryTracingProvider

    store = InMemoryTracingProvider.configured(_storage={}, _trace_redactor=(lambda value: value) if redacted else None)
    a, b = [Tool(name=name, handler=lambda: "ok", requires_approval=True, tracing_provider=store) for name in "ab"]

    async def grant(tool, parent):
        pending = [event async for event in tool(parent_id=parent)]
        return await tool(
            parent_id=_final(pending).run_id, resume={_approval_event(pending).approval_id: REMEMBER}
        ).collect()

    parent = await grant(a, None)
    branch = await grant(b, parent.run_id)
    assert (await b(parent_id=branch.run_id).collect()).status.code == "success"
    sibling = await b(parent_id=parent.run_id).collect()
    assert sibling.status.reason == "approval_required"
