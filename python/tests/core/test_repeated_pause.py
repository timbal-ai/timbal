"""One provider ID can refer to several independent calls in the same model response."""

import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state import get_run_context, set_run_context, suspend
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import ToolResultContent, ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent
from timbal.types.message import Message


def agent_for(tools, calls, provider=InMemoryTracingProvider, **kwargs):
    def respond(messages):
        if messages[-1].role == "tool":
            return "done"
        return Message(
            role="assistant",
            content=[ToolUseContent(id="shared", name=name, input=inputs) for name, inputs in calls],
            stop_reason="tool_use",
        )

    return Agent(name="bot", model=TestModel(handler=respond), tools=tools, tracing_provider=provider, **kwargs)


async def run(bot, **kwargs):
    set_run_context(None)
    if "messages" not in kwargs:
        kwargs["prompt"] = "go"
    events = [event async for event in bot(**kwargs)]
    cards = [event for event in events if isinstance(event, ApprovalEvent | InteractionEvent)]
    return events[-1], cards


@pytest.mark.parametrize("provider", [InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider])
@pytest.mark.parametrize("question", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_completed_sibling_cannot_hide_a_waiting_call(tmp_path, provider, question, reverse):
    if provider is not InMemoryTracingProvider:
        provider = provider.configured(_path=tmp_path / "trace")
    effects = []

    async def work(value: str) -> str:
        if question and value == "waiting":
            answer = suspend("Proceed?")
            assert answer == "yes"
        effects.append(value)
        return value

    waiting = "work" if question else "gate"
    tools = [Tool(name="work", handler=work), Tool(name="gate", handler=work, requires_approval=True)]
    calls = [(waiting, {"value": "waiting"}), ("work", {"value": "ready"})]
    bot = agent_for(tools, calls[::-1] if reverse else calls, provider)
    parent, [card] = await run(bot)
    assert effects == ["ready"]
    answers = {card.interaction_id: "yes"} if question else {card.approval_id: True}
    out, cards = await run(bot, parent_id=parent.run_id, resume=answers)
    assert out.status.code == "success" and not cards and effects == ["ready", "waiting"]
    if provider is InMemoryTracingProvider:
        memory = provider._storage[out.run_id][out.call_id].memory
        results = [
            (c.id, m.metadata["tool_call_index"]) for m in memory for c in m.content if isinstance(c, ToolResultContent)
        ]
        assert results == [("shared", int(not reverse)), ("shared", int(reverse))]
        assert all(c.id == "shared" for m in memory for c in m.content if isinstance(c, ToolUseContent))


@pytest.mark.parametrize("question", [False, True])
@pytest.mark.parametrize("dispatch", [False, True])
@pytest.mark.parametrize("first", [0, 1])
async def test_identical_calls_keep_their_own_card_after_a_partial_resume(question, dispatch, first):
    effects = []

    async def task(value: str) -> str:
        result = suspend("Which?") if question else value
        effects.append(result)
        return result

    tool = Tool(name="task", handler=task, requires_approval=not question, defer_loading=dispatch)
    call = ("task", {"value": "x"})
    if dispatch:
        call = ("call_tool", {"name": "task", "arguments": call[1]})
    bot = agent_for([tool], [call, call], tool_search="dispatch" if dispatch else "off")
    parent, cards = await run(bot)
    ids = [card.interaction_id if question else card.approval_id for card in cards]
    assert len(set(ids)) == 2 and not effects
    if not question:
        assert {card.grant_key for card in cards} == {"bot.task"}
    middle, [other] = await run(bot, parent_id=parent.run_id, resume={ids[first]: "one" if question else True})
    assert (other.interaction_id if question else other.approval_id) == ids[1 - first]
    assert effects == (["one"] if question else ["x"])
    out, cards = await run(bot, parent_id=middle.run_id, resume={ids[1 - first]: "two" if question else False})
    assert out.status.code == "success" and not cards
    assert effects == (["one", "two"] if question else ["x"])


async def test_legacy_partial_result_without_a_position_does_not_authorize_either_call():
    effects = []

    async def work(value: str) -> str:
        effects.append(value)
        return value

    bot = agent_for([Tool(name="work", handler=work)], [])
    request = Message(
        role="assistant",
        content=[ToolUseContent(id="shared", name="work", input={"value": value}) for value in ("a", "b")],
    )
    result = Message(role="tool", content=[ToolResultContent(id="shared", content=[])])
    out, cards = await run(bot, messages=[request, result])
    assert out.status.code == "cancelled" and not effects and not cards
    complete, cards = await run(bot, messages=[request, result, result])
    assert complete.status.code == "success" and not effects and not cards


async def test_one_missing_target_does_not_consume_the_surviving_siblings_answer():
    effects = []

    async def work(value: str) -> str:
        effects.append(value)
        return value

    calls = [(name, {"value": name}) for name in ("left", "right")]
    tools = [Tool(name=name, handler=work, requires_approval=True) for name, _ in calls]
    parent, cards = await run(agent_for(tools, calls))
    assert len(cards) == 2 and not effects
    out, remaining = await run(
        agent_for([tools[1]], calls), parent_id=parent.run_id, resume={card.approval_id: True for card in cards}
    )
    assert out.status.code == "success" and not remaining and effects == ["right"]
    root = InMemoryTracingProvider._storage[out.run_id][out.call_id]
    assert [r["tool"] for r in root.metadata["calls_not_resumed"]] == ["left"]


async def test_reordered_arguments_cannot_move_a_question_to_a_completed_sibling():
    effects = []

    async def work(value: str) -> str:
        if value == "waiting":
            suspend("Ready?")
        effects.append(value)
        return value

    bot = agent_for([Tool(name="work", handler=work)], [("work", {"value": value}) for value in ("waiting", "ready")])
    parent, [card] = await run(bot)
    memory = InMemoryTracingProvider._storage[parent.run_id][parent.call_id].memory
    swapped = [
        Message(role="assistant", content=m.content[::-1], stop_reason=m.stop_reason) if m.role == "assistant" else m
        for m in memory
    ]
    out, _ = await run(bot, parent_id=parent.run_id, messages=swapped, resume={card.interaction_id: "yes"})
    assert out.status.code == "success" and effects == ["ready"]
    root = InMemoryTracingProvider._storage[out.run_id][out.call_id]
    assert root.metadata["calls_not_resumed"][0]["tool"] == "work"


async def test_pause_snapshots_are_independent_and_the_catalog_is_scanned_once(monkeypatch):
    from timbal.core import resume

    tools = [Tool(name=f"lookup_{i}", handler=lambda: "ok", requires_approval=True) for i in range(8)]
    bot = agent_for(tools, [(tool.name, {}) for tool in tools], delivery="tool")
    snapshots = []
    scans = []
    note = resume.note_pause
    capture = resume.PauseBatch

    def counted(tools, send_name):
        scans.append(len(tools))
        return capture(tools, send_name)

    def record(agent, turn, *args, **kwargs):
        note(agent, turn, *args, **kwargs)
        snapshots.append(turn.span.metadata["paused_calls"])

    monkeypatch.setattr(resume, "PauseBatch", counted)
    monkeypatch.setattr(resume, "note_pause", record)
    _, cards = await run(bot)
    assert len(cards) == 8
    assert len(scans) == 1
    assert [len(r["waiting_on"]) for r in snapshots] == [1, 2, 3, 4, 5, 6, 7, 8, 8]
    assert all(len(r["bindings"]) == 8 for r in snapshots)
    snapshots[0]["tool_names"].clear()
    snapshots[0]["bindings"].clear()
    snapshots[0]["waiting_on"].clear()
    assert snapshots[-1]["tool_names"]["send_message"] == "send_message"
    assert len(snapshots[-1]["bindings"]) == len(snapshots[-1]["waiting_on"]) == 8


def payment_model(steps):
    def model(messages):
        step = sum(m.role == "tool" for m in messages)
        if step >= len(steps):
            return "done"
        return Message(
            role="assistant",
            content=[ToolUseContent(id=key, name="pay", input={}) for key in steps[step]],
            stop_reason="tool_use",
        )

    return TestModel(handler=model)


@pytest.mark.parametrize(
    "steps",
    [[["a", "b"]], [["a"], ["b"]], [["a"], ["a"]]],
    ids=["parallel", "later", "reused_id"],
)
@pytest.mark.parametrize("provider", [InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider])
@pytest.mark.parametrize("allow_second", [False, True])
async def test_allow_once_does_not_cover_an_identical_call(tmp_path, steps, provider, allow_second):
    if provider is not InMemoryTracingProvider:
        provider = provider.configured(_path=tmp_path / "trace")
    effects = []

    def pay():
        effects.append("paid")
        return "paid"

    bot = Agent(
        name="bot",
        model=payment_model(steps),
        tools=[Tool(handler=pay, requires_approval=True)],
        tracing_provider=provider,
    )
    parent, cards = await run(bot)
    middle, [other] = await run(bot, parent_id=parent.run_id, resume={cards[0].approval_id: True})
    assert effects == ["paid"] and middle.status.reason == "approval_required"
    end, cards = await run(bot, parent_id=middle.run_id, resume={other.approval_id: allow_second})
    assert end.status.code == "success" and not cards
    assert effects == ["paid"] * (2 if allow_second else 1)


@pytest.mark.parametrize("provider", [InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider])
@pytest.mark.parametrize("review", [False, True])
@pytest.mark.parametrize(
    "decision, grantable, expected",
    [
        pytest.param(True, True, ["a"], id="once"),
        pytest.param(False, True, [], id="deny"),
        pytest.param({"approved": True, "scope": "session"}, True, ["a", "b"], id="session"),
        pytest.param({"approved": True, "scope": "session"}, False, ["a"], id="cannot-grant"),
    ],
)
async def test_shared_approval_survives_reordering_and_retry(tmp_path, provider, review, decision, grantable, expected):
    if provider is not InMemoryTracingProvider:
        provider = provider.configured(_path=tmp_path / "trace")
    effects = []
    resuming = False
    second_ready = asyncio.Event()

    def call_id():
        return get_run_context().current_span().metadata["tool_call_id"]

    async def policy():
        # Force the second call through the gate first for single-use decisions.
        if resuming and expected == ["a"]:
            if call_id() == "a":
                await asyncio.wait_for(second_ready.wait(), timeout=2)
            else:
                second_ready.set()
        return True

    def pay():
        effects.append(call_id())
        return "paid"

    bot = Agent(
        name="bot",
        model=payment_model([["a", "b"]]),
        tools=[Tool(handler=pay, requires_approval=policy, approval_grantable=grantable)],
        tracing_provider=provider,
        approval_reviewer=lambda _req: "approve" if resuming and review else "escalate",
    )
    parent, cards = await run(bot)
    [key] = {card.approval_id for card in cards}
    resuming = True
    result, pending = await run(bot, parent_id=parent.run_id, resume={key: decision})
    assert sorted(effects) == expected
    if expected == ["a"]:
        assert result.status.reason == "approval_required"
        assert [card.tool_call_id for card in pending] == ["b"]
    else:
        assert result.status.code == "success" and not pending

    second_ready.clear()
    replay, _ = await run(bot, parent_id=parent.run_id, resume={key: decision})
    assert replay.status.reason == "approval_already_claimed"
    assert sorted(effects) == expected
