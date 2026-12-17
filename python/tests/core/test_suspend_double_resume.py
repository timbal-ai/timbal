"""A pending interaction can appear in more than one paused run (#406, item 11)."""

import asyncio

import pytest
from timbal import Agent, Tool, suspend
from timbal.core.test_model import TestModel
from timbal.state import set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.approval import Cancel
from timbal.types.events import ApprovalEvent, InteractionEvent
from timbal.types.message import Message


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def provider(request, tmp_path):
    if request.param == "memory":
        return InMemoryTracingProvider.configured(_storage={})
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(path=tmp_path / "trace.jsonl")
    return SqliteTracingProvider.configured(path=tmp_path / "trace.db")


def mixed_turn(provider):
    answers, charges = [], []

    def ask():
        answer = suspend({"question": "Name?"})
        answers.append(answer)
        return answer

    def charge():
        charges.append(5)
        return "paid"

    batch = Message.validate(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "name": "ask", "id": "q", "input": {}},
                {"type": "tool_use", "name": "charge", "id": "a", "input": {}},
            ],
        }
    )
    model = TestModel(responses=[batch, "done"])
    agent = Agent(
        name="bot",
        model=model,
        tools=[Tool(handler=ask), Tool(handler=charge, requires_approval=True)],
        tracing_provider=provider,
    )

    async def turn(**kwargs):
        set_run_context(None)
        return [event async for event in agent(prompt="go", **kwargs)]

    return turn, answers, charges, model


@pytest.mark.parametrize("original_first", [True, False])
async def test_question_reissued_after_partial_approval_has_one_winner(provider, original_first):
    turn, answers, charges, model = mixed_turn(provider)
    events = await turn()
    original = events[-1].run_id
    question = next(e.interaction_id for e in events if isinstance(e, InteractionEvent))
    approval = next(e.approval_id for e in events if isinstance(e, ApprovalEvent))
    events = await turn(parent_id=original, resume={approval: True})
    partial = events[-1].run_id
    assert [e.interaction_id for e in events if isinstance(e, InteractionEvent)] == [question]
    assert charges == [5] and not answers

    first, second = (original, partial) if original_first else (partial, original)
    await turn(parent_id=first, resume={question: "Ada"})
    before_retry = model.call_count
    retry = await turn(parent_id=second, resume={question: "Grace"})

    assert answers == ["Ada"] and charges == [5]
    assert retry[-1].status.reason == "interaction_already_claimed"
    assert model.call_count == before_retry


async def test_racing_answers_only_one_returns_from_suspend(provider):
    effects = []

    async def ask():
        value = suspend({"question": "Name?"})
        effects.append(value)
        await asyncio.sleep(0)
        return value

    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]

    async def answer(value):
        return await tool(parent_id=pause.run_id, resume={key: value}).collect()

    outcomes = await asyncio.gather(answer("Ada"), answer("Grace"))
    assert len(effects) == 1
    assert [o.output for o in outcomes if o.status.code == "success"] == effects
    assert [o.status.reason for o in outcomes if o.status.code == "cancelled"] == ["interaction_already_claimed"]


async def test_cancel_consumes_answer_but_unused_values_do_not(provider):
    effects = []

    def ask(skip: bool = False):
        if not skip:
            effects.append(suspend({"question": "Name?"}))
        return "ok"

    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]
    skipped = await tool(parent_id=pause.run_id, resume={key: "unused"}, skip=True).collect()
    assert skipped.status.code == "success"
    stopped = await tool(parent_id=pause.run_id, resume={key: Cancel(reason="stop")}).collect()
    assert stopped.status.reason == "cancelled"
    retry = await tool(parent_id=pause.run_id, resume={key: "Grace"}).collect()
    assert not effects and retry.status.reason == "interaction_already_claimed"


@pytest.mark.parametrize("in_agent", [False, True])
async def test_fresh_question_with_a_missing_parent_can_be_answered_once(provider, in_agent):
    effects = []

    def ask():
        value = suspend({"question": "Name?"})
        effects.append(value)
        return value

    if in_agent:
        batch = Message.validate(
            {"role": "assistant", "content": [{"type": "tool_use", "name": "ask", "id": "q", "input": {}}]}
        )
        runnable = Agent(name="bot", model=TestModel(responses=[batch, "done"]), tools=[ask], tracing_provider=provider)
    else:
        runnable = Tool(handler=ask, tracing_provider=provider)

    async def turn(**kwargs):
        set_run_context(None)
        if in_agent:
            kwargs["prompt"] = "go"
        return [event async for event in runnable(**kwargs)]

    fresh = await turn(parent_id="no-longer-stored")
    assert fresh[-1].status.reason == "input_required" and not effects
    question = next(e.interaction_id for e in fresh if isinstance(e, InteractionEvent))
    first = await turn(parent_id=fresh[-1].run_id, resume={question: "Ada"})
    assert first[-1].status.code == "success"
    retry = await turn(parent_id=fresh[-1].run_id, resume={question: "Grace"})
    assert retry[-1].status.reason == "interaction_already_claimed"
    assert effects == ["Ada"]


async def test_missing_parent_cannot_release_an_answer():
    effects = []

    def ask():
        effects.append(suspend({"question": "Name?"}))

    provider = InMemoryTracingProvider.configured(_storage={})
    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]
    trace = provider._storage.pop(pause.run_id)
    failed = await tool(parent_id=pause.run_id, resume={key: "lost"}).collect()
    assert failed.status.code == "error" and not effects
    provider._storage[pause.run_id] = trace
    resumed = await tool(parent_id=pause.run_id, resume={key: None}).collect()
    assert resumed.status.code == "success" and effects == [None]


@pytest.mark.parametrize("recovers", [False, True])
async def test_failed_parent_read_does_not_create_a_second_claim(tmp_path, monkeypatch, recovers):
    import sqlite3

    effects = []

    def ask():
        effects.append(suspend({"question": "Name?"}))

    provider = SqliteTracingProvider.configured(path=tmp_path / "trace.db")
    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]

    read = provider.get_strict
    first = True

    async def locked(_cls, context):
        nonlocal first
        if first or not recovers:
            first = False
            raise sqlite3.OperationalError("database is locked")
        return await read(context)

    with monkeypatch.context() as patch:
        patch.setattr(provider, "get_strict", classmethod(locked))
        again = await tool(parent_id=pause.run_id).collect()
    if recovers:
        assert again.status.reason == "input_required"
    else:
        assert again.status.code == "error"
    resumed = await tool(parent_id=pause.run_id, resume={key: "Ada"}).collect()
    assert resumed.status.code == "success" and effects == ["Ada"]
    if recovers:
        retry = await tool(parent_id=again.run_id, resume={key: "Grace"}).collect()
        assert retry.status.reason == "interaction_already_claimed" and effects == ["Ada"]


async def test_corrupt_jsonl_claims_cannot_release_an_answer(tmp_path):
    effects = []

    def ask():
        effects.append(suspend({"question": "Name?"}))

    provider = JsonlTracingProvider.configured(path=tmp_path / "trace.jsonl")
    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]
    await tool(parent_id=pause.run_id, resume={key: "Ada"}).collect()
    claims = provider._approval_claims_path()
    claims.write_text("{", encoding="utf-8")
    failed = await tool(parent_id=pause.run_id, resume={key: "Grace"}).collect()
    assert failed.status.code == "error" and effects == ["Ada"]
    assert claims.read_text(encoding="utf-8") == "{"


async def test_replay_prior_answer_to_reach_next_question(provider):
    effects = []

    def ask():
        first = suspend({"question": "First?"})
        last = suspend({"question": "Last?"})
        effects.append((first, last))

    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    first = pause.output["suspension_id"]
    second = await tool(parent_id=pause.run_id, resume={first: "Ada"}).collect()
    assert second.status.reason == "input_required"
    answers = {first: "Ada", second.output["suspension_id"]: "Lovelace"}
    winner = await tool(parent_id=second.run_id, resume=answers).collect()
    assert winner.status.code == "success"
    retry = await tool(parent_id=second.run_id, resume=answers).collect()
    assert retry.status.reason == "interaction_already_claimed"
    assert effects == [("Ada", "Lovelace")]
