"""A stored trace can lose the inputs that an approval or a question was about (#406)."""

import json

import pytest
from timbal import Agent, Tool, suspend
from timbal.core.test_model import TestModel
from timbal.guardrails import trace_redactor
from timbal.state import RunContext, set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent
from timbal.types.message import Message


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemoryTracingProvider.configured(_storage={})
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(path=tmp_path / "runs.jsonl")
    return SqliteTracingProvider.configured(path=tmp_path / "runs.db")


async def turn(agent, **kwargs):
    set_run_context(None)
    return [event async for event in agent(**kwargs)]


@pytest.mark.parametrize("command", [False, True])
async def test_in_place_redactor_cannot_rewrite_live_call_across_saves(store, command):
    target = "a@example.com"
    effects = []
    reviewed = []

    def redact(value):
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = redact(item)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                value[i] = redact(item)
        elif isinstance(value, str):
            return value.replace(target, "****")
        return value

    def send(to: str):
        effects.append(to)
        return "sent"

    def review(to: str):
        reviewed.append(to)
        return to == target

    provider = store.configured(_trace_redactor=redact)
    call = ToolUseContent(id="c", name="send", input={"to": target})
    model = TestModel(responses=[Message(role="assistant", content=[call], stop_reason="tool_use"), "unexpected"])
    bot = Agent(
        name="bot",
        model=model,
        tools=[Tool(handler=send, command="send", requires_approval=review)],
        tracing_provider=provider,
    )
    prompt = f"/send {target}" if command else "go"
    ctx = RunContext(tracing_provider=provider)
    set_run_context(ctx)
    events = [event async for event in bot(prompt=prompt)]
    card = next(e for e in events if isinstance(e, ApprovalEvent))
    assert reviewed == [target] and not effects

    # A later save must still compare the masked copy with the original call.
    await provider.put(ctx)
    trace = await provider.get(RunContext(parent_id=events[-1].run_id, tracing_provider=provider))
    retry = await turn(bot, prompt=prompt, parent_id=events[-1].run_id, resume={card.approval_id: True})
    assert not effects and reviewed == [target]
    assert retry[-1].status.reason == "resume_input_changed"
    assert ctx.root_span()._memory_dump[-1]["content"][0]["input"]["to"] == target
    assert card.input == {"to": target}
    assert "resume_input_changed" not in ctx.root_span().metadata
    assert trace.get_path("bot")[0].metadata["resume_input_changed"] is True
    assert target not in json.dumps(trace.model_dump(), default=str)
    assert model.call_count == (0 if command else 1)


@pytest.mark.parametrize("mask", ["text", "both", "none"])
async def test_command_only_runs_with_intact_inputs(store, mask):
    account = "a@example.com"
    effects = []
    checked = []

    def redact(value):
        if isinstance(value, dict):
            return {k: redact(v) for k, v in value.items() if mask != "both" or k != "paused_calls"}
        if isinstance(value, list):
            return [redact(v) for v in value]
        if isinstance(value, str) and (mask == "both" or (mask == "text" and value.startswith("/"))):
            return value.replace(account, "****")
        return value

    def charge(account: str):
        effects.append(account)
        return "charged"

    def review(account: str):
        checked.append(account)
        return account != "****"

    provider = store.configured(_trace_redactor=redact)
    model = TestModel(responses=["unexpected"])
    bot = Agent(
        name="bot",
        model=model,
        tools=[Tool(handler=charge, command="charge", requires_approval=review)],
        tracing_provider=provider,
    )
    prompt = f'/"charge" "{account}"'
    events = await turn(bot, prompt=prompt)
    card = next(e for e in events if isinstance(e, ApprovalEvent))
    assert checked == [account] and not effects
    retry = await turn(bot, prompt=prompt, parent_id=events[-1].run_id, resume={card.approval_id: True})
    if mask == "none":
        assert retry[-1].status.code == "success"
        assert effects == [account]
    else:
        assert not effects and checked == [account]
        assert retry[-1].status.reason == "resume_input_changed"
        assert not any(isinstance(e, ApprovalEvent) for e in retry)
    assert model.call_count == 0
    if mask != "none":
        follow = await turn(bot, prompt="A new request", parent_id=retry[-1].run_id)
        assert follow[-1].status.code == "success" and model.call_count == 1
        assert not effects


@pytest.mark.parametrize("pause", ["approval", "question"])
async def test_masked_model_call_does_not_run_or_ask_again(store, pause):
    effects = []
    secret = "a@example.com"

    def send(payload: dict):
        if pause == "question":
            suspend({"question": "Send?"})
        effects.append(payload)
        return "sent"

    call = ToolUseContent(id="c", name="send", input={"payload": {"to": [secret]}})
    model = TestModel(responses=[Message(role="assistant", content=[call], stop_reason="tool_use"), "unexpected"])
    provider = store.configured(_trace_redactor=trace_redactor())
    bot = Agent(
        name="bot",
        model=model,
        tools=[Tool(handler=send, requires_approval=pause == "approval")],
        tracing_provider=provider,
    )
    events = await turn(bot, prompt="go")
    key = next(
        e.approval_id if isinstance(e, ApprovalEvent) else e.interaction_id
        for e in events
        if isinstance(e, (ApprovalEvent, InteractionEvent))
    )
    assert not effects
    trace = await provider.get(RunContext(parent_id=events[-1].run_id, tracing_provider=provider))
    assert secret not in json.dumps(trace.model_dump(), default=str)
    assert trace.get_path("bot")[0].metadata["resume_input_changed"] is True
    for answer in ({key: True}, {}):
        retry = await turn(bot, prompt="go", parent_id=events[-1].run_id, resume=answer)
        assert not effects
        assert retry[-1].status.reason == "resume_input_changed"
        assert not any(isinstance(e, (InteractionEvent, ApprovalEvent)) for e in retry)
        assert secret not in json.dumps(retry[-1].model_dump(), default=str)
    assert model.call_count == 1


async def test_redaction_of_a_completed_sibling_leaves_the_pending_call_intact(store):
    effects = []

    def send(to: str):
        effects.append(to)
        return "sent"

    def review(to: str):
        return to == "team"

    batch = Message(
        role="assistant",
        content=[
            ToolUseContent(id="sent", name="send", input={"to": "a@example.com"}),
            ToolUseContent(id="waiting", name="send", input={"to": "team"}),
        ],
        stop_reason="tool_use",
    )
    bot = Agent(
        name="bot",
        model=TestModel(responses=[batch, "done"]),
        tools=[Tool(handler=send, requires_approval=review)],
        tracing_provider=store.configured(_trace_redactor=trace_redactor()),
    )
    events = await turn(bot, prompt="go")
    card = next(e for e in events if isinstance(e, ApprovalEvent))
    assert effects == ["a@example.com"]
    result = await turn(bot, prompt="go", parent_id=events[-1].run_id, resume={card.approval_id: True})
    assert result[-1].status.code == "success"
    assert effects == ["a@example.com", "team"]


@pytest.mark.parametrize("damage", ["missing_record", "old_truncation"])
async def test_older_paused_commands_that_cannot_be_verified(damage):
    effects = []

    def charge(account: str):
        effects.append(account)
        return "charged"

    store = InMemoryTracingProvider.configured(_storage={})
    bot = Agent(
        name="bot",
        model=TestModel(responses=["unexpected"]),
        tools=[Tool(handler=charge, command="charge", requires_approval=lambda account: account == "original")],
        tracing_provider=store,
    )
    events = await turn(bot, prompt="/charge original")
    card = next(e for e in events if isinstance(e, ApprovalEvent))
    root = store._storage[events[-1].run_id].get_path("bot")[0]
    root.memory[0].content[0].text = "/charge ****"
    if damage == "missing_record":
        del root.metadata["paused_calls"]
    else:
        root.metadata["trace_truncated"] = {"max_chars": 512, "strings_cut": 2}
    retry = await turn(bot, prompt="go", parent_id=events[-1].run_id, resume={card.approval_id: True})
    assert retry[-1].status.reason == "resume_input_changed"
    assert not effects


async def test_second_pause_before_memory_load_cannot_hide_redaction():
    effects = []
    ask = False

    def system_prompt():
        if ask:
            suspend({"question": "Go on?"})
        return "Help the user."

    def send(to: str):
        effects.append(to)
        return "sent"

    call = ToolUseContent(id="c", name="send", input={"to": "a@example.com"})
    model = TestModel(responses=[Message(role="assistant", content=[call], stop_reason="tool_use"), "unexpected"])
    bot = Agent(
        name="bot",
        model=model,
        system_prompt=system_prompt,
        tools=[Tool(handler=send, requires_approval=lambda to: to == "a@example.com")],
        tracing_provider=InMemoryTracingProvider.configured(_storage={}, _trace_redactor=trace_redactor()),
    )
    first = await turn(bot, prompt="go")
    card = next(e.approval_id for e in first if isinstance(e, ApprovalEvent))
    ask = True
    second = await turn(bot, prompt="go", parent_id=first[-1].run_id)
    question = next(e.interaction_id for e in second if isinstance(e, InteractionEvent))
    last = await turn(bot, prompt="go", parent_id=second[-1].run_id, resume={card: True, question: True})
    assert not effects
    assert last[-1].status.reason == "resume_input_changed"


@pytest.mark.parametrize("in_agent", [False, True])
@pytest.mark.parametrize("mask", ["drop", "id", "payload"])
async def test_question_claim_survives_redaction_or_stops(store, in_agent, mask):
    effects = []

    def redact(value):
        if isinstance(value, dict) and "suspension" in value:
            if mask == "drop":
                del value["suspension"]
            else:
                value["suspension"][mask] = "****"
        return value

    def ask():
        effects.append(suspend({"question": "Name?"}))
        return "ok"

    provider = store.configured(_trace_redactor=redact)
    if in_agent:
        call = ToolUseContent(id="q", name="ask", input={})
        model = TestModel(responses=[Message(role="assistant", content=[call], stop_reason="tool_use"), "done", "oops"])
        runnable = Agent(name="bot", model=model, tools=[ask], tracing_provider=provider)
    else:
        runnable = Tool(handler=ask, tracing_provider=provider)

    inputs = {"prompt": "go"} if in_agent else {}
    events = await turn(runnable, **inputs)
    key = next(e.interaction_id for e in events if isinstance(e, InteractionEvent))
    parent = events[-1].run_id
    trace = await provider.get(RunContext(parent_id=parent, tracing_provider=provider))
    saved = trace[trace._root_call_id]
    assert bool(saved.metadata.get("resume_question_changed")) == (mask != "payload")
    if mask == "drop":
        assert all("suspension" not in span.metadata for span in trace.values())

    first = await turn(runnable, **inputs, parent_id=parent, resume={key: "Ada"})
    retry = await turn(runnable, **inputs, parent_id=parent, resume={key: "Grace"})
    if mask == "payload":
        assert effects == ["Ada"]
        assert first[-1].status.code == "success"
        assert retry[-1].status.reason == "interaction_already_claimed"
    else:
        assert effects == []
        assert first[-1].status.reason == retry[-1].status.reason == "resume_input_changed"
        if not in_agent:
            stale = await turn(runnable, parent_id=first[-1].run_id, resume={key: "Grace"})
            assert stale[-1].status.reason == "resume_input_changed" and not effects
        again = await turn(runnable, **inputs, parent_id=parent)
        assert again[-1].status.reason == "resume_input_changed"
        assert not any(isinstance(e, InteractionEvent) for e in again)
        if in_agent:
            assert model.call_count == 1


async def test_redacting_original_run_cannot_rekey_a_reissued_question(store):
    effects = []

    def redact(value):
        if isinstance(value, dict) and "suspension" in value:
            value["suspension"].pop("pending_since", None)
        return value

    def ask():
        effects.append(suspend({"question": "Name?"}))

    tool = Tool(handler=ask, tracing_provider=store.configured(_trace_redactor=redact))
    original = await tool().collect()
    key = original.output["suspension_id"]
    again = await tool(parent_id=original.run_id).collect()
    assert again.status.reason == "input_required"
    refused = await tool(parent_id=again.run_id, resume={key: "Grace"}).collect()
    winner = await tool(parent_id=original.run_id, resume={key: "Ada"}).collect()
    assert effects == ["Ada"]
    assert refused.status.reason == "resume_input_changed"
    assert winner.status.code == "success"


async def test_redacting_a_question_behind_a_reissued_gate_cannot_renew_its_claim(store):
    effects = []

    def redact(value):
        if isinstance(value, dict) and "approval" in value:
            value["approval"].pop("pending_question", None)
        return value

    def ask():
        effects.append(suspend({"question": "Name?"}))

    tool = Tool(handler=ask, requires_approval=True, tracing_provider=store.configured(_trace_redactor=redact))
    first = await tool().collect()
    approve = {first.output["approval_id"]: True}
    original = await tool(parent_id=first.run_id, resume=approve).collect()
    question = original.output["suspension_id"]
    again = await tool(parent_id=original.run_id).collect()
    assert again.status.reason == "approval_required"

    refused = await tool(parent_id=again.run_id, resume={**approve, question: "Grace"}).collect()
    assert refused.status.reason == "resume_input_changed" and not effects
    winner = await tool(parent_id=original.run_id, resume={**approve, question: "Ada"}).collect()
    assert winner.status.code == "success" and effects == ["Ada"]


async def test_old_pause_with_missing_suspension_metadata_cannot_release_an_answer():
    effects = []

    def ask():
        effects.append(suspend({"question": "Name?"}))

    provider = InMemoryTracingProvider.configured(_storage={})
    tool = Tool(handler=ask, tracing_provider=provider)
    pause = await tool().collect()
    key = pause.output["suspension_id"]
    trace = provider._storage[pause.run_id]
    del trace[trace._root_call_id].metadata["suspension"]

    retry = await tool(parent_id=pause.run_id, resume={key: "Grace"}).collect()
    assert retry.status.reason == "resume_input_changed" and not effects
