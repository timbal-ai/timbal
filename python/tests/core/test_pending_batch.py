"""An interruption before dispatch neither transfers nor renews a pending card (#389)."""

import pytest
from timbal import Agent, Tool, suspend
from timbal.core.agent import SEND_MESSAGE_NAME
from timbal.core.test_model import TestModel
from timbal.state import set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent, DeltaEvent, InteractionEvent
from timbal.types.message import Message


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def provider(request, tmp_path):
    if request.param == "memory":
        return InMemoryTracingProvider.configured(_storage={})
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(path=tmp_path / "trace.jsonl")
    return SqliteTracingProvider.configured(path=tmp_path / "trace.db")


@pytest.mark.parametrize("kind", ["approval", "question", "gated_question"])
@pytest.mark.parametrize("original_first", [False, True])
@pytest.mark.parametrize("reissue", [False, True])
async def test_setup_pause_preserves_claim(provider, kind, original_first, reissue):
    effects = []
    questions = []

    def charge():
        if kind != "approval":
            suspend({"question": "Proceed?"})
        effects.append(1)
        return "paid"

    call = Message.validate(
        {"role": "assistant", "content": [{"type": "tool_use", "name": "charge", "id": "c", "input": {}}]}
    )
    agent = Agent(
        name="bot",
        model=TestModel(responses=[call, "done", "unexpected"]),
        tools=[Tool(handler=charge, requires_approval=kind != "question")],
        system_prompt=ask(questions),
        tracing_provider=provider,
    )

    first = await turn(agent)
    if kind == "gated_question":
        gate = card_id(first)
        first = await turn(agent, first[-1].run_id, {gate: True})
    original = first[-1].run_id
    key = card_id(first)
    questions.append("Ready?")
    middle = await turn(agent, original, {key: True})
    setup_id = card_id(middle)
    assert setup_id != key and not effects
    answers = {setup_id: True}
    child = middle[-1].run_id
    if reissue:
        waiting = await turn(agent, child, answers)
        assert card_id(waiting) == (gate if kind == "gated_question" else key) and not effects
        child = waiting[-1].run_id

    if kind == "gated_question":
        answers[gate] = True
    answers[key] = True
    paths = [(child, answers), (original, answers)]
    if original_first:
        paths.reverse()
    winner, loser = [await turn(agent, parent, values) for parent, values in paths]
    assert winner[-1].status.code == "success"
    assert effects == [1]
    expected = "approval_already_claimed" if kind == "approval" else "interaction_already_claimed"
    assert loser[-1].status.reason == expected


async def turn(agent, parent=None, answers=None):
    set_run_context(None)
    return [e async for e in agent(prompt="pay", parent_id=parent, resume=answers or {})]


def card_id(events):
    (card,) = [event for event in events if isinstance(event, ApprovalEvent | InteractionEvent)]
    return card.approval_id if isinstance(card, ApprovalEvent) else card.interaction_id


async def interrupt_twice(agent, questions, events, answer):
    answers = {card_id(events): answer}
    for prompt in ("Ready?", "Sure?"):
        questions.append(prompt)
        events = await turn(agent, events[-1].run_id, answers)
        assert events[-1].status.reason == "input_required"
        answers[card_id(events)] = True
    return await turn(agent, events[-1].run_id, answers)


def ask(questions):
    def prompt():
        for question in questions:
            suspend({"question": question})
        return "You help."

    return prompt


async def test_setup_questions_preserve_end_turn_and_delivery_count(provider):
    """The message was already delivered by the sibling before the gate (#404)."""
    effects, questions = [], []
    send = ToolUseContent(id="s", name=SEND_MESSAGE_NAME, input={"text": "Charging now.", "end_turn": True})
    charge = ToolUseContent(id="c", name="charge", input={})
    call = Message(role="assistant", content=[send, charge], stop_reason="tool_use")
    agent = Agent(
        name="bot",
        model=TestModel(responses=[call, "unexpected"]),
        tools=[Tool(name="charge", handler=lambda: effects.append(1) or "paid", requires_approval=True)],
        delivery="tool",
        tracing_provider=provider,
        system_prompt=ask(questions),
    )
    first = await turn(agent)
    final = await interrupt_twice(agent, questions, first, True)
    assert final[-1].status.code == "success" and effects == [1]
    assert agent.model.call_count == 1
    assert not any(isinstance(event, DeltaEvent) and event.item.type == "custom" for event in final)
    assert final[-1].metadata["delivery"] == {"mode": "tool", "messages": 0, "before_pause": 1, "end_turn": True}


async def test_setup_questions_preserve_denial_limit(provider):
    """An interruption before the second refusal must not reset the streak (#405)."""
    questions = []
    calls = [
        Message(
            role="assistant",
            content=[ToolUseContent(id=key, name="charge", input={"order": key})],
            stop_reason="tool_use",
        )
        for key in ("first", "second")
    ]
    agent = Agent(
        name="bot",
        model=TestModel(responses=[*calls, "stopped"]),
        tools=[Tool(name="charge", handler=lambda order: pytest.fail(f"denied {order}"), requires_approval=True)],
        max_consecutive_denials=2,
        tracing_provider=provider,
        system_prompt=ask(questions),
    )
    first = await turn(agent)
    second = await turn(agent, first[-1].run_id, {card_id(first): False})
    final = await interrupt_twice(agent, questions, second, False)
    assert final[-1].status.code == "success"
    assert final[-1].metadata["denial_limit"] == [{"denials": 2}]
