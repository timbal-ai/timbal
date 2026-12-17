"""A turn stores the memory an override of ``Agent.resolve_memory`` leaves, on every provider (#390).

The handler stores ``span._memory_dump``, which is what a provider that serializes spans (SQLite, JSONL, the platform)
keeps and the next turn resumes. It reused the dump ``Agent.resolve_memory`` made of the earlier turns, taking the
memory to still start with those messages. An override that changes the memory after ``super()`` broke that: a
message edited in place or replaced was stored as it was, and a trimmed history was stored untrimmed, without the
turn's own prompt. The next turn undid the change. In-memory tracing resumes ``span.memory`` itself, so it never
showed this; its rows are here as the reference the other providers must match.
"""

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state import get_run_context, set_call_id, set_parent_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.events import OutputEvent
from timbal.types.message import Message
from timbal.utils.serialization import dump, refresh_message_dumps

STORES = ["memory", "sqlite", "jsonl"]


def tracing(store: str, tmp_path):
    if store == "sqlite":
        return SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
    if store == "jsonl":
        return JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
    return InMemoryTracingProvider


async def turn(agent, provider, parent_id, prompt):
    set_run_context(RunContext(parent_id=parent_id, tracing_provider=provider))
    set_call_id(None)
    set_parent_call_id(None)
    events = [event async for event in agent(prompt=prompt)]
    out = next(e for e in reversed(events) if isinstance(e, OutputEvent) and e.path == agent.name)
    assert out.status.code == "success", out.error
    return out


def render(messages) -> str:
    """What the model was sent: each message's text, a tool call as ``name(arguments)`` and a result as its text."""
    rendered = []
    for message in messages:
        parts = []
        for content in message.content:
            if isinstance(content, TextContent):
                parts.append(content.text)
            elif isinstance(content, ToolUseContent):
                parts.append(f"{content.name}({content.input})")
            elif isinstance(content, ToolResultContent):
                items = content.content if isinstance(content.content, list) else [content.content]
                parts.append("".join(getattr(item, "text", str(item)) for item in items))
        rendered.append("".join(parts))
    return " | ".join(rendered)


def root_span():
    return next(span for span in get_run_context()._trace.values() if span.parent_call_id is None)


def edit_in_place(span):
    for message in span.memory:
        for content in message.content:
            if isinstance(content, TextContent) and content.text == "Paris":
                content.text = "Lyon"


def replace(span):
    span.memory = [
        Message(
            role=m.role,
            content=[TextContent(text=m.collect_text().replace("Paris", "Lyon"))],
            stop_reason=m.stop_reason,
        )
        for m in span.memory
    ]


def trim(span):
    span.memory = span.memory[-1:]


EDITS = {
    "edit_in_place": (edit_in_place, "Where? | Lyon | next", "Where? | Lyon | next | ok | again"),
    "replace": (replace, "Where? | Lyon | next", "Where? | Lyon | next | ok | again"),
    "trim": (trim, "next", "next | ok | again"),
}


def editing_agent(edit, provider, answers, *, tools=()):
    """An agent whose override applies ``edit`` to the memory after ``super()`` while ``editing`` holds, and a list
    of what its model was sent on each call (each message's text, joined)."""
    editing, seen = [], []

    class Edits(Agent):
        async def resolve_memory(self):
            await super().resolve_memory()
            if editing:
                edit(get_run_context().current_span())

    answers = iter(answers)

    def model(messages):
        seen.append(render(messages))
        return next(answers)

    agent = Edits(name="bot", model=TestModel(handler=model), tools=list(tools), tracing_provider=provider)
    return agent, editing, seen


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("case", EDITS, ids=list(EDITS))
async def test_the_next_turn_resumes_the_memory_the_override_left(case, store, tmp_path):
    """The issue's table: turn 2's override changes the memory, turn 3 must see it as changed."""
    edit, turn_2, turn_3 = EDITS[case]
    provider = tracing(store, tmp_path)
    agent, editing, seen = editing_agent(edit, provider, ["Paris", "ok", "end"])
    first = await turn(agent, provider, None, "Where?")
    editing.append(True)
    second = await turn(agent, provider, first.run_id, "next")
    editing.clear()
    await turn(agent, provider, second.run_id, "again")
    assert seen == ["Where?", turn_2, turn_3]


@pytest.mark.parametrize("store", STORES)
async def test_a_trimmed_history_stays_in_step_as_the_turn_goes_on(store, tmp_path):
    """After a trim the turn calls a tool and answers: what it adds to memory is stored after the trimmed history
    (the stored dump was longer than the memory it stood for, and grew from there)."""
    provider = tracing(store, tmp_path)
    lookup = Tool(name="lookup", handler=lambda city: f"{city} is in France")
    use = Message(
        role="assistant",
        content=[ToolUseContent(id="c-1", name="lookup", input={"city": "Paris"})],
        stop_reason="tool_use",
    )
    agent, editing, seen = editing_agent(trim, provider, ["Paris", use, "ok", "end"], tools=[lookup])
    first = await turn(agent, provider, None, "Where?")
    editing.append(True)
    second = await turn(agent, provider, first.run_id, "next")
    editing.clear()
    await turn(agent, provider, second.run_id, "again")
    assert seen[1:] == [
        "next",
        "next | lookup({'city': 'Paris'}) | Paris is in France",
        "next | lookup({'city': 'Paris'}) | Paris is in France | ok | again",
    ]


@pytest.mark.parametrize("store", STORES)
async def test_budget_retry_after_trim_keeps_the_same_history_in_both_stores(store, tmp_path):
    """The discarded assistant reply must leave neither a message nor a serialized placeholder."""
    from timbal.types.content import ThinkingContent

    provider = tracing(store, tmp_path)
    empty = Message(role="assistant", content=[ThinkingContent(thinking="draft")], stop_reason="max_tokens")
    agent, editing, seen = editing_agent(trim, provider, ["Paris", empty, "answer", "done"])
    agent.max_tokens = 1000
    first = await turn(agent, provider, None, "Where?")
    editing.append(True)
    second = await turn(agent, provider, first.run_id, "next")
    assert second.metadata["max_tokens_retry"] == {"from": 1000, "to": 4000}
    assert root_span()._memory_dump == await dump(root_span().memory)
    editing.clear()
    await turn(agent, provider, second.run_id, "again")
    assert seen == ["Where?", "next", "next", "next | answer | again"]


@pytest.mark.parametrize("store", STORES)
async def test_the_turns_own_prompt_edited_in_place(store, tmp_path):
    """The override redacts the prompt the caller passed as a ``Message``: the stored turn holds it redacted (the
    message's dump was cached before the override ran)."""
    provider = tracing(store, tmp_path)
    redacting, seen = [], []

    class Redacts(Agent):
        async def resolve_memory(self):
            await super().resolve_memory()
            if redacting:
                for content in get_run_context().current_span().memory[-1].content:
                    if isinstance(content, TextContent):
                        content.text = content.text.replace("hunter2", "[redacted]")

    answers = iter(["Paris", "ok", "end"])

    def model(messages):
        seen.append(" | ".join(m.collect_text() for m in messages))
        return next(answers)

    agent = Redacts(name="bot", model=TestModel(handler=model), tracing_provider=provider)
    first = await turn(agent, provider, None, "Where?")
    redacting.append(True)
    prompt = Message(role="user", content=[TextContent(text="my password is hunter2")])
    second = await turn(agent, provider, first.run_id, prompt)
    redacting.clear()
    await turn(agent, provider, second.run_id, "again")
    assert seen[1:] == [
        "Where? | Paris | my password is [redacted]",
        "Where? | Paris | my password is [redacted] | ok | again",
    ]


@pytest.mark.parametrize("store", STORES)
async def test_a_patched_agent_resolve_memory_counts_as_an_override(store, tmp_path, monkeypatch):
    """``Agent.resolve_memory`` itself replaced (as a test or an instrumentation patch would): the handler compares
    with the method the module defined, not with whatever the class holds now."""
    provider = tracing(store, tmp_path)
    original = Agent.resolve_memory
    editing, seen = [], []

    async def patched(self):
        await original(self)
        if editing:
            edit_in_place(get_run_context().current_span())

    monkeypatch.setattr(Agent, "resolve_memory", patched)
    answers = iter(["Paris", "ok", "end"])

    def model(messages):
        seen.append(" | ".join(m.collect_text() for m in messages))
        return next(answers)

    agent = Agent(name="bot", model=TestModel(handler=model), tracing_provider=provider)
    first = await turn(agent, provider, None, "Where?")
    editing.append(True)
    second = await turn(agent, provider, first.run_id, "next")
    editing.clear()
    await turn(agent, provider, second.run_id, "again")
    assert seen[-1] == "Where? | Lyon | next | ok | again"


@pytest.mark.parametrize("restore_during_call", [False, True])
async def test_a_wrapped_resolver_stores_its_edit(tmp_path, restore_during_call):
    provider = tracing("sqlite", tmp_path)
    answers = iter(["Paris", "ok", "end"])
    seen = []

    def model(messages):
        seen.append(render(messages))
        return next(answers)

    agent = Agent(name="bot", model=TestModel(handler=model), tracing_provider=provider)
    original = agent.resolve_memory
    first = await turn(agent, provider, None, "Where?")

    class Wrapper:
        # A transparent method proxy (e.g. wrapt) forwards __func__ and __class__.
        __class__ = original.__class__
        __func__ = staticmethod(original.__func__)

        async def __call__(self):
            await original()
            edit_in_place(get_run_context().current_span())
            if restore_during_call:
                agent.resolve_memory = original

    agent.resolve_memory = Wrapper()
    second = await turn(agent, provider, first.run_id, "next")
    agent.resolve_memory = original
    await turn(agent, provider, second.run_id, "again")
    assert seen == ["Where?", "Where? | Lyon | next", "Where? | Lyon | next | ok | again"]


@pytest.mark.parametrize("edit", [edit_in_place, replace])
async def test_override_shares_unchanged_snapshots_across_turns(edit):
    turns = 8
    provider = InMemoryTracingProvider
    agent, editing, _ = editing_agent(edit, provider, ["Paris"] + ["ok"] * (turns - 1))
    parent = None
    histories = []
    for i in range(turns):
        if i == 3:
            editing.append(True)
        out = await turn(agent, provider, parent, f"Question {i}")
        histories.append(root_span()._memory_dump)
        editing.clear()
        parent = out.run_id

    assert histories[0][1]["content"][0]["text"] == "Paris"
    assert histories[-1][1]["content"][0]["text"] == "Lyon"
    # Two new messages per turn, plus one new snapshot for the single edit.
    assert len({id(message) for history in histories for message in history}) == 2 * turns + 1


@pytest.mark.parametrize(
    ("before", "after"),
    [(1, True), (1, 1.0), (-0.0, 0.0), ({"a": 1, "b": 2}, {"b": 2, "a": 1})],
)
async def test_refresh_preserves_changes_to_tool_input_representation(before, after):
    call = ToolUseContent(id="call", name="lookup", input={"value": before})
    message = Message(role="assistant", content=[call])
    previous = await dump([message])
    call.input["value"] = after
    refreshed = await refresh_message_dumps([message], previous)

    assert repr(refreshed[0]["content"][0]["input"]["value"]) == repr(after)
    assert (await dump(message)) is refreshed[0]


@pytest.mark.parametrize("store", STORES)
async def test_an_agent_without_an_override_still_reuses_the_earlier_turns_dump(store, tmp_path):
    """The reuse stays for every agent that does not override: the stored dump of the earlier turns is the one
    resolve_memory made, not a second dump (the perf gate measures it)."""
    provider = tracing(store, tmp_path)
    agent = Agent(name="bot", model=TestModel(responses=["Paris", "ok"]), tracing_provider=provider)
    first = await turn(agent, provider, None, "Where?")
    await turn(agent, provider, first.run_id, "next")
    span = root_span()
    earlier = span._prev_memory_dump
    assert len(earlier) == 2
    assert all(stored is made for stored, made in zip(span._memory_dump, earlier, strict=False))
    assert [m["role"] for m in span._memory_dump] == ["user", "assistant", "user", "assistant"]


@pytest.mark.parametrize("store", STORES)
async def test_an_override_that_changes_nothing_stores_the_history_as_it_is(store, tmp_path):
    """An override that only calls ``super()``: its memory is dumped whole, and is the same history turn after
    turn (nothing lost or doubled where the reuse used to join the earlier turns and the new messages)."""
    provider = tracing(store, tmp_path)
    seen = []

    class Watches(Agent):
        async def resolve_memory(self):
            await super().resolve_memory()

    answers = iter(["Paris", "ok", "end"])

    def model(messages):
        seen.append(" | ".join(m.collect_text() for m in messages))
        return next(answers)

    agent = Watches(name="bot", model=TestModel(handler=model), tracing_provider=provider)
    first = await turn(agent, provider, None, "Where?")
    second = await turn(agent, provider, first.run_id, "next")
    await turn(agent, provider, second.run_id, "again")
    assert seen == ["Where?", "Where? | Paris | next", "Where? | Paris | next | ok | again"]


@pytest.mark.parametrize("store", STORES)
async def test_history_edits_are_local_to_a_branch(store, tmp_path):
    provider = tracing(store, tmp_path)
    agent, editing, seen = editing_agent(edit_in_place, provider, ["Paris", "ok", "end", "end"])
    first = await turn(agent, provider, None, "Where?")
    editing.append(True)
    branch = await turn(agent, provider, first.run_id, "next")
    editing.clear()
    await turn(agent, provider, branch.run_id, "again")
    await turn(agent, provider, first.run_id, "sibling")
    assert seen[-2:] == ["Where? | Lyon | next | ok | again", "Where? | Paris | sibling"]


async def test_local_turn_does_not_store_trace_attachments_but_can_return_them(tmp_path, monkeypatch):
    from timbal.types.content import FileContent
    from timbal.types.file import File

    path = tmp_path / "notes.txt"
    path.write_text("notes")
    notes = Message(role="user", content=[FileContent(file=File(str(path)))])
    persisted = []

    async def unavailable(file):
        persisted.append(file)
        raise OSError("storage unavailable")

    monkeypatch.setattr(File, "persist", unavailable)
    agent, editing, _ = editing_agent(lambda span: span.memory.append(notes), None, ["done"])
    editing.append(True)
    assert (await turn(agent, None, None, "Read notes")).output.collect_text() == "done"
    assert not persisted

    async def restored(file):
        persisted.append(file)
        return "stored.txt"

    monkeypatch.setattr(File, "persist", restored)
    tool = Tool(name="notes", handler=lambda: notes, tracing_provider=None)
    out = await tool().collect()
    assert out.model_dump()["output"]["content"][0]["file"] == "stored.txt"
    assert persisted == [notes.content[0].file]


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("start", [True, False], ids=["turn_start", "between_steps"])
async def test_compactor_receives_its_answer_before_the_model(store, start, tmp_path):
    from timbal.state import suspend
    from timbal.types.events import InteractionEvent

    provider = tracing(store, tmp_path)
    log, asking = [], []

    def compact(memory):
        if asking and (start or any(message.role == "tool" for message in memory)):
            log.append((render(memory), suspend({"question": "Compact?"})))
            asking.clear()
        return memory

    def lookup(key):
        return Message(role="assistant", content=[ToolUseContent(id=key, name="lookup", input={"key": key})])

    answers = iter(["hi", "done"] if start else [lookup("a"), lookup("b"), "done"])

    def model(_messages):
        log.append("model")
        return next(answers)

    agent = Agent(
        name="bot",
        model=TestModel(handler=model),
        tools=[Tool(name="lookup", handler=lambda key: key)],
        memory_compaction=compact,
        memory_compaction_ratio=0,
        tracing_provider=provider,
    )
    parent = (await turn(agent, provider, None, "hello")).run_id if start else None
    asking.append(True)
    set_run_context(RunContext(parent_id=parent, tracing_provider=provider))
    events = [event async for event in agent(prompt="next")]
    question = next(event for event in events if isinstance(event, InteractionEvent))
    assert events[-1].status.reason == "input_required"
    log.clear()
    set_run_context(RunContext(parent_id=events[-1].run_id, tracing_provider=provider))
    resumed = await agent(prompt="next", resume={question.interaction_id: "yes"}).collect()
    assert resumed.status.code == "success"
    expected = "hello | hi | next" if start else "next | lookup({'key': 'a'}) | a"
    assert log == [(expected, "yes"), "model"]
