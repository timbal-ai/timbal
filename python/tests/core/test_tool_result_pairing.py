"""Every tool call answered right after it, in the history a turn loads.

A turn cut while a batch of calls ran stores some of them without a result. Versions that answered only the
last message's calls ran the others again after the next prompt, so their results landed behind the user's
text, and every later request was refused: ``messages.N: tool_use ids were found without tool_result blocks
immediately after: toolu_…`` (seen on conversations stored by 2.8.5). The turn that loads such a
history answers each call where providers look for its answer, and leaves a valid history as it is.
"""

import collections

import pytest
from timbal import Agent
from timbal.core.agent import INTERRUPTED_TOOL_RESULT, _answer_every_call
from timbal.core.test_model import TestModel
from timbal.core.tool import Tool
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import CustomContent, TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message
from timbal.utils import dump

CUT = "toolu_01CutBuild0000000000000000"


def user(text: str) -> Message:
    return Message(role="user", content=[TextContent(text=text)])


def assistant(*calls: tuple[str, str], text: str | None = None) -> Message:
    content = [TextContent(text=text)] if text else []
    content += [ToolUseContent(id=call_id, name=name, input={}) for call_id, name in calls]
    return Message(role="assistant", content=content, stop_reason="tool_use" if calls else "end_turn")


def result(call_id: str, text: str = "ok") -> Message:
    return Message(role="tool", content=[ToolResultContent(id=call_id, content=[TextContent(text=text)])])


def anthropic_refusal(messages: list[Message]) -> str | None:
    """What the Messages API answers a request with this history: its 400 message, or None when it takes it.

    Its documented rule, on the wire format: consecutive messages of one role are one turn, and the user turn
    after an assistant ``tool_use`` opens with a ``tool_result`` for each of its ids.
    """
    turns: list[tuple[str, int, list[dict]]] = []
    for index, message in enumerate(m.to_anthropic_input() for m in messages):
        if turns and turns[-1][0] == message["role"]:
            turns[-1][2].extend(message["content"])
        else:
            turns.append((message["role"], index, list(message["content"])))
    asked: list[str] = []
    asked_at = 0
    for role, index, blocks in turns:
        if role == "assistant":
            asked, asked_at = [b["id"] for b in blocks if b["type"] == "tool_use"], index
            continue
        lead = []
        for block in blocks:
            if block["type"] != "tool_result":
                break
            lead.append(block["tool_use_id"])
        if missing := [c for c in asked if c not in lead]:
            return f"messages.{asked_at}: tool_use ids were found without tool_result blocks immediately after: " + (
                ", ".join(missing)
            )
        if stray := [b["tool_use_id"] for b in blocks if b["type"] == "tool_result" and b["tool_use_id"] not in asked]:
            return f"messages.{index}: unexpected tool_use_id found in tool_result blocks: {stray[0]}"
        asked = []
    if asked:
        return f"messages.{asked_at}: tool_use ids were found without tool_result blocks immediately after: " + (
            ", ".join(asked)
        )
    return None


def chat_completions_refusal(messages: list[Message]) -> str | None:
    """Chat Completions' rule: an assistant message's tool calls are answered by the tool messages right after it."""
    wire = [m.to_openai_chat_completions_input() for m in messages]
    wire = [m for m in wire if m is not None]
    pending = collections.Counter()
    for message in wire:
        if message["role"] == "tool":
            call_id = message["tool_call_id"]
            if not pending[call_id]:
                return f"unexpected tool message for {call_id}"
            pending[call_id] -= 1
        else:
            if any(pending.values()):
                return f"missing tool messages for {list(pending.elements())}"
            pending = collections.Counter(call["id"] for call in message.get("tool_calls") or ())
    if any(pending.values()):
        return f"missing tool messages for {list(pending.elements())}"
    return None


def is_interrupted(result: ToolResultContent) -> bool:
    """2.8 results carry no ``interrupted`` flag: an interrupted one says so in its text."""
    return [c.text for c in result.content if isinstance(c, TextContent)] == [INTERRUPTED_TOOL_RESULT]


def texts(messages: list[Message]) -> list[str]:
    return [c.text for m in messages if m.role == "user" for c in m.content if isinstance(c, TextContent)]


def results(messages: list[Message], call_id: str) -> list[tuple[int, ToolResultContent]]:
    return [
        (i, c)
        for i, m in enumerate(messages)
        for c in m.content
        if isinstance(c, ToolResultContent) and c.id == call_id
    ]


# A turn cut while its batch ran: the read recorded its result, the build was cut.
CUT_TURN = [
    user("Add online booking"),
    assistant(("read-1", "read_file"), (CUT, "builder"), text="On it."),
    result("read-1"),
]
# What 2.8.5 then stored: the next turn ran the build again after its prompt and was refused; every turn since
# adds only its prompt.
DEAD = [*CUT_TURN, user("Did the booking page work?"), result(CUT, "built"), user("Hello?")]


class TestAnswerEveryCall:
    def test_the_stored_conversation_is_refused_with_the_providers_error(self):
        padding = [
            user("Add the menu") if i % 2 == 0 else Message(role="assistant", content=[TextContent(text="Done.")])
            for i in range(743)
        ]
        assert anthropic_refusal([*padding, *DEAD]) == (
            f"messages.744: tool_use ids were found without tool_result blocks immediately after: {CUT}"
        )

    def test_a_result_behind_a_prompt_moves_up_to_its_call(self):
        memory = list(DEAD)
        report = _answer_every_call(memory)
        assert report == {"answered": [], "moved": [CUT], "dropped": []}
        assert anthropic_refusal(memory) is None and chat_completions_refusal(memory) is None
        assert [m.role for m in memory] == ["user", "assistant", "tool", "tool", "user", "user"]
        assert results(memory, CUT)[0][1].content[0].text == "built"
        assert texts(memory) == texts(DEAD)

    def test_a_call_with_no_result_is_answered_as_interrupted_wherever_it_is(self):
        memory = [user("a"), assistant(("x", "builder")), user("b"), assistant(text="Sure."), user("c")]
        report = _answer_every_call(memory)
        assert report == {"answered": ["x"], "moved": [], "dropped": []}
        assert anthropic_refusal(memory) is None and chat_completions_refusal(memory) is None
        ((at, answer),) = results(memory, "x")
        assert at == 2 and is_interrupted(answer)
        assert answer.content[0].text == INTERRUPTED_TOOL_RESULT
        assert texts(memory) == ["a", "b", "c"]

    def test_recorded_results_come_first_then_the_interrupted_ones(self):
        memory = [user("go"), assistant(("a", "t"), ("b", "t"), ("c", "t")), result("b")]
        _answer_every_call(memory)
        assert [m.content[0].id for m in memory[2:]] == ["b", "a", "c"]
        assert all(len(m.content) == 1 for m in memory if m.role == "tool")

    @pytest.mark.parametrize("num_results", [0, 1, 2, 3])
    def test_one_result_per_call_occurrence_with_a_reused_id(self, num_results):
        receipts = [result("same", f"receipt {i}") for i in range(num_results)]
        memory = [user("go"), assistant(("same", "ship"), ("same", "invoice")), *receipts]
        report = _answer_every_call(memory)
        assert chat_completions_refusal(memory) is None
        assert memory[2 : 2 + min(num_results, 2)] == receipts[:2]
        missing = max(0, 2 - num_results)
        assert sum(is_interrupted(c) for _, c in results(memory, "same")) == missing
        if num_results == 2:
            assert report is None
        else:
            assert report["answered"] == ["same"] * missing
            assert report["dropped"] == ["same"] * max(0, num_results - 2)
        assert _answer_every_call(memory) is None

    @pytest.mark.parametrize("role", ["user", "tool"])
    def test_bundled_results_and_trailing_text_survive_both_serializers(self, role):
        b, a = result("b", "second receipt").content[0], result("a", "first receipt").content[0]
        b.pinned = True
        note = TextContent(text="Follow up")
        metadata = {"source": "runtime", "kind": "note"}
        memory = [
            assistant(("a", "ship"), ("b", "invoice")),
            Message(role=role, content=[b, a, note], metadata=metadata),
        ]
        _answer_every_call(memory)
        assert chat_completions_refusal(memory) is None and anthropic_refusal(memory) is None
        assert [m.role for m in memory] == ["assistant", "tool", "tool", "user"]
        assert memory[1].content[0] is b and memory[2].content[0] is a
        assert not memory[1].metadata and not memory[2].metadata
        assert memory[3].content == [note] and memory[3].metadata == metadata
        assert _answer_every_call(memory) is None

    def test_adjacent_assistants_receive_their_own_results_in_recorded_order(self):
        first = assistant(("a", "ship"), ("b", "invoice"))
        second = assistant(("c", "read"))
        note = assistant(text="Checking.")
        b, a, c = result("b"), result("a"), result("c")
        memory = [first, user(""), note, second, c, b, a]
        _answer_every_call(memory)
        assert memory == [first, b, a, note, second, c]
        assert chat_completions_refusal(memory) is None and anthropic_refusal(memory) is None
        assert _answer_every_call(memory) is None

    def test_a_result_adjacent_to_a_reused_id_stays_with_its_call(self):
        first, second = assistant(("x", "ship")), assistant(("x", "invoice"))
        receipt = result("x", "invoiced")
        memory = [first, second, receipt]
        _answer_every_call(memory)
        assert chat_completions_refusal(memory) is None
        assert memory[0] is first and is_interrupted(memory[1].content[0])
        assert memory[2:] == [second, receipt]

    def test_results_no_call_asked_for_are_dropped(self):
        memory = [
            user("go"),
            assistant(("a", "t")),
            result("a"),
            result("a", "twice"),
            assistant(text="Done."),
            result("ghost"),
            user("next"),
        ]
        report = _answer_every_call(memory)
        assert report == {"answered": [], "moved": [], "dropped": ["a", "ghost"]}
        assert anthropic_refusal(memory) is None
        assert texts(memory) == ["go", "next"]

    def test_a_message_holding_more_than_results_keeps_the_rest(self):
        mixed = Message(
            role="user",
            content=[TextContent(text="And this?"), ToolResultContent(id="a", content=[TextContent(text="late")])],
            metadata={"source": "runtime", "kind": "note"},
        )
        memory = [user("go"), assistant(("a", "t")), mixed]
        _answer_every_call(memory)
        assert anthropic_refusal(memory) is None
        assert [m.role for m in memory] == ["user", "assistant", "tool", "user"]
        assert memory[3].content[0].text == "And this?" and memory[3].is_runtime()

    def test_calls_the_history_ends_on_are_answered(self):
        memory = [user("go"), assistant(("a", "t"), ("b", "t"))]
        assert _answer_every_call(memory) == {"answered": ["a", "b"], "moved": [], "dropped": []}
        assert anthropic_refusal(memory) is None

    def test_a_valid_history_is_left_as_it_is(self):
        server = Message(
            role="assistant",
            content=[
                ToolUseContent(id="srv", name="web_search", input={}, is_server_tool_use=True),
                CustomContent(value={"type": "web_search_tool_result", "tool_use_id": "srv", "content": []}),
                TextContent(text="Found it."),
            ],
        )
        valid = [
            user("a"),
            assistant(("1", "t"), ("2", "t")),
            result("2"),
            result("1"),
            assistant(("3", "t")),
            Message(role="tool", content=[TextContent(text=""), *result("3").content]),
            Message(role="user", content=[TextContent(text="")]),
            server,
            user("b"),
        ]
        memory = list(valid)
        assert anthropic_refusal(memory) is None
        assert _answer_every_call(memory) is None
        assert all(m is v for m, v in zip(memory, valid, strict=True))
        assert _answer_every_call([]) is None

    def test_partial_repair_preserves_the_original_messages_around_it(self):
        prefix = [
            user(""),
            Message(role="user", content=[TextContent(text="old prompt"), TextContent(text="")]),
            assistant(("old", "read")),
            Message(role="tool", content=[TextContent(text=""), *result("old").content]),
            user(""),
        ]
        suffix = [
            assistant(text="done"),
            Message(role="user", content=[TextContent(text=""), TextContent(text="next prompt")]),
            user(""),
        ]
        call, prompt, receipt = assistant(("late", "build")), user("status?"), result("late", "built")
        memory = [*prefix, call, prompt, receipt, *suffix]
        assert _answer_every_call(memory) == {"answered": [], "moved": ["late"], "dropped": []}
        assert memory == [*prefix, call, receipt, prompt, *suffix]  # the original Message instances
        assert _answer_every_call(memory) is None

    def test_inserting_a_missing_result_preserves_the_following_assistant_messages(self):
        call = assistant(("cut", "build"))
        tail = [assistant(text="first"), user(""), assistant(text="second")]
        memory = [call, *tail]
        assert _answer_every_call(memory) == {"answered": ["cut"], "moved": [], "dropped": []}
        assert memory[0] is call and is_interrupted(memory[1].content[0])
        assert memory[2:] == tail


PROVIDERS = ["in_memory", "jsonl", "sqlite"]


@pytest.fixture
def provider(request, tmp_path):
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
    if request.param == "sqlite":
        return SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
    return InMemoryTracingProvider


async def next_turn_after(provider, stored: list[Message], status: dict | None = None):
    """Store ``stored`` as a turn's memory, then run the turn after it. Returns what the model was sent, the
    tools that ran, and the memory that turn stored."""
    inputs: list[list[Message]] = []
    ran: collections.Counter = collections.Counter()

    def tool(name: str) -> Tool:
        def handler() -> str:
            ran[name] += 1
            return f"{name} done"

        return Tool(name=name, handler=handler)

    def respond(messages):
        inputs.append(list(messages))
        return "Checked."

    agent = Agent(name="agent", model=TestModel(handler=respond), tools=[tool("read_file"), tool("builder")])
    first = RunContext(tracing_provider=provider)
    set_run_context(first)
    assert (await agent(prompt="Add online booking").collect()).status.code == "success"
    root = first.root_span()
    root.memory = list(stored)
    root._memory_dump = await dump(stored)
    if status is not None:
        root.status = status
    await first._save_trace()
    inputs.clear()

    after = RunContext(parent_id=first.id, tracing_provider=provider)
    set_run_context(after)
    output = await agent(prompt="Did it work?").collect()
    assert output.status.code == "success", output.error
    return inputs[0], ran, after.root_span().memory


class TestTheTurnThatLoadsIt:
    @pytest.mark.parametrize("provider", PROVIDERS, indirect=True)
    async def test_reloaded_history_preserves_results_and_does_not_rerun_tools(self, provider):
        calls = assistant(("x", "read_file"), ("x", "builder"))
        interrupted = assistant(("y", "builder"))
        note = assistant(text="Checking.")
        receipts = [result("x", "read receipt").content[0], result("x", "build receipt").content[0]]
        history = [user("go"), calls, Message(role="user", content=receipts), interrupted, note]
        sent, ran, saved = await next_turn_after(provider, history)
        assert not ran
        for memory in (sent, saved):
            assert chat_completions_refusal(memory) is None and anthropic_refusal(memory) is None
            assert [r.content[0].text for _, r in results(memory, "x")] == ["read receipt", "build receipt"]
            ((at, answer),) = results(memory, "y")
            assert at == 5 and is_interrupted(answer)

    @pytest.mark.parametrize("provider", PROVIDERS, indirect=True)
    async def test_a_batch_cut_after_one_result_is_answered_not_run_again(self, provider):
        sent, ran, stored = await next_turn_after(provider, CUT_TURN)
        assert anthropic_refusal(sent) is None and chat_completions_refusal(sent) is None
        assert anthropic_refusal(stored) is None
        assert not ran  # the cut build is not run again behind the prompt
        ((at, answer),) = results(sent, CUT)
        assert sent[at - 1].content[0].id == "read-1" and answer.content[0].text == INTERRUPTED_TOOL_RESULT
        assert texts(sent) == ["Add online booking", "Did it work?"]

    @pytest.mark.parametrize("provider", PROVIDERS, indirect=True)
    async def test_a_conversation_stored_with_a_result_behind_its_prompt_is_taken_again(self, provider):
        error = {"code": "error", "reason": None, "message": "tool_use ids were found without tool_result blocks"}
        sent, ran, stored = await next_turn_after(provider, DEAD, error)
        assert anthropic_refusal(sent) is None and chat_completions_refusal(sent) is None
        assert anthropic_refusal(stored) is None
        assert not ran  # nothing runs again
        assert texts(sent) == ["Add online booking", "Did the booking page work?", "Hello?", "Did it work?"]
        assert results(sent, CUT)[0][1].content[0].text == "built"

    @pytest.mark.parametrize("provider", PROVIDERS, indirect=True)
    async def test_a_call_left_without_a_result_further_back_is_answered_not_run(self, provider):
        stored = [*CUT_TURN, user("Hello?"), assistant(text="Hi.")]
        sent, ran, _ = await next_turn_after(provider, stored)
        assert anthropic_refusal(sent) is None and chat_completions_refusal(sent) is None
        assert not ran
        ((at, answer),) = results(sent, CUT)
        assert sent[at - 1].content[0].id == "read-1" and is_interrupted(answer)


async def _run_turn(agent, prompt="go", parent_id=None):
    context = RunContext(parent_id=parent_id, tracing_provider=InMemoryTracingProvider)
    set_run_context(context)
    output = await agent(prompt=prompt).collect()
    set_run_context(None)
    assert output.status.code == "success", output.error
    return context, output


def _root(context):
    return context.root_span()


class TestTheMeasurementAfterARepair:
    """A repair of the loaded history keeps the context measurement's boundary in place.

    On ``main`` these are in ``test_background_compaction.py``, which this line does not have."""

    async def test_repair_after_measured_history_keeps_the_unmeasured_tail(self, monkeypatch):
        agent = Agent(
            name="agent", model=TestModel(), tracing_provider=InMemoryTracingProvider, memory_compaction=lambda m: m
        )
        first, _ = await _run_turn(agent)
        _root(first).memory = [
            Message.validate(""),
            Message.validate("measured"),
            Message.validate("not yet measured"),
            Message(role="tool", content=[ToolResultContent(id="orphan", content=[])]),
        ]
        _root(first).metadata["context_measurement"] = {"usage": {"test/model:input_text_tokens": 10}, "messages": 2}
        tails = []

        async def check_measurement(_self, span, *, measurement, tail=None):
            if measurement is not None:
                messages = [*span.memory, *(tail or [])]
                tails.append([m.collect_text() for m in messages[measurement["messages"] :]])

        monkeypatch.setattr(Agent, "_maybe_compact_memory", check_measurement)
        await _run_turn(agent, prompt="next", parent_id=first.id)
        assert tails[0] == ["not yet measured", "next"]

    @pytest.mark.parametrize(
        ("history", "measured", "tail"),
        [
            # Two results in one message (Anthropic takes it): split inside the measured part.
            (
                ["q1", ("call", "x", "y"), ("results", "rx", "ry"), ("say", "answer"), "q2", ("say", "unmeasured")],
                5,
                ["unmeasured", "next"],
            ),
            # A second result for one call, dropped inside the measured part: q2 was never measured.
            (
                [
                    "q1",
                    ("call", "x"),
                    ("results", "rx"),
                    ("results", "rx"),
                    ("say", "answer"),
                    "q2",
                    ("say", "unmeasured"),
                ],
                5,
                ["q2", "unmeasured", "next"],
            ),
            # A result added inside the measured part is estimated, and what follows it is estimated again.
            (["q1", ("call", "x"), "q2", ("say", "unmeasured")], 3, ["interrupted", "q2", "unmeasured", "next"]),
        ],
        ids=["split", "dropped", "added"],
    )
    async def test_a_repair_inside_the_measured_history_keeps_its_boundary(self, monkeypatch, history, measured, tail):
        """The measurement covers the first ``measured`` messages as stored: a repair that moves, splits, drops or
        adds messages there must neither estimate a covered message again nor skip one it never covered."""
        agent = Agent(
            name="agent", model=TestModel(), tracing_provider=InMemoryTracingProvider, memory_compaction=lambda m: m
        )

        def message(item):
            if isinstance(item, str):
                return Message.validate(item)
            kind, *values = item
            if kind == "call":
                return Message(role="assistant", content=[ToolUseContent(id=v, name="t", input={}) for v in values])
            if kind == "results":
                ids = iter(["x", "y"])
                return Message(
                    role="tool",
                    content=[ToolResultContent(id=next(ids), content=[TextContent(text=v)]) for v in values],
                )
            return Message(role="assistant", content=[TextContent(text=values[0])])

        def label(message):
            for c in message.content:
                if isinstance(c, ToolResultContent):
                    text = c.content[0].text
                    return "interrupted" if text == INTERRUPTED_TOOL_RESULT else text
            return message.collect_text()

        first, _ = await _run_turn(agent)
        _root(first).memory = [message(item) for item in history]
        _root(first).metadata["context_measurement"] = {
            "usage": {"test/model:input_text_tokens": 10},
            "messages": measured,
        }
        tails = []

        async def check_measurement(_self, span, *, measurement, tail=None):
            if measurement is not None:
                messages = [*span.memory, *(tail or [])]
                tails.append([label(m) for m in messages[measurement["messages"] :]])

        monkeypatch.setattr(Agent, "_maybe_compact_memory", check_measurement)
        await _run_turn(agent, prompt="next", parent_id=first.id)
        assert tails[0] == tail

    @pytest.mark.parametrize(
        ("api", "usage_key", "expected_tail"),
        [
            ("chat_completions", "openai/model:input_text_tokens", ["newly visible", "next"]),
            ("responses", "openai/model:input_text_tokens", ["next"]),
            ("messages", "anthropic/model:input_tokens", ["next"]),
            # Old traces can distinguish native Anthropic from a Chat Completions proxy serving Claude.
            (None, "anthropic/model:input_tokens", ["next"]),
            (None, "anthropic/model:input_text_tokens", ["newly visible", "next"]),
            (None, "openai/model:input_text_tokens", ["newly visible", "next"]),
        ],
    )
    async def test_split_result_respects_the_api_that_measured_it(self, monkeypatch, api, usage_key, expected_tail):
        agent = Agent(
            name="agent", model=TestModel(), tracing_provider=InMemoryTracingProvider, memory_compaction=lambda m: m
        )
        first, _ = await _run_turn(agent)
        result = ToolResultContent(id="x", content=[TextContent(text="ok")])
        mixed = Message(role="user", content=[TextContent(text="newly visible"), result])
        assert mixed.to_openai_chat_completions_input() == result.to_openai_chat_completions_input()
        parent = _root(first)
        parent.memory = [Message(role="assistant", content=[ToolUseContent(id="x", name="t", input={})]), mixed]
        measurement = {"usage": {usage_key: 10}, "messages": 2}
        if api is not None:
            measurement["model_api"] = api
        parent.metadata["context_measurement"] = measurement
        assert await self._estimated_tail(agent, first, monkeypatch) == expected_tail
        assert measurement["messages"] == 2

    async def test_repair_keeps_an_unmeasured_occurrence_of_the_same_message(self, monkeypatch):
        agent = Agent(
            name="agent", model=TestModel(), tracing_provider=InMemoryTracingProvider, memory_compaction=lambda m: m
        )
        first, _ = await _run_turn(agent)
        shared = Message.validate("reused prompt")
        parent = _root(first)
        parent.memory = [
            Message(role="assistant", content=[ToolUseContent(id=i, name="t", input={}) for i in ("x", "y")]),
            Message(role="tool", content=[ToolResultContent(id=i, content=[]) for i in ("x", "y")]),
            shared,
            shared,
        ]
        parent.metadata["context_measurement"] = {"usage": {"anthropic/model:input_tokens": 10}, "messages": 3}
        assert await self._estimated_tail(agent, first, monkeypatch) == ["reused prompt", "next"]

    @staticmethod
    async def _estimated_tail(agent, first, monkeypatch):
        tails = []

        async def capture(_self, span, *, measurement, tail=None):
            if measurement is not None:
                messages = [*span.memory, *(tail or [])]
                tails.append([m.collect_text() for m in messages[measurement["messages"] :]])

        monkeypatch.setattr(Agent, "_maybe_compact_memory", capture)
        await _run_turn(agent, prompt="next", parent_id=first.id)
        return tails[0]
