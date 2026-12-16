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
    @pytest.mark.parametrize("index", [None, False, -1, 2, "1"])
    def test_a_missing_or_invalid_position_is_never_used_to_label_an_interruption(self, index):
        calls = assistant(("x", "read_file"), ("x", "builder"))
        metadata = {"tool_call_index": index} if index is not None else None
        history = [calls, Message(role="tool", content=result("x").content, metadata=metadata)]
        _answer_every_call(history)
        assert history[-1].content[0].interrupted
        assert "tool_call_index" not in history[-1].metadata

    def test_interleaved_missing_siblings_use_client_positions_and_move_the_measurement(self):
        calls = assistant(("x", "builder"), ("y", "builder"), ("x", "read_file"), ("x", "builder"), ("y", "read_file"))
        calls.content.insert(1, ToolUseContent(id="server", name="web_search", input={}, is_server_tool_use=True))
        history = [user("go"), calls]
        for key, index in [("y", 4), ("x", 2)]:
            history.append(Message(role="tool", content=result(key).content, metadata={"tool_call_index": index}))
        history.append(user("after"))
        measurement = {"messages": len(history), "model_api": "responses"}
        assert _answer_every_call(history, measurement) == {"answered": ["x", "x", "y"], "moved": [], "dropped": []}
        assert measurement["messages"] == 4
        assert [m.metadata["tool_call_index"] for m in history[2:-1]] == [4, 2, 0, 3, 1]
        assert _answer_every_call(history, measurement) is None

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
        assert at == 2 and answer.interrupted is True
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
        assert sum(bool(c.interrupted) for _, c in results(memory, "same")) == missing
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
        assert memory[0] is first and memory[1].content[0].interrupted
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
        assert memory[0] is call and memory[1].content[0].interrupted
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
    @pytest.mark.parametrize("completed", [0, 1])
    async def test_cut_sibling_with_a_shared_id_keeps_its_position(self, provider, completed):
        request = assistant(("x", "read_file"), ("x", "builder"), text="On it.")
        receipt = Message(role="tool", content=result("x", "finished").content, metadata={"tool_call_index": completed})
        sent, ran, saved = await next_turn_after(provider, [user("go"), request, receipt])
        assert not ran
        for memory in (sent, saved):
            assert chat_completions_refusal(memory) is None and anthropic_refusal(memory) is None
            (first, original), (second, placeholder) = results(memory, "x")
            assert original.content[0].text == "finished" and not original.interrupted
            assert placeholder.interrupted and placeholder.content[0].text == INTERRUPTED_TOOL_RESULT
            assert memory[first].metadata["tool_call_index"] == completed
            assert memory[second].metadata["tool_call_index"] == 1 - completed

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
            assert at == 5 and answer.interrupted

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
        assert sent[at - 1].content[0].id == "read-1" and answer.interrupted is True
