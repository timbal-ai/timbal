"""Offline agent round trips through real streaming decoders, with fragmented SSE."""

import asyncio
import json
import os
import random

import httpx
import pytest
from timbal import Agent, Tool
from timbal.types.events.delta import ToolUse, ToolUseDelta

OPENAI = "openai/gpt-4.1-mini"
ANTHROPIC = "anthropic/claude-haiku-4-5"
CASES = max(3, int(os.getenv("TIMBAL_SHAPE_CASES", "3")))


@pytest.fixture(params=["timbal", "sdk"])
def decoder(request, monkeypatch):
    # Both clients see the same HTTP bytes via the wire fixture. SDKs are dev-only.
    if request.param == "sdk":

        def with_transport(sdk):
            def create(*, verify, **kwargs):
                return sdk(http_client=httpx.AsyncClient(verify=verify), **kwargs)

            return create

        monkeypatch.setattr(
            "timbal.core.llm.openai_http.OpenAIClient", with_transport(pytest.importorskip("openai").AsyncOpenAI)
        )
        monkeypatch.setattr(
            "timbal.core.llm.anthropic_http.AnthropicClient",
            with_transport(pytest.importorskip("anthropic").AsyncAnthropic),
        )


class Fragments(httpx.AsyncByteStream):
    def __init__(self, data, width):
        self.data = data
        self.width = width

    async def __aiter__(self):
        for i in range(0, len(self.data), self.width):
            yield self.data[i : i + self.width]


def stream(*events, width=1):
    lines = [": heartbeat\r\n\r\n"]
    for event in events:
        if isinstance(event, str):
            data = event
        else:
            if "type" in event:
                lines.append(f"event: {event['type']}\r\n")
            data = json.dumps(event, ensure_ascii=False)
        lines.append(f"data: {data}\r\n\r\n")
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Fragments("".join(lines).encode(), width)
    )


def chat(delta, finish=None):
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion.chunk",
        "created": 123,
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def chat_calls(cities, rng):
    calls = []
    delayed = set()
    remaining = {}
    for i, city in enumerate(cities):
        args = json.dumps({"city": city}, ensure_ascii=False)
        cut = rng.randrange(len(args))
        call = {"index": i, "id": f"c{i}", "type": "function", "function": {"name": "lookup", "arguments": args[:cut]}}
        if rng.getrandbits(1):
            call["function"]["name"] = None
            delayed.add(i)
        calls.append(call)
        remaining[i] = args[cut:]
    yield chat({"role": "assistant", "content": "Checking 🗺️", "tool_calls": calls})
    while remaining:
        updates = []
        for i in rng.sample(list(remaining), rng.randint(1, len(remaining))):
            cut = rng.randint(1, len(remaining[i]))
            update = {"index": i, "function": {"arguments": remaining[i][:cut]}}
            if i in delayed:
                update["function"]["name"] = "lookup"
                delayed.remove(i)
            if rng.getrandbits(1):
                update["id"] = f"c{i}"
                if rng.getrandbits(1):
                    del update["index"]  # An existing call can also be identified by its unique id.
            updates.append(update)
            remaining[i] = remaining[i][cut:]
            if not remaining[i]:
                del remaining[i]
        yield chat({"tool_calls": updates})
    yield chat({}, "tool_calls")
    yield {**chat({}), "choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}}
    yield "[DONE]"


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("tail", ["clean", "text", "tool", "error", "stall"])
async def test_chat_ends_at_done(wire, monkeypatch, tail):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    ran = []

    def lookup(city: str) -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            usage = {
                **chat({}),
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
            yield stream(chat({"content": "hello"}), chat({}, "stop"), usage, "[DONE]").stream.data
            if tail == "text":
                yield stream(chat({"content": "unexpected"})).stream.data
            elif tail == "tool":
                call = {"id": "c0", "index": 0, "function": {"name": "lookup", "arguments": '{"city":"Lima"}'}}
                yield stream(chat({"tool_calls": [call]}), chat({}, "tool_calls"), "[DONE]").stream.data
            elif tail == "error":
                raise httpx.ReadError("Body interrupted after [DONE]")
            elif tail == "stall":
                await asyncio.Event().wait()

    replies.append(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body()))
    agent = Agent(name="probe", model=OPENAI, tools=[lookup], tracing_provider=None, stream_idle_timeout=0.5)
    async with asyncio.timeout(5):
        result = await agent(prompt="hello", max_retries=0).collect()
    assert ran == []
    assert len(requests) == 1
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "hello"
    assert result.usage[f"{OPENAI}:output_text_tokens"] == 1


@pytest.mark.usefixtures("decoder")
async def test_parallel_chat_calls_and_replay(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    ran = []

    def lookup(city: str) -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    agent = Agent(name="probe", model=OPENAI, tracing_provider=None, tools=[lookup])
    for seed in range(CASES):
        rng = random.Random(seed)
        width = 1 if seed == 0 else rng.randint(2, 1024)
        cities = ["Zürich", "東京", 'a "quote" and \\ slash', "🗺️ {🌱}"][: 2 + seed % 3]
        requests.clear()
        ran.clear()
        replies.extend(
            [
                stream(*chat_calls(cities, rng), width=width),
                stream(chat({"content": "ok"}), chat({}, "stop"), "[DONE]", width=width),
            ]
        )
        events = [event async for event in agent(prompt="compare", max_retries=0)]
        result = events[-1]
        assert result.status.code == "success", (seed, result.error)
        # Check the client-visible stream independently from the final tool execution.
        fragments = {}
        for event in events:
            if event.type != "DELTA":
                continue
            item = event.item
            if isinstance(item, ToolUse):
                assert item.id not in fragments
                fragments[item.id] = item.input
            elif isinstance(item, ToolUseDelta):
                fragments[item.id] += item.input_delta
        assert {k: json.loads(v)["city"] for k, v in fragments.items()} == {f"c{i}": c for i, c in enumerate(cities)}
        assert sorted(ran) == sorted(cities), seed
        assert result.output.content[0].text == "ok"
        assert result.usage["lookup:requests"] == len(cities)
        assert result.usage[f"{OPENAI}:input_text_tokens"] == 9
        assert len(requests) == 2
        messages = json.loads(requests[1].content)["messages"]
        assistant = next(m for m in messages if m["role"] == "assistant")
        assert "Checking 🗺️" in str(assistant["content"])
        calls = assistant["tool_calls"]
        assert [json.loads(c["function"]["arguments"])["city"] for c in calls] == cities
        results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        assert len(results) == len(cities)
        assert [results[c["id"]][0]["text"] for c in calls] == cities


def response_events(text):
    item = {"id": "msg_a", "type": "message", "role": "assistant", "content": []}
    part = {"type": "output_text", "text": "", "annotations": []}
    response = {"id": "resp_a", "model": "gpt-4.1-mini", "status": "in_progress", "output": []}
    yield {"type": "response.created", "response": response}
    yield {"type": "response.output_item.added", "output_index": 0, "item": item}
    yield {
        "type": "response.content_part.added",
        "item_id": item["id"],
        "output_index": 0,
        "content_index": 0,
        "part": part,
    }
    for piece in text:
        yield {
            "type": "response.output_text.delta",
            "item_id": item["id"],
            "output_index": 0,
            "content_index": 0,
            "delta": piece,
        }
    done = {**item, "content": [{**part, "text": text}], "status": "completed"}
    yield {"type": "response.output_item.done", "item": done, "output_index": 0}
    usage = {"input_tokens": 11, "input_tokens_details": {"cached_tokens": 3}, "output_tokens": 5, "total_tokens": 16}
    yield {
        "type": "response.completed",
        "response": {**response, "status": "completed", "usage": usage, "output": [done]},
    }


def message_events(text):
    usage = {"input_tokens": 8, "cache_read_input_tokens": 3, "output_tokens": 1}
    yield {
        "type": "message_start",
        "message": {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [],
            "usage": usage,
        },
    }
    yield {"type": "ping"}
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    for piece in text:
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}}
    yield {"type": "content_block_stop", "index": 0}
    yield {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    }
    yield {"type": "message_stop"}


@pytest.mark.parametrize("model,api", [(OPENAI, "responses"), (OPENAI, "chat_completions"), (ANTHROPIC, "messages")])
@pytest.mark.parametrize("retries", [None, 0, 1])
async def test_agent_retry_budget_before_first_event(wire, monkeypatch, model, api, retries):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    replies.extend([httpx.Response(429), httpx.Response(503)])
    if api == "chat_completions":
        replies.append(stream(chat({"content": "ok"}), chat({}, "stop"), "[DONE]"))
    else:
        events = response_events if api == "responses" else message_events
        replies.append(stream(*events("ok")))
    agent = Agent(name="probe", model=model, max_tokens=64, tracing_provider=None)
    options = {} if retries is None else {"max_retries": retries}
    result = await agent(prompt="hello", retry_delay=0, **options).collect()
    if retries is None:
        assert result.status.code == "success", result.error
        assert result.output.content[0].text == "ok"
        assert len(calls) == 3
    else:
        assert result.status.code == "error"
        assert len(calls) == retries + 1


async def test_empty_successful_response_is_not_replayed_by_default(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire
    replies.extend([stream(), stream(*response_events("ok"))])
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    result = await agent(prompt="hello", retry_delay=0).collect()
    assert result.status.code == "error"
    assert len(calls) == 1


async def test_custom_stream_preserves_complete_sdk_response():
    completion = pytest.importorskip("openai.types.chat").ChatCompletion(
        id="item",
        object="chat.completion",
        created=1,
        model="example",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "original reply"}}],
    )

    async def example():
        yield completion

    tool = Tool(name="example", handler=example, tracing_provider=None)
    result = await tool().collect()
    assert result.status.code == "success", result.error
    assert result.output == [completion]


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(
    "model,events,stop,input_unit,cache_unit,output_unit",
    [
        (OPENAI, response_events, "completed", "input_text_tokens", "input_cached_tokens", "output_text_tokens"),
        (ANTHROPIC, message_events, "end_turn", "input_tokens", "cache_read_input_tokens", "output_tokens"),
    ],
)
async def test_text_cache_and_stop(wire, monkeypatch, model, events, stop, input_unit, cache_unit, output_unit):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    agent = Agent(name="probe", model=model, max_tokens=128, tracing_provider=None)
    for seed in range(CASES):
        rng = random.Random(seed)
        text = f"👋 東京 {seed} à, \\n {{}}"
        requests.clear()
        replies.append(stream(*events(text), width=1 if seed == 0 else rng.randint(2, 1024)))
        result = await agent(prompt="hello", max_retries=0).collect()
        assert result.status.code == "success", (seed, result.error)
        assert len(requests) == 1
        assert result.output.content[0].text == text
        assert result.output.stop_reason == stop
        assert result.usage[f"{model}:{input_unit}"] == 8
        assert result.usage[f"{model}:{cache_unit}"] == 3
        assert result.usage[f"{model}:{output_unit}"] == 5


@pytest.mark.parametrize(
    "indices,split,fragment",
    [
        ((0, 1), False, {"index": 2, "function": {"name": "lookup", "arguments": "{}"}}),
        ((0, 1), False, None),
        ((None, None), False, None),
        ((0, 0), False, None),
        ((0, None), False, None),
        ((None, 1), False, None),
        ((0, 0), True, None),
        ((None, None), True, None),
    ],
)
async def test_chat_unidentified_arguments_cannot_execute(wire, monkeypatch, indices, split, fragment):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    ran = []

    def lookup(city: str = "default") -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    headers = []
    for i, index in enumerate(indices):
        header = {"id": str(i), "function": {"name": "lookup", "arguments": ""}}
        if index is not None:
            header["index"] = index
        headers.append(header)
    chunks = [chat({"tool_calls": [h]}) for h in headers] if split else [chat({"tool_calls": headers})]
    fragment = fragment or {"function": {"arguments": '{"city":"ambiguous"}'}}
    replies.append(
        stream(
            *chunks,
            chat({"tool_calls": [fragment]}),
            chat({}, "tool_calls"),
            "[DONE]",
        )
    )
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None, tools=[lookup])
    result = await agent(prompt="compare", max_retries=2, retry_delay=0).collect()
    assert result.status.code == "error"
    assert ran == []
    assert len(requests) == 1


async def test_chat_usage_without_repeated_model(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    replies.append(
        stream(
            chat({"content": "ok"}),
            {"choices": [{"index": 0, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}},
            "[DONE]",
        )
    )
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    result = await agent(prompt="hello", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "ok"
    assert result.output.stop_reason == "stop"
    assert result.usage[f"{OPENAI}:input_text_tokens"] == 9
    assert result.usage[f"{OPENAI}:output_text_tokens"] == 3
    assert len(requests) == 1


def limited_chat(args):
    tool = {"id": "c0", "index": 0, "type": "function", "function": {"name": "lookup", "arguments": args}}
    yield chat({"tool_calls": [tool]})
    yield chat({}, "length")
    yield "[DONE]"


def limited_responses(args, *, done_only=False, incomplete=False):
    item = {
        "type": "function_call",
        "id": "f",
        "call_id": "c",
        "name": "lookup",
        "arguments": "",
        "status": "in_progress",
    }
    yield {"type": "response.created", "response": {"model": "gpt-4.1-mini"}}
    yield {"type": "response.output_item.added", "item": item, "output_index": 0}
    if done_only:
        yield {
            "type": "response.function_call_arguments.done",
            "arguments": args,
            "item_id": "f",
            "name": "lookup",
            "output_index": 0,
        }
    else:
        status = "incomplete" if incomplete else "completed"
        yield {
            "type": "response.output_item.done",
            "item": {**item, "arguments": args, "status": status},
            "output_index": 0,
        }
    yield {
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    }


def limited_messages(args):
    yield {"type": "message_start", "message": {"id": "m", "model": "claude-haiku-4-5"}}
    yield {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "c", "name": "lookup", "input": {}},
    }
    if args:
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args}}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 5}}
    yield {"type": "message_stop"}


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(
    "api,state",
    [
        (api, state)
        for api in ("chat_completions", "responses", "messages")
        for state in ("missing", "complete", "malformed")
    ]
    + [("responses", "incomplete_item"), ("responses", "arguments_done")],
)
async def test_tool_at_limit(wire, monkeypatch, api, state):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    requests, replies = wire
    ran = []

    def lookup(city: str = "default") -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    args = {"missing": "", "malformed": '{"city":'}.get(state, '{"city":"Zürich"}')
    if api == "chat_completions":
        first, second = limited_chat(args), (chat({"content": "ok"}), chat({}, "stop"), "[DONE]")
    elif api == "responses":
        first = limited_responses(args, done_only=state == "arguments_done", incomplete=state == "incomplete_item")
        second = response_events("ok")
    else:
        first, second = limited_messages(args), message_events("ok")
    replies.extend([stream(*first), stream(*second)])
    model = ANTHROPIC if api == "messages" else OPENAI
    agent = Agent(name="probe", model=model, max_tokens=128, tracing_provider=None, tools=[lookup])
    result = await agent(prompt="compare", max_retries=2, retry_delay=0).collect()
    if state in ("complete", "arguments_done"):
        assert result.status.code == "success", result.error
        assert ran == ["Zürich"]
        assert len(requests) == 2
    else:
        assert ran == []
        assert len(requests) == 1
        assert result.status.code == "error"
