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
def decoder(request, monkeypatch, wire, mock_provider_http):
    # Both clients see the same HTTP bytes via the wire fixture. SDKs are dev-only.
    if request.param == "sdk":

        def with_transport(provider, sdk):
            def create(**kwargs):
                kwargs.pop("verify", None)  # The mock transport never negotiates TLS.
                return sdk(http_client=mock_provider_http(provider, wire.respond), **kwargs)

            return create

        monkeypatch.setattr(
            "timbal.core.llm.http_transport.OpenAIClient",
            with_transport("openai", pytest.importorskip("openai").AsyncOpenAI),
        )
        monkeypatch.setattr(
            "timbal.core.llm.http_transport.AnthropicClient",
            with_transport("anthropic", pytest.importorskip("anthropic").AsyncAnthropic),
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
@pytest.mark.parametrize("tail", ["clean", "text", "tool", "tool_after_finish", "error", "stall"])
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
            yield stream(chat({"content": "hello"}), chat({}, "stop")).stream.data
            call = {"id": "c0", "index": 0, "function": {"name": "lookup", "arguments": '{"city":"Lima"}'}}
            if tail == "tool_after_finish":
                yield stream(chat({"tool_calls": [call]})).stream.data
            yield stream(usage, "[DONE]").stream.data
            if tail == "text":
                yield stream(chat({"content": "unexpected"})).stream.data
            elif tail == "tool":
                yield stream(chat({"tool_calls": [call]}), chat({}, "tool_calls"), "[DONE]").stream.data
            elif tail == "error":
                raise httpx.ReadError("Body interrupted after [DONE]")
            elif tail == "stall":
                await asyncio.Event().wait()

    replies.append(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body()))
    replies.append(ok_reply("chat_completions"))
    agent = Agent(name="probe", model=OPENAI, tools=[lookup], tracing_provider=None, stream_idle_timeout=0.5)
    async with asyncio.timeout(5):
        result = await agent(prompt="hello", max_retries=0).collect()
    assert ran == []
    assert len(requests) == 1
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "hello"
    assert result.usage[f"{OPENAI}:output_text_tokens"] == 1


def streamed_tool_inputs(events):
    """Reconstruct the arguments the client saw independently of execution and replay."""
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
    return {key: json.loads(value) for key, value in fragments.items()}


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
        assert streamed_tool_inputs(events) == {f"c{i}": {"city": city} for i, city in enumerate(cities)}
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


def ok_reply(api):
    if api == "chat_completions":
        return stream(chat({"content": "ok"}), chat({}, "stop"), "[DONE]")
    events = response_events if api == "responses" else message_events
    return stream(*events("ok"))


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("api", ["messages", "responses", "chat_completions"])
@pytest.mark.parametrize("option", ["model_params", "provider_params"])
async def test_sdk_history_on_the_wire(wire, monkeypatch, api, option):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    replies.append(ok_reply(api))
    if api == "messages":
        text = pytest.importorskip("anthropic.types").TextBlock
        blocks = [text(type="text", text="one"), text(type="text", text="two", citations=None)]
        history = [{"role": "assistant", "content": blocks}]
        expected = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two", "citations": None}],
            }
        ]
    elif api == "responses":
        responses = pytest.importorskip("openai.types.responses")
        block = responses.ResponseInputText(type="input_text", text="one")
        output = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "two", "annotations": []}],
        }
        history = [{"role": "user", "content": [block]}, responses.ResponseOutputMessage(**output)]
        expected = [{"role": "user", "content": [{"type": "input_text", "text": "one"}]}, output]
    else:
        tool = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        assistant = {"role": "assistant", "content": None, "tool_calls": [tool]}
        answer = {"role": "tool", "tool_call_id": "c1", "content": "found"}
        history = [pytest.importorskip("openai.types.chat").ChatCompletionMessage(**assistant), answer]
        expected = [assistant, answer]

    field = "input" if api == "responses" else "messages"
    prompt = {"role": "user", "content": "Hi"}
    params = {field: [*history, prompt]}
    defaults = {"model_params": params} if option == "model_params" else {}
    overrides = {"provider_params": params} if option == "provider_params" else {}
    model = ANTHROPIC if api == "messages" else OPENAI
    agent = Agent(name="probe", model=model, max_tokens=64, tracing_provider=None, **defaults)
    result = await agent(prompt="Hi", max_retries=0, **overrides).collect()
    assert result.status.code == "success", result.error
    assert len(calls) == 1
    assert json.loads(calls[0].content)[field] == [*expected, prompt]
    assert params[field] == [*history, prompt]


@pytest.mark.parametrize("stage", ["max_tokens", "client", "attachments", "effort"])
async def test_setup_failure_leaves_provider_iterators_unread(wire, monkeypatch, stage):
    from unittest.mock import AsyncMock

    from timbal.core.llm import _llm_router

    if stage in ("client", "attachments"):
        target = "_resolve_client" if stage == "client" else "load_attachments"
        monkeypatch.setattr(f"timbal.core.llm.router.{target}", AsyncMock(side_effect=ValueError(stage)))
    message = {"role": "user", "content": "hello"}
    params = {"messages": iter([message])}
    if stage == "effort":
        params.update(reasoning_effort="high", reasoning={"effort": "low"})
    with pytest.raises(ValueError, match=stage):
        async for _ in _llm_router(
            model=OPENAI if stage == "effort" else ANTHROPIC,
            provider_params=params,
            max_tokens=64 if stage != "max_tokens" else None,
        ):
            pytest.fail("unexpected provider event")
    assert list(params["messages"]) == [message]
    assert not wire.calls


@pytest.mark.parametrize("api", ["messages", "responses", "chat_completions"])
async def test_fallback_replays_one_shot_history_and_tools(wire, monkeypatch, api):
    from timbal import FallbackModel, ModelEntry
    from timbal.core.llm import _llm_router

    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    wire.replies.extend([httpx.Response(503), ok_reply(api)])
    model = ANTHROPIC if api == "messages" else OPENAI
    field = "input" if api == "responses" else "messages"
    part = {"type": "input_text" if api == "responses" else "text", "text": "hello"}
    function = {"name": "lookup", "parameters": {"type": "object"}}
    tool = {"type": "function", **function}
    if api == "messages":
        tool = {"name": "lookup", "input_schema": {"type": "object"}}
    elif api == "chat_completions":
        tool = {"type": "function", "function": function}
    params = {field: iter([{"role": "user", "content": iter([part])}]), "tools": iter([tool])}
    chain = FallbackModel(ModelEntry(model, max_retries=0), model + "-backup")
    async for _ in _llm_router(model=chain, provider_params=params, max_tokens=64):
        pass
    first, second = [json.loads(call.content) for call in wire.calls]
    assert first["model"] != second["model"]
    assert first[field] == second[field] == [{"role": "user", "content": [part]}]
    assert first["tools"] == second["tools"] == [tool]


@pytest.mark.parametrize("api", ["messages", "responses", "chat_completions"])
async def test_one_shot_history_survives_retry(wire, monkeypatch, api):
    from pydantic import BaseModel

    class TextBlock(BaseModel):
        type: str
        text: str
        optional: str | None = None

    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    replies.append(httpx.Response(503))
    replies.append(ok_reply(api))
    field = "input" if api == "responses" else "messages"
    part = {"type": "input_text" if api == "responses" else "text", "text": "hello"}
    params = {field: iter([{"role": "user", "content": iter([TextBlock(**part)])}])}
    model = ANTHROPIC if api == "messages" else OPENAI
    agent = Agent(name="probe", model=model, max_tokens=64, tracing_provider=None)
    result = await agent(prompt="Hi", provider_params=params, max_retries=1, retry_delay=0).collect()
    assert result.status.code == "success", result.error
    assert len(calls) == 2
    assert calls[0].content == calls[1].content
    assert json.loads(calls[0].content)[field] == [{"role": "user", "content": [part]}]


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("api", ["messages", "responses", "chat_completions"])
async def test_typed_parameters_and_raw_body_use_their_wire_names(wire, monkeypatch, api):
    from datetime import UTC, datetime

    from pydantic import BaseModel, Field

    class Metadata(BaseModel):
        user_id: str = Field(serialization_alias="userId")
        optional: str | None = None

    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    replies.append(ok_reply(api))
    metadata = Metadata(user_id="alice")
    extra = {"extension": metadata, "timestamp": datetime(2026, 1, 1, tzinfo=UTC)}
    params = {"metadata": metadata, "extra_body": extra}
    model = ANTHROPIC if api == "messages" else OPENAI
    agent = Agent(name="probe", model=model, max_tokens=64, tracing_provider=None)
    result = await agent(prompt="Hi", provider_params=params, max_retries=0).collect()
    assert result.status.code == "success", result.error
    body = json.loads(calls[0].content)
    assert body["metadata"] == {"user_id": "alice"}
    assert body["extension"] == {"userId": "alice"}
    assert body["timestamp"] == "2026-01-01T00:00:00+00:00"


async def test_typed_tools_are_visible_when_filtering_replayed_tool_search(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire
    replies.append(ok_reply("responses"))
    tool = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    native = pytest.importorskip("openai.types.responses").FunctionTool(**tool)
    loaded = {"type": "tool_search_output", "tools": [tool, {**tool, "name": "removed"}]}
    params = {"input": [loaded], "tools": [native]}
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    result = await agent(prompt="Hi", provider_params=params, max_retries=0).collect()
    assert result.status.code == "success", result.error
    body = json.loads(calls[0].content)
    assert body["tools"] == [tool]
    assert body["input"][0]["tools"] == [tool]
    assert len(loaded["tools"]) == 2


@pytest.mark.parametrize("model,api", [(OPENAI, "responses"), (OPENAI, "chat_completions"), (ANTHROPIC, "messages")])
@pytest.mark.parametrize("retries", [None, 0, 1])
async def test_agent_retry_budget_before_first_event(wire, monkeypatch, model, api, retries):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    replies.extend(httpx.Response(code, json={"error": {"message": f"detail {code}"}}) for code in (429, 503))
    replies.append(ok_reply(api))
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
        assert ("detail 429" if retries == 0 else "detail 503") in str(result.error)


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


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("index", [{"index": 0}, {}], ids=["reused", "omitted"])
async def test_chat_sequential_parameterless_calls(wire, monkeypatch, index):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    ran = []

    def ping() -> str:
        """Return a short ping."""
        ran.append("ping")
        return "pong"

    def call(call_id, args):
        tool = {**index, "id": call_id, "type": "function", "function": {"name": "ping", "arguments": args}}
        return chat({"tool_calls": [tool]})

    replies.extend(
        [
            stream(call("first", ""), call("second", "{}"), chat({}, "tool_calls"), "[DONE]"),
            ok_reply("chat_completions"),
        ]
    )
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None, tools=[ping])
    events = [event async for event in agent(prompt="ping twice", max_retries=0)]
    assert events[-1].status.code == "success", events[-1].error
    assert ran == ["ping", "ping"]
    assert [e.item.id for e in events if e.type == "DELTA" and isinstance(e.item, ToolUse)] == ["first", "second"]
    messages = json.loads(requests[1].content)["messages"]
    calls = next(m["tool_calls"] for m in messages if m["role"] == "assistant")
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [{}, {}]
    assert len({c["id"] for c in calls}) == 2


@pytest.mark.parametrize("tail", [{"choices": []}, {}], ids=["empty", "omitted"])
async def test_chat_usage_without_repeated_model(wire, monkeypatch, tail):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    requests, replies = wire
    replies.append(
        stream(
            chat({"content": "ok"}),
            {"choices": [{"index": 0, "finish_reason": "stop"}]},
            {**tail, "usage": {"prompt_tokens": 9, "completion_tokens": 3}},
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


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("bad_count", [None, "unknown", -1, True, 1.5])
async def test_chat_ignores_invalid_usage_after_valid_counts(wire, monkeypatch, bad_count):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    _, replies = wire
    valid = {"prompt_tokens": 9, "completion_tokens": 3}
    replies.append(
        stream(
            chat({"content": "ok"}),
            chat({}, "stop"),
            {"choices": [], "usage": {**valid, "total_tokens": "unknown"}},
            {"choices": [], "usage": {"prompt_tokens": 8}},
            {"usage": {**valid, "prompt_tokens": bad_count}},
            {"choices": [], "usage": {**valid, "completion_tokens": bad_count}},
            "[DONE]",
        )
    )
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    result = await agent(prompt="hello", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.collect_text() == "ok"
    assert result.usage[f"{OPENAI}:input_text_tokens"] == 9
    assert result.usage[f"{OPENAI}:output_text_tokens"] == 3


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(
    "invalid",
    [None, {"status": "incomplete"}, {"name": ""}, {"call_id": ""}, {"arguments": None}, {"arguments": ""}],
    ids=["complete", "incomplete", "no-name", "no-call-id", "missing-args", "ambiguous-args"],
)
async def test_responses_done_only_function_call(wire, monkeypatch, invalid):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    ran = []

    def lookup(city: str = "default") -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    created, *_, completed = response_events("")
    item = {
        "type": "function_call",
        "id": "f",
        "call_id": "c",
        "name": "lookup",
        "arguments": '{"city":"Lima"}',
        "status": "completed",
        **(invalid or {}),
    }
    done = {"type": "response.output_item.done", "output_index": 0, "item": item}
    completed["response"]["output"] = [item]
    replies.extend([stream(created, done, completed), ok_reply("responses")])
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None, tools=[lookup])
    events = [event async for event in agent(prompt="lookup", max_retries=0)]
    if invalid:
        assert events[-1].status.code == "error"
        assert not ran and len(requests) == 1
        return
    assert events[-1].status.code == "success", events[-1].error
    assert ran == ["Lima"]
    assert streamed_tool_inputs(events) == {"f": {"city": "Lima"}}
    assert [e.item.type for e in events if e.type == "DELTA" and e.item.id == "f"] == ["tool_use", "content_block_stop"]
    history = json.loads(requests[1].content)["input"]
    call, output = [i for i in history if i.get("call_id") == "c"]
    assert call["name"] == "lookup" and json.loads(call["arguments"]) == {"city": "Lima"}
    assert output["type"] == "function_call_output"


@pytest.mark.usefixtures("decoder")
async def test_responses_repeated_done_for_parameterless_tool(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    ran = []

    def ping() -> str:
        """Return a short ping."""
        ran.append("ping")
        return "pong"

    created, *_, completed = response_events("")
    item = {"type": "function_call", "id": "f", "name": "ping", "call_id": "c", "arguments": "", "status": "completed"}
    done = {"type": "response.output_item.done", "output_index": 0, "item": item}
    replies.extend([stream(created, done, done, completed), ok_reply("responses")])
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None, tools=[ping])
    events = [event async for event in agent(prompt="ping", max_retries=0)]
    assert events[-1].status.code == "success", events[-1].error
    assert ran == ["ping"] and len(requests) == 2
    assert [e.item.type for e in events if e.type == "DELTA" and e.item.id == "f"] == ["tool_use", "content_block_stop"]


@pytest.mark.usefixtures("decoder")
async def test_responses_hosted_search_replays_native_items(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    ran = []

    def lookup(city: str) -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    # Hosted search uses an object for arguments and no client call ID, unlike the
    # local function call that follows.
    search = {
        "type": "tool_search_call",
        "id": "s",
        "execution": "server",
        "call_id": None,
        "arguments": {"paths": ["lookup"]},
    }
    found = {
        "type": "tool_search_output",
        "id": "o",
        "execution": "server",
        "call_id": None,
        "tools": [{"type": "function", "name": "lookup", "defer_loading": True}],
    }
    call = {"type": "function_call", "id": "f", "name": "lookup", "call_id": "c", "arguments": '{"city":"Lima"}'}
    created, *_, completed = response_events("")
    events = [created]
    for index, item in enumerate((search, found, call)):
        events.append({"type": "response.output_item.added", "output_index": index, "item": item})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    replies.extend([stream(*events, completed), stream(*response_events("ok"))])
    model = "openai/gpt-5.4-mini"
    agent = Agent(name="probe", model=model, tools=[Tool(handler=lookup, defer_loading=True)], tracing_provider=None)
    result = await agent(prompt="Look up Lima", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert ran == ["Lima"]
    assert result.usage[f"{model}:tool_search_requests"] == 1
    history = json.loads(requests[1].content)["input"]
    assert [item for item in history if item.get("type") in ("tool_search_call", "tool_search_output")] == [
        search,
        found,
    ]


@pytest.mark.parametrize("event", ["response.output_item.added", "response.output_item.done"])
@pytest.mark.parametrize("invalid", [{"call_id": None}, {"arguments": {"city": "Lima"}}])
async def test_responses_function_calls_reject_hosted_search_fields(wire, event, invalid):
    from timbal.core.llm import _PROVIDERS, _resolve_client

    _, replies = wire
    item = {"type": "function_call", "id": "f", "name": "lookup", "call_id": "c", "arguments": "{}", **invalid}
    replies.append(stream({"type": event, "item": item}))
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, None)
    with pytest.raises(ValueError):
        await anext(await client.responses.create(stream=True))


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


def response_call_cases():
    args = '{"city":"Paris"}'
    _, added, done, _ = limited_responses(args)
    _, _, final, _ = limited_responses(args, done_only=True)
    delta = {"type": "response.function_call_arguments.delta", "item_id": "f", "output_index": 0, "delta": args}
    changed = {**done, "item": {**done["item"], "id": "g"}}
    parallel = {**done, "item": {**done["item"], "id": "g", "call_id": "d"}, "output_index": 1}
    other = {**final, "arguments": '{"city":"London"}'}
    equivalent = {**final, "arguments": '{"city": "Paris"}', "sequence_number": 2}

    first, last = ({**delta, "delta": part} for part in (args[:9], args[9:]))
    yield pytest.param([first, added, last, final, done], ["c"], id="delta-before-header")
    yield pytest.param([first, last, added, done], ["c"], id="all-deltas-before-header")
    yield pytest.param([first, last, done], ["c"], id="deltas-without-header")
    yield pytest.param([first, last, added, other, done], [], id="early-delta-conflict")
    yield pytest.param([first, parallel], [], id="unmatched-delta")
    yield pytest.param([added, delta, final, changed], ["c"], id="changed-item-id")
    yield pytest.param([final, added, changed], ["c"], id="late-header-changed-item-id")
    yield pytest.param([other, added, changed], [], id="late-header-conflict")
    early = {**final, "item_id": "early"}
    yield pytest.param([early, done], ["c"], id="no-header-changed-item-id")
    omitted = {**done, "item": {k: v for k, v in done["item"].items() if k != "arguments"}}
    yield pytest.param([added, early, omitted], ["c"], id="arguments-only-on-renamed-event")
    yield pytest.param([added, delta, early, omitted], ["c"], id="renamed-after-delta")
    yield pytest.param([added, delta, {**other, "item_id": "early"}, omitted], [], id="renamed-delta-conflict")
    yield pytest.param([early, omitted], ["c"], id="split-completions-no-header")
    yield pytest.param([early, parallel, omitted], ["d", "c"], id="split-completions-interleaved")
    unindexed = {k: v for k, v in early.items() if k != "output_index"}
    yield pytest.param([{**unindexed, "call_id": "c"}, done], ["c"], id="match-by-call-id")
    yield pytest.param([added, {**unindexed, "call_id": "c"}, omitted], ["c"], id="arguments-only-by-call-id")
    yield pytest.param([unindexed, done], [], id="no-shared-identifier")
    yield pytest.param([early, parallel, done], ["d", "c"], id="interleaved-early-arguments")
    yield pytest.param([{**early, "call_id": "other"}, done], [], id="early-call-id-conflict")
    yield pytest.param([{**early, "arguments": other["arguments"]}, done], [], id="early-arguments-conflict")
    yield pytest.param([added, delta, final, done, changed], ["c"], id="repeated-call")
    yield pytest.param([added, delta, final, done, parallel], ["c", "d"], id="parallel")
    yield pytest.param([added, final, done], ["c"], id="arguments-done")
    yield pytest.param([added, done], ["c"], id="item-done")
    yield pytest.param([equivalent, done], ["c"], id="no-header")
    yield pytest.param([final, equivalent, done], ["c"], id="repeated-arguments")
    yield pytest.param([other, done], [], id="conflicting-arguments")
    yield pytest.param([{**final, "name": "other"}, done], [], id="conflicting-name")
    yield pytest.param([added, other, changed], [], id="changed-item-conflict")
    yield pytest.param([final, other, done], [], id="conflicting-arguments-before-header")
    yield pytest.param([final, parallel], [], id="unmatched-arguments")
    yield pytest.param([added, {**added, "item": {**added["item"], "id": "g"}}, done], [], id="duplicate-header")


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(("chunks", "call_ids"), list(response_call_cases()))
async def test_responses_call_identity_and_final_arguments(wire, monkeypatch, chunks, call_ids):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    ran = []

    def lookup(city: str) -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    created, *_, completed = response_events("")
    completed["response"]["output"] = [e["item"] for e in chunks if e["type"] == "response.output_item.done"]
    replies.extend([stream(created, *chunks, completed), ok_reply("responses")])
    agent = Agent(name="probe", model=OPENAI, tools=[lookup], tracing_provider=None)
    events = [event async for event in agent(prompt="lookup", max_retries=0)]
    if not call_ids:
        assert events[-1].status.code == "error"
        assert not ran and len(requests) == 1
        return

    assert events[-1].status.code == "success", events[-1].error
    item_ids = {"c": "f", "d": "g"}
    expected = {item_ids[call_id]: {"city": "Paris"} for call_id in call_ids}
    assert streamed_tool_inputs(events) == expected
    stops = [e.item.id for e in events if e.type == "DELTA" and e.item.type == "content_block_stop"]
    assert [item_id for item_id in stops if item_id in expected] == list(expected)
    assert ran == ["Paris"] * len(call_ids)
    history = json.loads(requests[1].content)["input"]
    calls = [i for i in history if i.get("type") == "function_call"]
    assert [i["call_id"] for i in calls] == call_ids
    assert [json.loads(i["arguments"]) for i in calls] == list(expected.values())
    assert [i["call_id"] for i in history if i.get("type") == "function_call_output"] == call_ids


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
    + [("responses", "incomplete_item"), ("responses", "arguments_done"), ("responses", "reformatted")],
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
        if state == "reformatted":
            first = list(first)
            first.insert(
                2,
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "f",
                    "output_index": 0,
                    "delta": json.dumps(json.loads(args)),
                },
            )
        second = response_events("ok")
    else:
        first, second = limited_messages(args), message_events("ok")
    replies.extend([stream(*first), stream(*second)])
    model = ANTHROPIC if api == "messages" else OPENAI
    agent = Agent(name="probe", model=model, max_tokens=128, tracing_provider=None, tools=[lookup])
    result = await agent(prompt="compare", max_retries=2, retry_delay=0).collect()
    if state in ("complete", "arguments_done", "reformatted"):
        assert result.status.code == "success", result.error
        assert ran == ["Zürich"]
        assert len(requests) == 2
    else:
        assert ran == []
        assert len(requests) == 1
        assert result.status.code == "error"


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("field", ["chat_name", "name", "call_id", "arguments", "done_name"])
async def test_conflicting_call_cannot_execute(wire, monkeypatch, field):
    requests, replies = wire
    ran = []

    def lookup(city: str = "default") -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    args = '{"city":"Paris"}'
    if field == "chat_name":
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
        header = {"index": 0, "id": "c", "type": "function", "function": {"name": "other", "arguments": ""}}
        update = {**header, "function": {"name": "lookup", "arguments": args}}
        replies.append(
            stream(chat({"tool_calls": [header]}), chat({"tool_calls": [update]}), chat({}, "tool_calls"), "[DONE]")
        )
    else:
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        created, added, done, end = limited_responses(args, done_only=field == "done_name")
        delta = {"type": "response.function_call_arguments.delta", "item_id": "f", "output_index": 0, "delta": args}
        if field == "done_name":
            done["name"] = "other"
        else:
            done["item"][field] = '{"city":"Tokyo"}' if field == "arguments" else "other"
        replies.append(stream(created, added, delta, done, end))
    replies.append(ok_reply("chat_completions" if field == "chat_name" else "responses"))
    agent = Agent(name="probe", model=OPENAI, tools=[lookup], tracing_provider=None)
    result = await agent(prompt="check", max_retries=2, retry_delay=0).collect()
    assert ran == []
    assert result.status.code == "error"
    assert len(requests) == 1


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("inline", [False, True])
async def test_messages_tool_inputs_match_their_blocks(wire, inline):
    requests, replies = wire
    ran = []

    def lookup(city: str = "default") -> str:
        """Return the requested city."""
        ran.append(city)
        return city

    start, tool, args, stop, delta, end = limited_messages('{"city":"Paris"}')
    delta["delta"]["stop_reason"] = "tool_use"
    if inline:
        tool["content_block"]["input"] = {"city": "Paris"}
        blocks = [tool, stop]
    else:
        other = {**tool, "index": 1, "content_block": {**tool["content_block"], "id": "c2"}}
        second = {**args, "index": 1, "delta": {**args["delta"], "partial_json": '{"city":"Tokyo"}'}}
        blocks = [tool, other, args, stop, second, {**stop, "index": 1}]
    replies.extend([stream(start, *blocks, delta, end), stream(*message_events("ok"))])
    agent = Agent(name="probe", model=ANTHROPIC, max_tokens=64, tools=[lookup], tracing_provider=None)
    events = [e async for e in agent(prompt="check", max_retries=0)]
    expected = ["Paris"] if inline else ["Paris", "Tokyo"]
    assert events[-1].status.code == "success", events[-1].error
    assert sorted(ran) == expected
    assert streamed_tool_inputs(events) == {f"m-{i}": {"city": city} for i, city in enumerate(expected)}
    messages = json.loads(requests[1].content)["messages"]
    calls = next(m["content"] for m in messages if m["role"] == "assistant")
    assert [call["input"]["city"] for call in calls] == expected


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("created", [{}, {"response": {}}, {"response": {"model": None}}])
async def test_responses_created_without_model(wire, monkeypatch, created):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    _, replies = wire
    _, *events = response_events("hello")
    replies.append(stream({"type": "response.created", **created}, *events))
    result = await Agent(name="probe", model=OPENAI, tracing_provider=None)(prompt="test", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.collect_text() == "hello"
    assert result.usage[f"{OPENAI}:output_text_tokens"] == 5


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 2},
        {"output_tokens": 3},
        {"input_tokens": "unknown", "output_tokens": 3},
        {"input_tokens": 2, "output_tokens": None},
        {"input_tokens": 2, "output_tokens": 3, "total_tokens": "unknown"},
    ],
)
async def test_responses_malformed_usage_preserves_answer(wire, monkeypatch, usage):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    _, replies = wire
    events = list(response_events("answer"))
    events[-1]["response"]["usage"] = usage
    replies.append(stream(*events))
    result = await Agent(name="probe", model=OPENAI, tracing_provider=None)(prompt="test", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.collect_text() == "answer"
    if "total_tokens" in usage:
        assert result.usage[f"{OPENAI}:input_text_tokens"] == 2
        assert result.usage[f"{OPENAI}:output_text_tokens"] == 3
    else:
        assert not any(key.startswith(OPENAI) for key in result.usage)


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("missing", [False, True])
async def test_responses_optional_completion_metadata(wire, monkeypatch, missing):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    events = list(response_events("answer"))
    response = events[-1]["response"]
    for key in ("usage", "status"):
        if missing:
            del response[key]
        else:
            response[key] = None
    replies.append(stream(*events))
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    result = await agent(prompt="check", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.collect_text() == "answer"
    assert result.output.stop_reason == "completed"
    assert not any(key.startswith(OPENAI) for key in result.usage)
    assert len(requests) == 1


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("delivery", ["multipart", "item_only", "empty_part", "delta_only", "late_part"])
async def test_responses_preserves_all_text_once(wire, monkeypatch, delivery):
    from timbal.types.events.delta import Text, TextDelta

    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    requests, replies = wire
    created, added, part, done, completed = response_events("")
    parts = ["Hello ", "world"]
    done["item"]["content"] = [{**part["part"], "text": text} for text in parts]
    middle = []
    if delivery in ("multipart", "delta_only", "late_part"):
        for index, text in enumerate(parts):
            if delivery == "multipart":
                middle.append({**part, "content_index": index})
            middle.append(
                {
                    "type": "response.output_text.delta",
                    "item_id": "msg_a",
                    "output_index": 0,
                    "content_index": index,
                    "delta": text,
                }
            )
            if delivery == "late_part" and index == 0:
                middle.append(part)
    elif delivery == "empty_part":
        middle.append(part)
    replies.append(stream(created, added, *middle, done, completed))
    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    events = [e async for e in agent(prompt="check", max_retries=0)]
    assert events[-1].status.code == "success", events[-1].error
    assert events[-1].output.collect_text() == "Hello world"
    items = [e.item for e in events if e.type == "DELTA" and isinstance(e.item, (Text, TextDelta))]
    assert sum(isinstance(item, Text) for item in items) == 1
    assert "".join(item.text if isinstance(item, Text) else item.text_delta for item in items) == "Hello world"
    assert len(requests) == 1


@pytest.mark.usefixtures("decoder")
async def test_responses_refusal_preserves_encrypted_reasoning_without_tools(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire
    created, _, _, done, completed = response_events("")
    created["response"]["model"] = completed["response"]["model"] = "gpt-5"
    reasoning = {"type": "reasoning", "id": "rs_test", "encrypted_content": "opaque", "summary": []}
    _, _, tool, _ = limited_responses('{"city":"Paris"}')
    done["item"]["content"] = [{"type": "refusal", "refusal": "I can't help."}]
    items = [reasoning, tool["item"], done["item"]]
    completed["response"]["output"] = items
    chunks = [{"type": "response.output_item.done", "output_index": i, "item": item} for i, item in enumerate(items)]
    replies.append(stream(created, *chunks, completed))
    agent = Agent(name="probe", model="openai/gpt-5", tracing_provider=None)
    result = await agent(prompt="check", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.stop_reason == "refusal"
    assert result.output.collect_text() == "I can't help."
    assert result.output.metadata["reasoning_model"] == "gpt-5"
    thought, message = result.output.to_openai_responses_input()
    assert thought == reasoning
    assert message["role"] == "assistant"
    assert len(calls) == 1


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize("api,done_only", [("responses", False), ("responses", True), ("chat_completions", False)])
async def test_refusal_is_streamed_once_and_retained(wire, monkeypatch, api, done_only):
    from timbal.types.events.delta import Text, TextDelta

    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    calls, replies = wire
    chunks = ["I can’t ", "do that."]
    refusal = "".join(chunks)
    if api == "responses":
        created, added, part, done, completed = response_events("")
        part["part"] = {"type": "refusal", "refusal": ""}
        done["item"]["content"] = [{"type": "refusal", "refusal": refusal}]
        ids = {"item_id": "msg_a", "output_index": 0, "content_index": 0}
        deltas = (
            []
            if done_only
            else [
                part,
                *({"type": "response.refusal.delta", **ids, "delta": chunk} for chunk in chunks),
                {"type": "response.refusal.done", **ids, "refusal": refusal},
                {"type": "response.content_part.done", **ids, "part": done["item"]["content"][0]},
            ]
        )
        replies.append(stream(created, added, *deltas, done, completed))
    else:
        replies.append(stream(*(chat({"refusal": chunk}) for chunk in chunks), chat({}, "stop"), "[DONE]"))

    agent = Agent(name="probe", model=OPENAI, tracing_provider=None)
    events = [e async for e in agent(prompt="say hello")]
    result = events[-1]
    assert result.status.code == "success", result.error
    assert result.output.collect_text() == refusal
    assert result.output.stop_reason == "refusal"
    parts = [e.item for e in events if e.type == "DELTA" and isinstance(e.item, (Text, TextDelta))]
    assert "".join(item.text if isinstance(item, Text) else item.text_delta for item in parts) == refusal
    assert len(calls) == 1


@pytest.mark.usefixtures("decoder")
@pytest.mark.parametrize(
    "block",
    [
        {"type": "redacted_thinking", "data": "opaque+/=="},
        {"type": "thinking", "thinking": "Checking", "signature": "opaque+/=="},
    ],
)
async def test_messages_thinking_reaches_next_request_in_order(wire, block):
    requests, replies = wire
    start, tool, args, stop, delta, end = limited_messages('{"city":"Paris"}')
    delta["delta"]["stop_reason"] = "tool_use"
    replies.extend(
        [
            stream(
                start,
                {"type": "content_block_start", "index": 0, "content_block": block},
                {"type": "content_block_stop", "index": 0},
                *({**event, "index": 1} for event in (tool, args, stop)),
                delta,
                end,
            ),
            stream(*message_events("ok")),
        ]
    )

    def lookup(city: str) -> str:
        """Return the requested city."""
        return city

    agent = Agent(name="probe", model=ANTHROPIC, max_tokens=64, tools=[lookup], tracing_provider=None)
    events = [e async for e in agent(prompt="check")]
    assert events[-1].status.code == "success", events[-1].error
    assert all("opaque+/==" not in str(e.item) for e in events if e.type == "DELTA")
    blocks = json.loads(requests[1].content)["messages"][-2]["content"]
    assert blocks[0] == block
    assert blocks[1]["type"] == "tool_use"


def test_redacted_thinking_only_replays_to_messages():
    from timbal.types.content.custom import CustomContent
    from timbal.types.message import Message

    block = {"type": "redacted_thinking", "data": "opaque+/==", "future_field": "keep"}
    msg = Message(role="assistant", content=[CustomContent(value=block)])
    assert msg.to_anthropic_input()["content"] == [block]
    assert msg.to_openai_chat_completions_input() is None
    assert msg.to_openai_responses_input() == []


@pytest.mark.parametrize(
    "model,api,invalid",
    [
        (OPENAI, "chat_completions", {"choices": [{}]}),
        (OPENAI, "chat_completions", chat({"content": 23})),
        (OPENAI, "chat_completions", chat({"tool_calls": [{"index": "0"}]})),
        (OPENAI, "chat_completions", chat({"tool_calls": [{"function": {"arguments": {}}}]})),
        (OPENAI, "responses", {"type": "response.output_text.delta", "item_id": "m"}),
        (OPENAI, "responses", {"type": "response.refusal.delta", "item_id": "m", "delta": 1}),
        (OPENAI, "responses", {"type": "response.function_call_arguments.delta", "delta": "{}"}),
        (OPENAI, "responses", {"type": "response.output_item.added", "item": {"type": "function_call", "id": "i"}}),
        (
            ANTHROPIC,
            "messages",
            {"type": "content_block_delta", "index": "0", "delta": {"type": "text_delta", "text": "x"}},
        ),
        (ANTHROPIC, "messages", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta"}}),
        (
            ANTHROPIC,
            "messages",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "redacted_thinking"}},
        ),
    ],
)
async def test_invalid_fragment_rejected_before_yield(wire, model, api, invalid):
    from timbal.core.llm import _PROVIDERS, _resolve_client

    requests, replies = wire
    replies.append(stream(invalid))
    provider = model.split("/")[0]
    client, _ = _resolve_client(provider, _PROVIDERS[provider], "test", None, None)
    endpoint = client.chat.completions if api == "chat_completions" else getattr(client, api)
    with pytest.raises(ValueError):
        await anext(await endpoint.create(stream=True))
    assert len(requests) == 1


async def test_unknown_fields_preserved_without_changing_collector(wire):
    from timbal.collectors import get_collector_registry
    from timbal.collectors.impl.responses import ResponseCollector
    from timbal.core.llm import _PROVIDERS, _resolve_client

    _, replies = wire
    extra = {"future": [{"nested": "preserved"}]}
    event = {"type": "response.completed", "choices": [], "response": extra}
    replies.append(stream(event))
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, None)
    events = [e async for e in await client.responses.create(stream=True)]
    assert events == [event]
    assert get_collector_registry().get_collector_type(events[0]) is ResponseCollector
