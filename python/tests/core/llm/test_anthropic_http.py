"""Messages transport tests with byte-level SSE fixtures and no API keys."""

import json

import httpx
import pytest
from timbal import Agent
from timbal.core.llm.http_transport import AnthropicClient

MODEL = "anthropic/claude-haiku-4-5"
STOP = ("message_stop", {})


def start(model=MODEL):
    return "message_start", {
        "message": {
            "id": "m",
            "model": model.split("/", 1)[1],
            "usage": {
                "input_tokens": 9,
                "cache_read_input_tokens": 8,
                "cache_creation_input_tokens": 6,
                "cache_creation": {"ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 2},
            },
        }
    }


def stream(*events):
    # Leave 'type' out of the envelope to exercise fallback to the SSE event name.
    data = "".join(f"event: {kind}\r\ndata: {json.dumps(body)}\r\n\r\n" for kind, body in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data)


def block(index, content, *deltas):
    yield "content_block_start", {"index": index, "content_block": content}
    for delta in deltas:
        yield "content_block_delta", {"index": index, "delta": delta}
    yield "content_block_stop", {"index": index}


def text_reply(model=MODEL):
    return stream(
        start(model),
        ("ping", {}),
        ("future_event", {}),
        *block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "hi"}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}),
        STOP,
    )


@pytest.mark.parametrize("model", [MODEL, "anthropic/claude-opus-5-6", "anthropic/claude-sonnet-5-6"])
async def test_messages_request_and_cache_usage(wire, model):
    calls, replies = wire
    replies.extend([httpx.Response(429, json={"error": {"message": "busy"}}), text_reply(model)])
    agent = Agent(
        name="probe",
        model=model,
        max_tokens=64,
        tracing_provider=None,
        model_params={
            "extra_headers": {"anthropic-beta": "test-beta"},
            "extra_body": {"metadata": {"user_id": "test"}},
        },
    )
    result = await agent(prompt="hello", max_retries=1, retry_delay=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "hi"
    assert result.output.stop_reason == "end_turn"
    assert result.usage == {
        f"{model}:input_tokens": 9,
        f"{model}:output_tokens": 3,
        f"{model}:cache_read_input_tokens": 8,
        f"{model}:ephemeral_5m_input_tokens": 4,
        f"{model}:ephemeral_1h_input_tokens": 2,
    }
    assert len(calls) == 2
    request = calls[1]
    assert str(request.url) == "https://example.invalid/proxy/v1/messages"
    assert request.headers["x-api-key"] == "local-test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["anthropic-beta"] == "test-beta"
    assert request.headers["x-provider"] == "anthropic"
    assert request.headers["x-timbal-run-id"] == result.run_id
    body = json.loads(request.content)
    assert body["model"] == model.split("/", 1)[1]
    assert body["stream"] is True and body["max_tokens"] == 64
    assert body["metadata"] == {"user_id": "test"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert not {"extra_body", "extra_headers", "timeout"}.intersection(body)


async def test_streamed_tool_json_and_thinking_round_trip(wire):
    calls, replies = wire
    replies.extend(
        [
            stream(
                start(),
                *block(
                    0,
                    {"type": "thinking", "thinking": ""},
                    {"type": "thinking_delta", "thinking": "example"},
                    {"type": "signature_delta", "signature": "signed"},
                ),
                *block(
                    1,
                    {"type": "tool_use", "id": "tool_1", "name": "lookup", "input": {}},
                    {"type": "input_json_delta", "partial_json": '{"n":'},
                    {"type": "input_json_delta", "partial_json": "4}"},
                ),
                ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
                STOP,
            ),
            text_reply(),
        ]
    )

    def lookup(n: int) -> str:
        """Return the requested number."""
        return str(n)

    agent = Agent(name="probe", model=MODEL, max_tokens=64, tracing_provider=None, tools=[lookup])
    result = await agent(prompt="hello", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.usage["lookup:requests"] == 1
    assert len(calls) == 2
    messages = json.loads(calls[1].content)["messages"]
    thought, tool = messages[-2]["content"]
    assert thought["signature"] == "signed"
    assert tool["id"] == "tool_1" and tool["input"] == {"n": 4}
    assert messages[-1]["content"][0]["tool_use_id"] == "tool_1"


@pytest.mark.parametrize(
    "reply",
    [
        stream(start()),
        stream(start(), ("error", {"error": {"message": "overloaded"}})),
        stream(start(), ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}})),
    ],
)
async def test_incomplete_or_failed_messages_stream(wire, reply):
    _, replies = wire
    replies.append(reply)
    client = AnthropicClient(api_key="local", default_headers={})
    try:
        events = await client.messages.create(stream=True)
        with pytest.raises(RuntimeError):
            _ = [e async for e in events]
    finally:
        await client.close()


async def test_models_warmup_uses_proxy_path(wire):
    calls, replies = wire
    replies.append(httpx.Response(200, json={"data": []}))
    client = AnthropicClient(api_key="local", default_headers={})
    try:
        await client.models.list()
        assert calls[0].url.path == "/proxy/v1/models"
    finally:
        await client.close()


async def test_messages_early_close_releases_connection(wire):
    from timbal.core.llm.messages import prepare_messages_request

    class Pending(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'event: message_start\ndata: {"type":"message_start"}\n\n'
            pytest.fail("The stream should close immediately after the first event")

        async def aclose(self):
            self.closed = True

    _, replies = wire
    pending = Pending()
    replies.append(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=pending))
    client = AnthropicClient(api_key="local", default_headers={})
    try:
        create, _ = prepare_messages_request(
            client=client,
            model_name="claude-haiku-4-5",
            request_headers={},
            system_prompt=None,
            messages=[],
            tools=None,
            max_tokens=64,
            temperature=None,
            output_model=None,
            provider_params={},
        )
        events = create()
        assert (await anext(events)).type == "message_start"
        await events.aclose()
        assert pending.closed
    finally:
        await client.close()
