"""Wire-level tests that run without the OpenAI SDK or API credentials."""

import json

import httpx
import pytest
from timbal import Agent
from timbal.core.fallback_model import is_retryable_provider_error
from timbal.core.llm.http_transport import APIStatusError, OpenAIClient, RateLimitError

HEADERS = {"content-type": "text/event-stream"}


def stream(*events):
    data = "".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events)
    return httpx.Response(200, headers=HEADERS, content=data)


def response(model="gpt-4.1-mini", *, usage=None, service_tier=None):
    return stream(
        {"type": "response.created", "response": {"model": model}},
        {"type": "response.output_item.added", "item": {"id": "i", "type": "message"}},
        {"type": "response.content_part.added", "item_id": "i", "part": {"type": "output_text", "text": ""}},
        {"type": "response.output_text.delta", "item_id": "i", "delta": "hi"},
        {"type": "response.output_item.done", "item": {"id": "i", "type": "message"}},
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "model": model,
                "service_tier": service_tier,
                "usage": usage or {"input_tokens": 2, "output_tokens": 1},
            },
        },
    )


async def test_responses_retries_before_output_and_preserves_wire_options(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire
    replies.extend([httpx.Response(429, json={"error": {"message": "busy"}}), response()])
    agent = Agent(
        name="probe",
        model="openai/gpt-4.1-mini",
        max_tokens=64,
        tracing_provider=None,
        model_params={
            "extra_body": {"metadata": {"test": "yes"}},
            "extra_headers": {"x-test": "ok"},
            "extra_query": {"x": "1"},
        },
    )
    result = await agent(prompt="hello", max_retries=1, retry_delay=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "hi"
    assert result.usage["openai/gpt-4.1-mini:output_text_tokens"] == 1
    assert len(calls) == 2
    request = calls[1]
    assert str(request.url) == "https://example.invalid/proxy/v1/responses?x=1"
    assert request.headers["authorization"] == "Bearer local-test"
    assert request.headers["x-provider"] == "openai"
    assert request.headers["x-test"] == "ok"
    assert request.headers["x-timbal-run-id"] == result.run_id
    body = json.loads(request.content)
    assert body["stream"] is True and body["store"] is False
    assert body["max_output_tokens"] == 64
    assert body["metadata"] == {"test": "yes"}
    assert not {"extra_body", "extra_query", "extra_headers", "timeout"}.intersection(body)


async def test_sparse_chat_stream_with_usage_after_finish(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "chat_completions")
    calls, replies = wire
    replies.append(
        stream(
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "model": "gpt-4.1-mini", "usage": {"prompt_tokens": 6, "completion_tokens": 1}},
        )
    )
    agent = Agent(name="probe", model="openai/gpt-4.1-mini", tracing_provider=None)
    result = await agent(prompt="hello", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.output.content[0].text == "hi"
    assert result.usage["openai/gpt-4.1-mini:input_text_tokens"] == 6
    assert calls[0].url.path == "/proxy/v1/chat/completions"


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
async def test_astra_usage_from_native_stream(wire, monkeypatch, api):
    """The two APIs put identical billing details in different usage envelopes."""
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
    _, replies = wire
    model = "gpt-6.3-astra"
    details = {
        "cached_tokens": 4_000,
        "cache_write_tokens": 7_000,
        "cache_write_tokens_details": {"ttl_30m_tokens": 3_000, "ttl_12h_tokens": 4_000},
        "audio_tokens": 1_200,
    }
    if api == "responses":
        usage = {"input_tokens": 272_001, "output_tokens": 10, "input_tokens_details": details}
        replies.append(response(model, usage=usage, service_tier="fast"))
    else:
        usage = {"prompt_tokens": 272_001, "completion_tokens": 10, "prompt_tokens_details": details}
        replies.append(
            stream(
                {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
                {"choices": [], "model": model, "service_tier": "fast", "usage": usage},
            )
        )
    agent = Agent(name="probe", model=f"openai/{model}", tracing_provider=None)
    result = await agent(prompt="hello", max_retries=0).collect()
    assert result.status.code == "success", result.error
    assert result.usage == {
        f"openai/{model}:input_text_tokens_long_context_fast": 259_801,
        f"openai/{model}:input_audio_tokens_long_context_fast": 1_200,
        f"openai/{model}:input_cached_tokens_long_context_fast": 4_000,
        f"openai/{model}:input_cache_write_tokens_long_context_fast": 3_000,
        f"openai/{model}:input_cache_write_tokens_12h_long_context_fast": 4_000,
        f"openai/{model}:output_text_tokens_long_context_fast": 10,
    }


@pytest.mark.parametrize(
    "reply",
    [
        stream({"type": "response.created", "response": {"model": "test"}}),
        stream({"type": "response.failed", "response": {"error": {"message": "failed"}}}),
        stream({"type": "error", "message": "bad request"}),
    ],
)
async def test_broken_response_cannot_succeed(wire, reply):
    _, replies = wire
    replies.append(reply)
    client = OpenAIClient(api_key="local", default_headers={})
    try:
        events = await client.responses.create(stream=True)
        with pytest.raises(RuntimeError):
            _ = [e async for e in events]
    finally:
        await client.close()


@pytest.mark.parametrize("code,retry", [(401, False), (400, False), (429, True), (503, True)])
async def test_provider_errors_keep_status_and_retry_after(wire, code, retry):
    calls, replies = wire
    replies.append(httpx.Response(code, headers={"Retry-After": "1"}, json={"error": {"message": "details"}}))
    client = OpenAIClient(api_key="Bearer test", default_headers={"x-provider": "timbal"})
    try:
        events = await client.responses.create(stream=True)
        with pytest.raises(APIStatusError) as err:
            await anext(events)
        assert err.value.status_code == code
        assert err.value.body["error"]["message"] == "details"
        assert err.value.response.headers["Retry-After"] == "1"
        assert is_retryable_provider_error(err.value) is retry
        assert isinstance(err.value, RateLimitError) is (code == 429)
        assert calls[0].headers["authorization"] == "Bearer test"
    finally:
        await client.close()


async def test_transport_timeout_retries_before_first_event(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire
    replies.extend([httpx.ConnectTimeout("unavailable"), response()])
    agent = Agent(name="probe", model="openai/gpt-4.1-mini", tracing_provider=None)
    result = await agent(prompt="hello", max_retries=1, retry_delay=0).collect()
    assert result.status.code == "success", result.error
    assert len(calls) == 2


async def test_interrupted_stream_is_closed_and_never_retried(wire, monkeypatch):
    monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
    calls, replies = wire

    class Interrupted(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'data: {"type":"response.created","response":{"model":"gpt-4.1-mini"}}\n\n'
            yield b'data: {"type":"response.output_item.added","item":{"id":"i","type":"message"}}\n\n'
            yield b'data: {"type":"response.content_part.added","item_id":"i","part":{"type":"output_text","text":"hi"}}\n\n'
            raise httpx.ReadError("connection lost")

        async def aclose(self):
            self.closed = True

    interrupted = Interrupted()
    replies.extend([httpx.Response(200, headers=HEADERS, stream=interrupted), response()])
    agent = Agent(name="probe", model="openai/gpt-4.1-mini", tracing_provider=None)
    result = await agent(prompt="hello", max_retries=1, retry_delay=0).collect()
    assert result.status.code == "error"
    assert interrupted.closed
    assert len(calls) == 1
