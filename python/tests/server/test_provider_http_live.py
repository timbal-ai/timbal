"""Opt-in live provider checks through Uvicorn, with no SDK imports.

Run with -m integration. Set TIMBAL_TEST_PLATFORM=1 to also spend platform
credits. TIMBAL_TEST_EXTENDED=1 enables hosted tools and longer prompts
and completions. Hosted tools and thinking use Messages or Responses.
For Chat Completions, run a separate pytest process with
TIMBAL_OPENAI_API=chat_completions and select the openai cases.
"""

import asyncio
import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import uvicorn
from httpx_sse import aconnect_sse
from pydantic import BaseModel
from timbal import Agent, FallbackModel, ModelEntry, Tool
from timbal.collectors.impl.chat_completions import ChatCompletionCollector
from timbal.collectors.impl.messages import MessagesCollector
from timbal.collectors.impl.responses import ResponseCollector
from timbal.core.llm import clients
from timbal.core.llm.prompt_cache import SystemPrompt
from timbal.core.llm.registry import TIMBAL_OPENAI_API
from timbal.server.http import create_app
from timbal.server.jobs import JobStore
from timbal.state.config_loader import resolve_platform_config
from timbal.tools.web_search import WebSearch

pytestmark = pytest.mark.integration
MODELS = {
    "openai": "openai/gpt-4.1-mini",
    "anthropic": "anthropic/claude-haiku-4-5",
    "timbal": "timbal/auto",
    "google": "google/gemini-2.5-flash-lite",
}
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY"}


@dataclass
class Probe:
    """Observe outbound destinations without retaining credentials or response bodies."""

    provider: str
    via: str
    attempts: list = field(default_factory=list, repr=False)
    faults: list = field(default_factory=list)
    stream_fault: str | None = None
    blocked: asyncio.Event = field(default_factory=asyncio.Event)
    closed: asyncio.Event = field(default_factory=asyncio.Event)
    run_id: str = field(default_factory=lambda: uuid4().hex)
    app: object = None
    http: httpx.AsyncClient | None = None

    @property
    def model(self):
        return MODELS[self.provider]

    @property
    def chat(self):
        return self.provider == "openai" and TIMBAL_OPENAI_API == "chat_completions"

    def agent(self, model=None, *, max_tokens=256, **options):
        self.app.state.runnable = Agent(
            name="probe", model=model or self.model, max_tokens=max_tokens, max_iter=3, tracing_provider=None, **options
        )

    def body(self, prompt, retries=0):
        return {"prompt": prompt, "context": {"id": self.run_id}, "max_retries": retries, "retry_delay": 0}

    def check(self, event, model=None):
        assert event["run_id"] == self.run_id and event["path"] == "probe" and event["type"] == "OUTPUT"
        if event["status"]["code"] != "success" or event.get("error"):
            pytest.fail(f"Agent failed, upstream statuses {[a[1] for a in self.attempts]}")
        model = model or self.model
        if model == "timbal/auto":
            served = {k.split(":")[0] for k in event["usage"] if ":output" in k}
            assert len(served) == 1 and model not in served
            model = served.pop()
        for direction in ("input", "output"):
            assert any(k.startswith(f"{model}:{direction}") and v > 0 for k, v in event["usage"].items())
        return event["output"]

    async def run(self, prompt, retries=0):
        response = await self.http.post("/run", json=self.body(prompt, retries))
        response.raise_for_status()
        return response.json()

    async def stream(self, prompt, retries=0, *, on_event=None):
        events = []
        async with aconnect_sse(self.http, "POST", "/stream", json=self.body(prompt, retries)) as stream:
            stream.response.raise_for_status()
            async for message in stream.aiter_sse():
                assert message.event != "expired"
                event = message.json()
                assert event["run_id"] == self.run_id
                if on_event:
                    on_event(event)
                events.append(event)
        assert events and events[-1]["type"] == "OUTPUT"
        return events


class InterruptedStream(httpx.AsyncByteStream):
    """Stop a real HTTP response at a frame boundary without buffering the rest."""

    def __init__(self, stream, probe):
        self.stream = stream
        self.probe = probe

    async def __aiter__(self):
        # The test requests identity encoding. Stop after the first data event
        # even if the proxy delivered several events in the same TCP read.
        pending = b""
        async for part in self.stream:
            pending += part
            pending = pending.replace(b"\r\n", b"\n")
            while b"\n\n" in pending:
                event, pending = pending.split(b"\n\n", 1)
                yield event + b"\n\n"
                if b"data:" not in event or b"event: ping" in event:
                    continue
                self.probe.blocked.set()
                if self.probe.stream_fault == "cut":
                    raise httpx.ReadError("controlled disconnect")
                await asyncio.Event().wait()

    async def aclose(self):
        await self.stream.aclose()
        self.probe.closed.set()


@pytest.fixture(params=["direct", "platform"])
def via(request, monkeypatch):
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    if request.param == "platform":
        if os.getenv("TIMBAL_TEST_PLATFORM") != "1":
            pytest.skip("Set TIMBAL_TEST_PLATFORM=1 to enable live platform billing")
        for key in KEYS.values():
            monkeypatch.delenv(key, raising=False)
        config = resolve_platform_config(force_refresh=True)
        if not config or not config.subject:
            pytest.fail("Platform tests require a configured host, token and organization")
    return request.param


@pytest.fixture(params=["anthropic", "openai"])
async def probe(request, via, monkeypatch):
    if via == "direct" and not os.getenv(KEYS[request.param]):
        pytest.skip(f"Missing {KEYS[request.param]}")
    probe = Probe(request.param, via)
    monkeypatch.setattr(clients, "_CLIENT_CACHE", {})
    send = httpx.AsyncHTTPTransport.handle_async_request

    async def observe(transport, req):
        if req.url.host == "127.0.0.1":
            return await send(transport, req)
        provider = req.headers["x-provider"]
        assert provider in MODELS and req.method == "POST"
        assert req.headers["x-timbal-run-id"] == probe.run_id
        assert req.headers["x-timbal-call-id"]
        if provider == "anthropic":
            proxy, path = "anthropic", "v1/messages"
        elif provider == "openai" and TIMBAL_OPENAI_API == "responses":
            proxy, path = "openai-responses", "v1/responses"
        else:
            proxy, path = "openai-completions", "v1/chat/completions"
        if via == "platform":
            config = resolve_platform_config()
            root = f"https://{config.host}/orgs/{config.subject.org_id}/proxies/{proxy}"
        else:
            root = f"https://api.{provider}.com"
        if str(req.url) != f"{root}/{path}":
            pytest.fail("Unexpected LLM destination")
        body = json.loads(req.content)
        assert body["stream"] is True
        assert body["model"] == MODELS[provider].split("/", 1)[1]
        started = time.monotonic()
        if probe.faults:
            code = probe.faults.pop(0)
            response = httpx.Response(code, headers={"Retry-After": "0.1"}, json={"error": {"message": "injected"}})
        else:
            if probe.stream_fault:
                req.headers["accept-encoding"] = "identity"
            response = await send(transport, req)
            if probe.stream_fault and response.is_success:
                assert response.headers.get("content-encoding", "identity") == "identity"
                response.stream = InterruptedStream(response.stream, probe)
        probe.attempts.append((provider, response.status_code, started, body))
        return response

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", observe)
    # Set the agent per test. Skip unrelated voice/chat lifespan hooks.
    monkeypatch.setenv("TIMBAL_RUNNABLE", f"{__file__}::probe")
    probe.app = create_app()
    probe.app.state.job_store = JobStore()
    server = uvicorn.Server(uvicorn.Config(probe.app, host="127.0.0.1", port=0, lifespan="off", log_level="error"))
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if task.done():
                    await task
                    pytest.fail("Server stopped before readiness")
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60) as client:
            probe.http = client
            yield probe
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        for client in clients._CLIENT_CACHE.values():
            await client.close()


class Score(BaseModel):
    name: str
    score: float


class Result(BaseModel):
    players: list[Score]
    complete: bool


async def test_nested_structured_output(probe):
    probe.agent(output_model=Result)
    output = probe.check(await probe.run("The game is complete. List Jo (12 points) then Sam (9 points)."))
    assert Result.model_validate(output, strict=True) == Result(
        players=[Score(name="Jo", score=12), Score(name="Sam", score=9)], complete=True
    )
    assert len(probe.attempts) == 1
    body = probe.attempts[0][3]
    if probe.provider == "anthropic":
        fmt = body["output_config"]["format"]
    elif TIMBAL_OPENAI_API == "responses":
        fmt = body["text"]["format"]
    else:
        fmt = body["response_format"]
    assert fmt["type"] == "json_schema"


class Person(BaseModel):
    name: str
    status: str


async def test_multimodal_output(probe):
    # Haiku misread small numeric fields with both transports. Check exact
    # image bytes and the text labels without coupling this test to digit OCR.
    probe.agent(output_model=Person)
    image = (Path(__file__).parents[1] / "fixtures" / "test.png").read_bytes()
    data = base64.b64encode(image).decode()
    prompt = {
        "role": "user",
        "content": [
            {"type": "file", "file": "data:image/png;base64," + data},
            {
                "type": "text",
                "text": "Read the last row of the table. Copy the full name and status exactly.",
            },
        ],
    }
    output = probe.check(await probe.run(prompt))
    assert len(probe.attempts) == 1
    body = probe.attempts[0][3]
    if probe.provider == "anthropic":
        source = body["messages"][-1]["content"][0]["source"]
        assert source["media_type"] == "image/png" and source["type"] == "base64"
        sent = source["data"]
    elif TIMBAL_OPENAI_API == "responses":
        sent = body["input"][-1]["content"][0]["image_url"].split(",", 1)[1]
    else:
        sent = body["messages"][-1]["content"][0]["image_url"]["url"].split(",", 1)[1]
    assert base64.b64decode(sent, validate=True) == image
    assert Person.model_validate(output, strict=True) == Person(name="Bob Johnson", status="Inactive")


def _text(output):
    return "".join(part["text"] for part in output["content"] if part["type"] == "text").strip()


async def test_streamed_tool_call(probe):
    calls = []

    def ticket_code(ticket: int) -> str:
        """Get the current verification code for a ticket."""
        calls.append(ticket)
        return "PINE 842"

    probe.agent(tools=[ticket_code])
    events = await probe.stream("Call ticket_code exactly once for ticket 37. Reply with only the exact code.")
    output = probe.check(events[-1])
    assert calls == [37]
    assert len(probe.attempts) == 2
    assert "PINE 842" not in json.dumps(probe.attempts[0][3])
    assert "PINE 842" in json.dumps(probe.attempts[1][3])
    assert events[-1]["usage"]["ticket_code:requests"] == 1
    tool_events = [e for e in events if e["path"] == "probe.ticket_code" and e["type"] == "OUTPUT"]
    assert len(tool_events) == 1 and tool_events[0]["output"] == "PINE 842"
    parts = [e["item"] for e in events if e["type"] == "DELTA"]
    text = "".join(p.get("text") or p.get("text_delta") or "" for p in parts)
    assert text.strip() == _text(output) == "PINE 842"


@pytest.mark.skipif(os.getenv("TIMBAL_TEST_EXTENDED") != "1", reason="Opt in to extra live tool calls")
async def test_parallel_tool_calls(probe):
    ran = []
    codes = {37: "PINE842", 58: "OAK419"}

    def ticket_code(ticket: int) -> str:
        """Return the exact verification code for one ticket."""
        ran.append(ticket)
        return codes[ticket]

    probe.agent(tools=[ticket_code])
    events = await probe.stream(
        "Use ticket_code twice in parallel in the SAME turn, for tickets 37 and 58. "
        "Only after both results, reply with the two exact codes in ticket order."
    )
    output = probe.check(events[-1])
    assert sorted(ran) == [37, 58]
    assert len(probe.attempts) == 2, "Model did not batch both calls in one turn"
    assert events[-1]["usage"]["ticket_code:requests"] == 2
    assert all(code in json.dumps(probe.attempts[1][3]) for code in codes.values())
    assert _text(output).index(codes[37]) < _text(output).index(codes[58])


async def test_retry_then_live(probe):
    # Bound cost and avoid overloading a provider to elicit a rate limit.
    probe.faults = [429, 529 if probe.provider == "anthropic" else 503]
    probe.agent()
    events = await probe.stream("Reply with exactly TIMBAL OK", retries=2)
    assert _text(probe.check(events[-1])) == "TIMBAL OK"
    assert [a[1] for a in probe.attempts] == [429, 529 if probe.provider == "anthropic" else 503, 200]
    a, b, c = probe.attempts
    assert a[3] == b[3] == c[3]
    assert b[2] - a[2] >= 0.1 and c[2] - b[2] >= 0.1


async def test_cross_provider_failover(probe):
    other = "anthropic" if probe.provider == "openai" else "openai"
    if probe.via == "direct" and not os.getenv(KEYS[other]):
        pytest.skip("Both provider keys are needed")
    probe.faults = [429]
    probe.agent(model=FallbackModel(ModelEntry(probe.model, max_retries=2), ModelEntry(MODELS[other], max_retries=0)))
    output = probe.check(await probe.run("Reply with exactly TIMBAL OK"), model=MODELS[other])
    assert _text(output) == "TIMBAL OK"
    assert [a[:2] for a in probe.attempts] == [(probe.provider, 429), (other, 200)]


async def test_bad_request_never_retried(probe):
    # Force a real validation failure using an out-of-range sampling parameter.
    probe.agent(model_params={"temperature": 42.0})
    event = await probe.run("Reply OK", retries=2)
    assert event["status"]["code"] == "error" and event["error"]
    assert [a[1] for a in probe.attempts] == [400]
    assert "temperature" in str(event["error"]).lower()


async def test_interrupted_stream_never_replayed(probe):
    probe.stream_fault = "cut"
    probe.agent()
    events = await probe.stream("Reply with exactly TIMBAL OK", retries=2)
    assert probe.blocked.is_set() and probe.closed.is_set()
    assert [a[1] for a in probe.attempts] == [200]
    assert events[-1]["status"]["code"] == "error"
    assert "interrupted" in str(events[-1]["error"]).lower()


async def test_cancel_releases_live_stream(probe):
    probe.stream_fault = "pause"
    probe.agent()
    async with asyncio.timeout(45):
        async with probe.http.stream("POST", "/stream", json=probe.body("Reply with exactly TIMBAL OK", 2)) as response:
            response.raise_for_status()
            await probe.blocked.wait()
            cancel = await probe.http.post(f"/cancel/{probe.run_id}")
            assert cancel.status_code == 204
            await asyncio.wait_for(probe.closed.wait(), timeout=5)
            await response.aread()
    assert [a[1] for a in probe.attempts] == [200]
    assert (await probe.http.get("/healthcheck")).status_code == 204


@pytest.mark.parametrize("probe,via", [("timbal", "platform"), ("google", "platform")], indirect=True)
async def test_platform_chat_routing(probe):
    probe.agent()
    events = await probe.stream("Reply with exactly OK")
    assert _text(probe.check(events[-1])) == "OK"
    assert [a[:2] for a in probe.attempts] == [(probe.provider, 200)]


@dataclass
class Upstream:
    """Observe provider events before Timbal collects and bills them."""

    usage: list = field(default_factory=list)
    text: list[str] = field(default_factory=list, repr=False)
    stops: list[str] = field(default_factory=list)
    citations: int = 0
    search_results: int = 0
    reasoning_payloads: list[str] = field(default_factory=list, repr=False)

    def observe(self, event):
        if getattr(event, "object", None) == "chat.completion.chunk":
            if getattr(event, "usage", None):
                self.usage.append(event.usage)
            if event.choices:
                choice = event.choices[0]
                if getattr(choice.delta, "content", None):
                    self.text.append(choice.delta.content)
                if getattr(choice, "finish_reason", None):
                    self.stops.append(choice.finish_reason)
        elif event.type == "message_start":
            self.usage.append(event.message.usage)
        elif event.type == "message_delta":
            self.stops.append(event.delta.stop_reason)
            self.usage.append(event.usage)
        elif event.type == "content_block_start" and event.content_block.type == "tool_search_tool_result":
            self.search_results += 1
        elif event.type == "content_block_delta":
            if event.delta.type == "text_delta":
                self.text.append(event.delta.text)
            elif event.delta.type == "signature_delta":
                self.reasoning_payloads.append(event.delta.signature)
            elif event.delta.type == "citations_delta":
                self.citations += 1
        elif event.type == "response.output_item.done":
            if event.item.type == "tool_search_output":
                self.search_results += 1
            elif event.item.type == "reasoning" and getattr(event.item, "encrypted_content", None):
                self.reasoning_payloads.append(event.item.encrypted_content)
        elif event.type == "response.output_text.delta":
            self.text.append(event.delta)
        elif event.type == "response.output_text.annotation.added":
            self.citations += 1
        elif event.type in ("response.completed", "response.incomplete"):
            self.usage.append(event.response.usage)
            self.stops.append(event.response.status)


@pytest.fixture
def native_tools(probe):
    if probe.chat:
        pytest.skip("OpenAI native hosted tools and encrypted reasoning require Responses")


@pytest.fixture
def upstream(probe, monkeypatch):
    collector = MessagesCollector if probe.provider == "anthropic" else ResponseCollector
    if probe.chat:
        collector = ChatCompletionCollector
    original = collector.process
    captured = Upstream()

    def observe(self, event):
        captured.observe(event)
        return original(self, event)

    monkeypatch.setattr(collector, "process", observe)
    return captured


@pytest.mark.skipif(os.getenv("TIMBAL_TEST_EXTENDED") != "1", reason="Set TIMBAL_TEST_EXTENDED=1 for higher-cost calls")
class TestExtended:
    async def test_long_stream(self, probe, upstream, record_property):
        probe.agent(max_tokens=3072)
        started = time.monotonic()
        pieces = []

        def observe(event):
            if event["type"] == "DELTA":
                item = event["item"]
                text = item.get("text") or item.get("text_delta")
                if text:
                    if not pieces:
                        record_property("first_text_ms", round(1000 * (time.monotonic() - started)))
                    pieces.append(text)

        events = await probe.stream(
            "Print all integers from 1 through 700 inclusive in ascending order, separated by single spaces. "
            "Never abbreviate or skip any numbers. No prose, punctuation or markdown.",
            on_event=observe,
        )
        record_property("elapsed_ms", round(1000 * (time.monotonic() - started)))
        output = probe.check(events[-1])
        record_property("text_events", len(pieces))
        raw = upstream.usage[-1]
        tokens = raw.completion_tokens if probe.chat else raw.output_tokens
        record_property("output_tokens", tokens)
        assert len(probe.attempts) == 1
        stop = "end_turn" if probe.provider == "anthropic" else "completed"
        assert upstream.stops == ["stop" if probe.chat else stop]
        assert output["stop_reason"] == upstream.stops[0]
        key = "output_tokens" if probe.provider == "anthropic" else "output_text_tokens"
        assert events[-1]["usage"][f"{probe.model}:{key}"] == tokens >= 1000
        assert len(pieces) > 100
        assert "".join(pieces) == "".join(upstream.text)
        assert "".join(pieces).strip() == _text(output)
        assert _text(output).split() == [str(i) for i in range(1, 701)]

    @pytest.mark.usefixtures("native_tools")
    async def test_hosted_web_search(self, probe, upstream, record_property):
        probe.agent(tools=[WebSearch()], max_tokens=1024)
        events = await probe.stream(
            "Use the web search tool once to find the official Python documentation on docs.python.org "
            "for asyncio.TaskGroup. In one sentence, cite that source and say which version introduced it."
        )
        output = probe.check(events[-1])
        searches = events[-1]["usage"].get(f"{probe.model}:web_search_requests", 0)
        record_property("web_search_requests", searches)
        record_property("citations", upstream.citations)
        assert len(probe.attempts) == 1
        assert probe.attempts[0][3]["tools"][0]["type"].startswith("web_search")
        assert searches > 0 and upstream.citations > 0
        assert "docs.python.org" in _text(output) and "3.11" in _text(output)
        assert any(
            e["type"] == "DELTA" and e["item"].get("is_server_tool_use") and e["item"]["name"] == "web_search"
            for e in events
        )

    @pytest.mark.usefixtures("native_tools")
    async def test_hosted_tool_search(self, probe, upstream, record_property, monkeypatch):
        if probe.provider == "openai":
            monkeypatch.setitem(MODELS, "openai", "openai/gpt-5.4-mini")
        calls = []

        def warehouse_inventory(warehouse: int) -> str:
            """Look up the inventory count at a warehouse by its number."""
            calls.append(warehouse)
            return "5892"

        probe.agent(tools=[Tool(handler=warehouse_inventory, defer_loading=True)], max_tokens=1024)
        events = await probe.stream(
            "Search for a warehouse inventory tool using the tool search facility. Use the discovered "
            "tool exactly once for warehouse 37 and reply only with the inventory count as digits."
        )
        output = probe.check(events[-1])
        hosted = [e["item"]["name"] for e in events if e["type"] == "DELTA" and e["item"].get("is_server_tool_use")]
        record_property("hosted_searches", len(hosted))
        record_property("local_calls", len(calls))
        assert len(hosted) == upstream.search_results > 0
        assert all(name.startswith("tool_search") for name in hosted)
        assert calls == [37] and _text(output) == "5892"
        assert len(probe.attempts) == 2
        tools = probe.attempts[0][3]["tools"]
        assert any(t.get("defer_loading") for t in tools)
        assert any(t.get("type", "").startswith("tool_search") for t in tools)
        body = probe.attempts[1][3]
        if probe.provider == "anthropic":
            assert any(
                b["type"] == "tool_search_tool_result"
                for m in body["messages"]
                if m["role"] == "assistant"
                for b in m["content"]
            )
        else:
            assert any(b.get("type") == "tool_search_output" for b in body["input"])
            assert events[-1]["usage"][f"{probe.model}:tool_search_requests"] == len(hosted)

    @pytest.mark.usefixtures("native_tools")
    async def test_thinking_replay(self, probe, upstream, record_property, monkeypatch):
        if probe.provider == "anthropic":
            params = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
        else:
            monkeypatch.setitem(MODELS, "openai", "openai/gpt-5.4-mini")
            params = {"reasoning": {"effort": "medium"}}
        calls = []

        def units_per_box(product: int) -> int:
            """Look up how many units fit in a box for the given product number."""
            calls.append(product)
            return 17

        probe.agent(tools=[units_per_box], model_params=params, max_tokens=2048)
        events = await probe.stream(
            "Use units_per_box once for product 37. We have 8 full boxes and 6 loose units. "
            "After shipping 53 units, how many units remain? Reply with only the final integer."
        )
        output = probe.check(events[-1])
        assert calls == [37] and len(probe.attempts) == 2
        assert re.search(r"\b89\b\D*$", _text(output))
        first, second = (attempt[3] for attempt in probe.attempts)
        assert all(first[k] == v for k, v in params.items())
        if probe.provider == "anthropic":
            replayed = [
                block["signature"]
                for m in second["messages"]
                if m["role"] == "assistant"
                for block in m["content"]
                if block["type"] == "thinking" and block.get("signature")
            ]
        else:
            assert first["store"] is False and "reasoning.encrypted_content" in first["include"]
            reasoning = sum(u.output_tokens_details.reasoning_tokens for u in upstream.usage)
            record_property("reasoning_tokens", reasoning)
            assert reasoning > 0
            replayed = [
                item["encrypted_content"]
                for item in second["input"]
                if item.get("type") == "reasoning" and item.get("id") and item.get("encrypted_content")
            ]
        record_property("replayed_blocks", len(replayed))
        # Keep opaque payloads out of pytest's assertion diagnostics.
        if not replayed or replayed != upstream.reasoning_payloads[: len(replayed)]:
            pytest.fail("The tool follow-up did not replay the original provider reasoning payload")
        assert any(e["type"] == "DELTA" and e["item"]["type"] == "thinking" for e in events)

    async def test_prompt_cache(self, probe, upstream, record_property, monkeypatch):
        if probe.provider == "openai":
            monkeypatch.setitem(MODELS, "openai", "openai/gpt-5.4-mini")
        nonce = uuid4().hex
        prefix = f"Batch {nonce}. Reference catalog of fictional products.\n" + "\n".join(
            f"Item {i:04d} belongs on shelf {i % 7} of aisle {i % 11}." for i in range(400)
        )
        anthropic = probe.provider == "anthropic"
        params = {} if anthropic else {"prompt_cache_key": nonce}
        for index in range(4):
            probe.run_id = uuid4().hex
            upstream.usage.clear()
            system = SystemPrompt(static=prefix, dynamic=f"Request number {index}. Reply with only the requested code.")
            probe.agent(system_prompt=system, model_params=params, max_tokens=64)
            event = await probe.run(f"Reply with only the code BIRCH{index}.")
            assert _text(probe.check(event)) == f"BIRCH{index}"
            assert len(probe.attempts) == index + 1
            body = probe.attempts[-1][3]
            usage = event["usage"]
            raw = upstream.usage[0]
            if anthropic:
                assert body["system"][0]["text"] == prefix
                assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
                read = raw.cache_read_input_tokens
                written = raw.cache_creation_input_tokens
                assert usage.get(f"{probe.model}:cache_read_input_tokens", 0) == read
                assert usage.get(f"{probe.model}:ephemeral_5m_input_tokens", 0) == written
                assert usage.get(f"{probe.model}:input_tokens", 0) == raw.input_tokens
                if index == 0:
                    record_property("written_tokens", written)
                    assert written >= 4096
            else:
                assert body["prompt_cache_key"] == nonce
                if probe.chat:
                    assert body["messages"][0]["content"].startswith(prefix)
                    total, read = raw.prompt_tokens, raw.prompt_tokens_details.cached_tokens
                else:
                    assert body["instructions"].startswith(prefix)
                    total, read = raw.input_tokens, raw.input_tokens_details.cached_tokens
                record_property(f"input_tokens_{index}", total)
                assert usage.get(f"{probe.model}:input_cached_tokens", 0) == read
                assert usage.get(f"{probe.model}:input_text_tokens", 0) + read == total
            record_property(f"read_tokens_{index}", read)
            if index == 0:
                assert read == 0
            elif read >= 4096:
                return
            if index < 3:
                await asyncio.sleep(1)
        pytest.fail("No provider-reported cache hit for the repeated prefix in four attempts")

    async def test_resume_at_token_limit(self, probe, upstream, record_property):
        # Drop the downstream connection mid-answer. The original job must keep
        # running up to its token limit, even with no subscribers.
        probe.agent(max_tokens=256)
        body = probe.body("List every integer from 1 through 700 in order, separated by spaces. No prose or omissions.")
        events = []
        cursor = 0
        async with aconnect_sse(probe.http, "POST", "/stream", json=body) as stream:
            stream.response.raise_for_status()
            async for message in stream.aiter_sse():
                assert int(message.id) == cursor + 1
                cursor += 1
                events.append(message.json())
                if cursor == 12:
                    break
        assert cursor == 12 and any(e["type"] == "DELTA" for e in events)
        assert (await probe.http.get("/healthcheck")).status_code == 204
        async with asyncio.timeout(45):
            while True:
                response = await probe.http.get(
                    f"/runs/{probe.run_id}/events", params={"after": cursor, "limit": 16, "wait_ms": 1000}
                )
                response.raise_for_status()
                page = response.json()
                assert page["run_id"] == probe.run_id and not page["expired"]
                for row in page["events"]:
                    cursor += 1
                    assert row["seq"] == cursor
                    events.append(row["data"])
                assert page["next_cursor"] == cursor
                if page["done"]:
                    break
        record_property("resumed_events", cursor - 12)
        output = probe.check(events[-1])
        assert all(e["run_id"] == probe.run_id for e in events)
        assert len(probe.attempts) == 1
        stop = "max_tokens" if probe.provider == "anthropic" else "length"
        if probe.provider == "openai" and not probe.chat:
            assert upstream.stops == ["incomplete"]
            assert output["stop_reason"] == "max_output_tokens"
        else:
            assert upstream.stops == [stop] and output["stop_reason"] == stop
        parts = [e["item"] for e in events if e["type"] == "DELTA"]
        text = "".join(p.get("text") or p.get("text_delta") or "" for p in parts)
        assert text == "".join(upstream.text)
        assert text.strip() == _text(output)
