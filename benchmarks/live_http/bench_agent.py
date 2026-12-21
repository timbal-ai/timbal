"""Runnable loaded by the real Timbal CLI, once per benchmark process."""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from timbal import Agent

if target := os.getenv("BENCH_TARGET"):
    from importlib.util import find_spec

    import timbal

    root = Path(target)
    if not Path(timbal.__file__).is_relative_to(root) or any(
        (find_spec(name) is not None) != (root / name).is_dir() for name in ("openai", "anthropic")
    ):
        raise RuntimeError("Unexpected server import path")

if os.getenv("BENCH_REPLAY"):
    import httpx

    wire = Path("response.sse").read_bytes()

    async def replay_response(_transport, request):
        expected = "/v1/messages" if os.environ["BENCH_MODEL"].startswith("anthropic/") else "/v1/responses"
        if request.url.path != expected:
            raise RuntimeError("Unexpected provider endpoint")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(wire))

    httpx.AsyncHTTPTransport.handle_async_request = replay_response

model = os.environ["BENCH_MODEL"]


def lookup_ticket() -> str:
    """Return the verification code for the test ticket."""
    return "PINE 842"


def warm_openai_decoder(name):
    """Trigger the SDK's lazy Pydantic builds using only an in-memory stream."""
    import httpx
    from openai import OpenAI

    data = (
        'data: {"type":"response.created","response":{"id":"r","output":[]}}\n\n'
        'data: {"type":"response.output_item.added","item":{"type":"message","content":[]}}\n\n'
        'data: {"type":"response.content_part.added","part":{"type":"output_text","text":""}}\n\n'
    )

    def replay(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=data)

    transport = httpx.MockTransport(replay)
    with OpenAI(api_key="offline", http_client=httpx.Client(transport=transport, trust_env=False)) as sdk:
        with sdk.responses.create(model=name, input="ok", stream=True) as stream:
            list(stream)


tools = [lookup_ticket] if os.getenv("BENCH_TOOL") else []
if model == "offline":
    from timbal.core.test_model import TestModel

    model = TestModel(responses=["TIMBAL OK"])
    if url := os.getenv("BENCH_MCP_URL"):
        from timbal.core import MCPServer
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        tools = [MCPServer(transport="http", url=url)]
        model = TestModel(
            responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="call_1", name="lookup_ticket", input={"text": "PINE 842"})],
                    stop_reason="tool_use",
                ),
                "PINE 842",
            ]
        )
elif os.environ.get("BENCH_PRELOAD"):
    from timbal.core.llm import _PROVIDERS, _resolve_client

    provider = model.split("/")[0]
    start = time.perf_counter()
    # Resolve the same cached client as the router, including the lazy API resource.
    # No provider request, TLS connection or credential check until the first prompt.
    client, _ = _resolve_client(provider, _PROVIDERS[provider], None, None, SimpleNamespace(platform_config=None))
    resource = client.responses if provider == "openai" else client.messages
    if os.environ["BENCH_PRELOAD"] == "decoder":
        warm_openai_decoder(model.split("/", 1)[1])
    elapsed = time.perf_counter() - start
    Path("preload_ms").write_text(str(elapsed * 1000))

agent = Agent(
    name="probe",
    model=model,
    max_tokens=96,
    max_iter=2,
    on_max_iter="error",
    tools=tools,
)
Path("loaded").write_text(",".join(name for name in ("openai", "anthropic") if name in sys.modules))
