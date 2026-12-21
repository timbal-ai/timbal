"""Platform trace downloads negotiate independently of gzip on uploads."""

import gzip
import json

import httpx
import pytest
from timbal.state.config import PlatformConfig
from timbal.state.context import RunContext
from timbal.state.tracing.providers.platform import PlatformTracingProvider


@pytest.mark.parametrize("encoding", ["identity", "gzip", "zstd"])
async def test_compressed_full_and_resume_trace_reads(monkeypatch, encoding):
    if encoding == "zstd":
        zstandard = pytest.importorskip("zstandard")

    config = PlatformConfig(
        host="compression.test",
        auth={"type": "bearer", "token": "test"},
        subject={"org_id": "1", "app_id": "2"},
    )
    provider = PlatformTracingProvider
    monkeypatch.setattr(provider, "_caps", {})
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "0")
    context = RunContext(platform_config=config, parent_id="previous", tracing_provider=provider.configured())
    memory = [{"role": "user", "content": [{"type": "text", "text": "¿Qué tal? " * 2048}]}]
    root = {"call_id": "root", "parent_call_id": None, "path": "agent", "t0": 0, "memory": memory}
    tool = {"call_id": "child", "parent_call_id": "root", "path": "agent.tool", "t0": 1}
    projections = []

    async def respond(_self, request):
        assert request.method == "GET"
        projection = request.url.params.get("select")
        projections.append(projection)
        spans = [root] if projection == "resume" else [root, tool]
        body = json.dumps({"trace": spans, "parent_idempotency_key": "parent"}, ensure_ascii=False).encode()
        headers = {"x-timbal-select": "resume", "content-type": "application/json"}
        if encoding != "identity":
            assert encoding in request.headers["accept-encoding"]
            headers["content-encoding"] = encoding
            body = gzip.compress(body) if encoding == "gzip" else zstandard.ZstdCompressor().compress(body)
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    try:
        for read, expected in [(provider.get_strict, 2), (provider.get, 1), (provider.get_strict, 2)]:
            trace = await read(context)
            assert trace is not None and trace.parent_id == "parent"
            assert len(trace.data) == expected
            assert trace["root"].memory == memory
        assert projections == [None, "resume", None]
    finally:
        await provider.flush()
