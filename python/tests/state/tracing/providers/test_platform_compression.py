"""Platform trace downloads and uploads negotiate compression independently."""

import gzip
import json
import sys
from collections import OrderedDict

import httpx
import pytest
from timbal.errors import PlatformError
from timbal.state.config import PlatformConfig
from timbal.state.context import RunContext
from timbal.state.tracing.providers.platform import PlatformTracingProvider


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("negotiated", ["zstd", "zstd"]),
        ("missing", ["gzip", "gzip"]),
        ("rejected", ["zstd", "gzip", "gzip"]),
        ("disabled", [None, None]),
        ("forced", ["gzip", "gzip"]),
        ("env", ["gzip", "gzip"]),
        ("not_accepted", ["gzip", "gzip"]),
    ],
)
async def test_upload_negotiation_and_fallback(mode, expected, monkeypatch):
    if "zstd" in expected:
        zstd = pytest.importorskip("zstandard")
    if mode == "missing":
        monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.delenv("TIMBAL_TRACE_GZIP", raising=False)
    if mode == "env":
        monkeypatch.setenv("TIMBAL_TRACE_GZIP", "1")
    config = PlatformConfig(
        host="compression.test",
        auth={"type": "bearer", "token": "test"},
        subject={"org_id": "1", "app_id": "2"},
    )
    provider = PlatformTracingProvider.configured(
        platform_config=config, compress={"forced": True, "disabled": False}.get(mode)
    )
    monkeypatch.setattr(PlatformTracingProvider, "_caps", {})
    monkeypatch.setattr(PlatformTracingProvider, "_recent", OrderedDict())
    if mode != "disabled":
        # The compressed snapshot fits here, while the original JSON does not.
        monkeypatch.setattr(PlatformTracingProvider, "_recent_max_bytes", 1024)
    caps = provider._host_caps(config.host)
    accepted = "gzip, zstd;q=0" if mode == "not_accepted" else "gzip, zstd"
    caps.learn({"accept-encoding": accepted})
    context = RunContext(platform_config=config, tracing_provider=provider)
    context._trace["root"] = {
        "call_id": "root",
        "parent_call_id": None,
        "path": "agent",
        "t0": 0,
        "input": {"text": "é" * 150000},
    }
    original = context._trace.model_dump()
    encodings = []

    async def request(headers, content, **_kwargs):
        encoding = headers.get("Content-Encoding")
        encodings.append(encoding)
        if encoding == "zstd":
            if mode == "rejected":
                raise PlatformError("unsupported", status_code=415)
            content = zstd.ZstdDecompressor().decompress(content)
        elif encoding == "gzip":
            content = gzip.decompress(content)
        assert json.loads(content)["trace"] == original
        return httpx.Response(
            204,
            request=httpx.Request("PATCH", "https://compression.test"),
            headers={"accept-encoding": accepted, "x-timbal-snapshot": headers["X-Timbal-Snapshot"]},
        )

    monkeypatch.setattr("timbal.platform.utils._request", request)
    await provider._store(context)
    await provider._store(context)
    assert encodings == expected
    assert caps.zstd_rejected == (mode == "rejected")
    assert not caps.gzip_rejected and not caps.delta_rejected
    _, _, key = provider._target(context)
    first = provider._recall(key)
    assert first.model_dump() == original
    first["root"].input["text"] = "changed"
    assert provider._recall(key).model_dump() == original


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
