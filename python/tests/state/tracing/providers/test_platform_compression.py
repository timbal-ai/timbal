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
from timbal.state.tracing.providers.platform import DELTA_MEDIA_TYPE, PlatformTracingProvider, _encode
from timbal.utils.serialization import compact_json_bytes


def test_model_timing_fields_keep_the_exact_snapshot_bytes(monkeypatch):
    payload = {
        "parent_id": None,
        "trace": [{"metadata": {"ttft": 0.125, "tps": 17.25}, "input": {"timeout": 300.0, "text": "東京\n"}}],
    }
    expected = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    # Provider requests and SQLite keep the existing policy for floats.
    assert compact_json_bytes(payload) is None
    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", lambda *_args, **_kwargs: pytest.fail("unexpected slow path"))
        actual = _encode(payload)
    assert actual == expected


@pytest.mark.parametrize("value", [-0.0, 1e-5, 1e-7, 1e17, 5e-324, 2**80, (1, 2)])
def test_trace_encoding_keeps_stdlib_formatting(value):
    payload = {"spans": [{"span": {"output": value}}]}
    assert _encode(payload) == json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def test_float_checks_are_bounded_across_the_whole_snapshot():
    payload = {"trace": [{"input": [0.25, 0.5]}, {"output": [0.75]}]}
    assert compact_json_bytes(payload, max_floats=2) is None
    assert compact_json_bytes(payload, max_floats=3) == _encode(payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_trace_encoder_rejects_nonfinite_values(value):
    with pytest.raises(ValueError):
        _encode({"trace": [{"input": value}]})


@pytest.mark.parametrize("deltas", [False, True])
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
async def test_upload_negotiation_and_fallback(mode, expected, deltas, monkeypatch):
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
        platform_config=config, compress={"forced": True, "disabled": False}.get(mode), deltas=deltas
    )
    monkeypatch.setattr(PlatformTracingProvider, "_caps", {})
    monkeypatch.setattr(PlatformTracingProvider, "_recent", OrderedDict())
    monkeypatch.setattr(PlatformTracingProvider, "_delta_runs", OrderedDict())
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
        "t1": 1,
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
        assert headers["Content-Type"] == (DELTA_MEDIA_TYPE if deltas else "application/json")
        payload = json.loads(content)
        assert ([payload["root"]] if deltas else payload["trace"]) == original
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
    assert provider._recent[key][2] == expected[-1]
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
