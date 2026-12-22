"""Lossless history sharing must be transparent to ordinary platform clients and storage."""

import gzip
import json
import random
import sys
import threading
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from timbal.errors import PlatformError
from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig, PlatformSubject
from timbal.state.context import RunContext
from timbal.state.tracing.providers._history import HistorySnapshot, snapshot
from timbal.state.tracing.providers.platform import PlatformTracingProvider as Provider
from timbal.state.tracing.providers.platform import _encode


def payload():
    memory = [
        {"role": "user", "content": [{"text": 'π 🧪 "quotes" \\ \u0000' * 1024}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "dup", "input": {"a": 1, "b": 2}}]},
        {"role": "tool", "content": [{"type": "tool_result", "id": "dup", "content": [{"text": "answer"}]}]},
        {"role": "user", "content": [{"text": "continue"}]},
    ]
    root = dict(call_id="r", parent_call_id=None, path="agent", t0=0, memory=memory)
    spans = [root]
    for i, count in enumerate([3, 1, 3, 4]):
        data = {"model": "test/model", "messages": memory[:count], "system_prompt": "instructions"}
        spans.append(dict(call_id=str(i), parent_call_id="r", path="agent.llm", t0=i, input=data))
    return dict(parent_id="parent", trace=spans, rev="rev")


def test_mixed_shared_and_detached_inputs_are_byte_exact():
    rng = random.Random(53)
    values = [None, False, 1, -0.0, {}, [], "雪", '"__timbal_history_prefix__"', "\n", "__timbal_history_prefix__"]
    for _ in range(1000):
        memory = [dict(role="user", content=rng.choices(values, k=3)) for _ in range(rng.randint(1, 24))]
        root = dict(call_id="r", parent_call_id=None, memory=memory)
        trace = [root]
        for i in range(rng.randint(1, 10)):
            messages = memory[: rng.randint(0, len(memory))]
            if i % 3 == 2:
                messages = deepcopy(messages)
                messages.append(dict(role="assistant", content=rng.choice(values)))
            trace.append(
                dict(call_id=str(i), parent_call_id="r", input=dict(messages=messages, other=rng.choice(values)))
            )
        p = dict(parent_id=None, trace=trace)
        expected = _encode(p)
        packed = snapshot(p, _encode)
        assert _encode(p) == expected
        if packed is not None:
            assert packed.wire_size == len(expected)
            assert packed.expand() == expected
            assert _encode(packed.decode()) == expected


def test_out_of_order_repeated_prefixes_are_byte_exact_and_frozen():
    p = payload()
    expected = _encode(p)
    result = snapshot(p, _encode)
    assert result is not None and len(result) < len(expected) // 3
    assert _encode(p) == expected
    p["trace"][0]["memory"][1]["content"].clear()
    p["trace"][1]["input"]["messages"].clear()
    p["trace"][0]["memory"].append({"role": "assistant"})
    assert result.expand() == expected
    assert _encode(result.decode()) == expected


@pytest.mark.parametrize(
    "change", ["redaction", "compaction", "reordered_keys", "bool", "signed_zero", "attachment", "steering"]
)
def test_detached_or_changed_model_input_keeps_its_own_bytes(change):
    p = payload()
    memory = p["trace"][0]["memory"]
    span = p["trace"][1]
    messages = span["input"]["messages"] = deepcopy(span["input"]["messages"])
    args = messages[1]["content"][0]["input"]
    if change == "redaction":
        memory[0]["content"] = [{"text": "scrubbed"}]
    elif change == "compaction":
        memory[:2] = [{"role": "assistant", "content": [{"text": "summary"}]}]
    elif change == "reordered_keys":
        messages[1]["content"][0]["input"] = {"b": 2, "a": 1}
    elif change == "bool":
        args["a"] = True
    elif change == "signed_zero":
        args["a"] = -0.0
        memory[1]["content"][0]["input"]["a"] = 0.0
    elif change == "attachment":
        messages[0]["content"] = [{"type": "file", "url": "blob://test"}]
    else:
        messages.append({"role": "user", "content": [{"text": "new instructions"}]})
    expected = _encode(p)
    result = snapshot(p, _encode)
    assert (result.expand() if result else _encode(p)) == expected


@pytest.mark.parametrize("kind", ["empty", "no_memory", "child_first", "other_agent", "independent", "literal", "key"])
def test_ambiguous_or_unshared_shapes_fall_back_to_normal_encoding(kind):
    p = payload()
    spans = p["trace"]
    if kind == "empty":
        spans.clear()
    elif kind == "no_memory":
        spans[0].pop("memory")
    elif kind == "child_first":
        spans.reverse()
    elif kind == "other_agent":
        for span in spans[1:]:
            span["parent_call_id"] = "subagent"
    elif kind == "independent":
        for span in spans[1:]:
            span["input"]["messages"] = deepcopy(span["input"]["messages"])
    elif kind == "literal":
        spans[1]["input"]["system_prompt"] = "__timbal_history_prefix__"
    else:
        spans[0]["__timbal_history_prefix__"] = True
    before = _encode(p)
    assert snapshot(p, _encode) is None
    assert _encode(p) == before


def test_marker_inside_memory_is_data_and_invalid_numbers_are_still_rejected():
    p = payload()
    p["trace"][0]["memory"][1]["text"] = "__timbal_history_prefix__"
    assert snapshot(p, _encode).expand() == _encode(p)
    p["trace"][0]["memory"][1]["text"] = float("nan")
    with pytest.raises(ValueError):
        snapshot(p, _encode)


@pytest.fixture
def provider(monkeypatch):
    cfg = PlatformConfig(
        host="history.test",
        auth=PlatformAuth(type=PlatformAuthType.BEARER, token="fixture"),
        subject=PlatformSubject(org_id="1", app_id="2"),
    )
    monkeypatch.delenv("TIMBAL_TRACE_GZIP", raising=False)
    monkeypatch.delenv("TIMBAL_TRACE_DELTAS", raising=False)
    monkeypatch.delenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", raising=False)
    monkeypatch.delenv("TIMBAL_TRACE_CACHE_TTL_SECS", raising=False)
    Provider._recent.clear()
    Provider._caps.clear()
    yield Provider.configured(platform_config=cfg, deduplicate_history=True)
    Provider._recent.clear()
    Provider._caps.clear()


def context(provider):
    ctx = RunContext(tracing_provider=provider)
    for record in payload()["trace"]:
        ctx._trace[record["call_id"]] = record
        # A live agent shares serialized message dictionaries with the model's frozen input.
        ctx._trace[record["call_id"]]._input_dump = record.get("input")
    ctx._trace["r"]._memory_dump = ctx._trace["r"].memory
    return ctx


def accepted(headers):
    return SimpleNamespace(
        headers={"accept-encoding": "gzip, zstd", "x-timbal-snapshot": headers["X-Timbal-Snapshot"]},
        raise_for_status=lambda: None,
    )


async def test_real_wire_format_and_independent_local_reads(provider):
    zstd = pytest.importorskip("zstandard")
    ctx = context(provider)
    expected = _encode(dict(parent_id=None, trace=ctx._trace.model_dump()))
    encodings = []

    async def request(headers, content, **_kwargs):
        encoding = headers.get("Content-Encoding")
        encodings.append(encoding)
        assert (zstd.ZstdDecompressor().decompress(content) if encoding else content) == expected
        return accepted(headers)

    with patch("timbal.platform.utils._request", request):
        await provider._store(ctx)
        await provider._store(ctx)
        key = provider._target(ctx)[2]
        assert isinstance(Provider._recent[key][1], HistorySnapshot)
        reader = RunContext(tracing_provider=provider, parent_id=ctx.id)
        first = await provider.get_strict(reader)
        first["r"].memory.clear()
        first["0"].input["messages"][0]["content"].clear()
        assert first["1"].input["messages"][0]["content"]
        second = await provider.get_strict(reader)
        assert second["r"].memory == ctx._trace["r"].memory
        assert second["0"].input == ctx._trace["0"].input
    assert encodings == [None, "zstd"]


@pytest.mark.parametrize("mode", ["no_extra", "rejected", "gzip_only", "disabled", "opt_out", "not_accepted"])
async def test_negotiation_and_fallback(provider, mode, monkeypatch):
    if mode == "no_extra":
        monkeypatch.setitem(sys.modules, "zstandard", None)
    if mode == "rejected":
        pytest.importorskip("zstandard")
    if mode == "disabled":
        provider = provider.configured(compress=False)
    if mode == "opt_out":
        provider = provider.configured(deduplicate_history=False)
    ctx = context(provider)
    caps = provider._host_caps("history.test")
    ad = {"gzip_only": "gzip", "not_accepted": "gzip, zstd;q=0"}.get(mode, "gzip, zstd")
    caps.learn({"accept-encoding": ad})
    expected = json.loads(_encode(dict(parent_id=None, trace=ctx._trace.model_dump())))
    sent = []

    async def request(headers, content, **_kwargs):
        encoding = headers.get("Content-Encoding")
        sent.append(encoding)
        if encoding == "zstd":
            raise PlatformError("unsupported", status_code=415)
        assert json.loads(gzip.decompress(content) if encoding else content) == expected
        res = accepted(headers)
        res.headers["accept-encoding"] = ad
        return res

    with patch("timbal.platform.utils._request", request):
        await provider._store(ctx)
        await provider._store(ctx)
    assert sent == ({"rejected": ["zstd", "gzip", "gzip"], "disabled": [None, None]}.get(mode, ["gzip", "gzip"]))
    assert caps.zstd_rejected == (mode == "rejected")
    assert not caps.gzip_rejected and not caps.delta_rejected


def test_compact_history_encoding_matches_the_wire_bytes():
    from timbal.utils.serialization import compact_json_bytes

    text = "".join(map(chr, range(256))) + "\u2028\u2029雪🎵"
    data = [None, False, True, 0, -(2**63 - 1), 2**63 - 1, {text: [text * 64, {}, []]}]
    expected = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    assert compact_json_bytes(data) == _encode(data) == expected


def test_history_encoding_preserves_the_standard_encoder_fallbacks():
    from timbal.utils.serialization import compact_json_bytes

    for value in (1e-7, -0.0, 2**90, {1: "int key"}, (1, 2)):
        data = [{"messages": [value]}]
        assert compact_json_bytes(data) is None
        assert _encode(data) == json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    cycle = []
    cycle.append(cycle)
    for data in ([float("nan")], [float("-inf")], ["\ud800"], cycle):
        assert compact_json_bytes(data) is None
        with pytest.raises(ValueError):
            _encode(data)


def test_cache_decode_restores_independent_nested_prefixes_without_expanding():
    p = payload()
    p["trace"][0]["memory"][1]["content"][0]["input"]["nested"] = [{"negative": -0.0, "integer": 2**80}]
    packed = snapshot(p, _encode)
    assert packed is not None
    expected = _encode(p)
    with patch.object(HistorySnapshot, "expand", side_effect=AssertionError("reparsed repeated messages")):
        decoded = packed.decode()
        assert _encode(decoded) == expected
        root, first, shorter, repeated, full = decoded["trace"]
        first["input"]["messages"][1]["content"][0]["input"]["nested"][0].clear()
        shorter["input"]["messages"][0]["content"].clear()
        root["memory"][1]["content"].clear()
        assert repeated["input"]["messages"][1]["content"][0]["input"]["nested"][0]["integer"] == 2**80
        assert full["input"]["messages"][0]["content"]
        assert _encode(packed.decode()) == expected


def test_cache_decode_can_fall_back_to_the_complete_json():
    p = payload()
    packed = snapshot(p, _encode)
    assert packed is not None
    with patch("timbal.state.tracing.providers._history._copy_json", side_effect=RecursionError):
        assert _encode(packed.decode()) == _encode(p)
    p["trace"][0]["memory"][0]["content"] = ["tiny"]
    with patch("timbal.state.tracing.providers._history._copy_json", side_effect=AssertionError("small history")):
        assert _encode(snapshot(p, _encode).decode()) == _encode(p)


@pytest.mark.parametrize("codec", ["gzip", "zstd"])
async def test_large_shared_body_expands_in_the_compression_thread(provider, monkeypatch, codec):
    from timbal.state.tracing.providers.platform import _GZIP_INLINE_MAX

    decompress = gzip.decompress if codec == "gzip" else pytest.importorskip("zstandard").ZstdDecompressor().decompress
    ctx = context(provider)
    ctx._trace["r"].memory[0]["content"][0]["text"] = "x" * 100_000
    expected = _encode(dict(parent_id=None, trace=ctx._trace.model_dump()))
    main_thread = threading.get_ident()
    threads = []
    expand = HistorySnapshot.expand

    def observe(body):
        assert len(body) < _GZIP_INLINE_MAX < body.wire_size == len(expected)
        threads.append(threading.get_ident())
        return expand(body)

    async def request(headers, content, **_kwargs):
        assert headers["Content-Encoding"] == codec
        assert decompress(content) == expected
        return accepted(headers)

    monkeypatch.setattr(HistorySnapshot, "expand", observe)
    provider._host_caps("history.test").learn({"accept-encoding": codec})
    with patch("timbal.platform.utils._request", request):
        await provider._store(ctx)
    assert len(threads) == 1 and threads[0] != main_thread
