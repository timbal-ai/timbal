"""PlatformTracingProvider reads back what this process just stored, without the network."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs
from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig, PlatformSubject
from timbal.state.context import RunContext
from timbal.state.tracing.providers.platform import PlatformTracingProvider, _next_snapshot, _parse_cache_limits
from timbal.state.tracing.trace import Trace

CONFIG = PlatformConfig(
    host="api.example.test",
    auth=PlatformAuth(type=PlatformAuthType.BEARER, token="t2_test"),
    subject=PlatformSubject(org_id="1", app_id="2"),
)
Provider = PlatformTracingProvider.configured(platform_config=CONFIG)

RECORD = {
    "call_id": "c1",
    "parent_call_id": None,
    "path": "voice_agent",
    "t0": 0,
    "memory": [{"role": "user", "content": [{"type": "text", "text": "hola"}]}],
}


def _body(**extra) -> bytes:
    return json.dumps({"parent_id": None, "trace": [{**RECORD, **extra}]}).encode()


def _ok(json_body=None):
    res = MagicMock()
    res.raise_for_status = MagicMock()
    res.json = MagicMock(return_value=json_body or {})
    return res


def _context(run_id: str | None = None, parent_id: str | None = None, config: PlatformConfig = CONFIG) -> RunContext:
    ctx = RunContext(tracing_provider=Provider)
    if run_id is not None:
        object.__setattr__(ctx, "id", run_id)
    object.__setattr__(ctx, "parent_id", parent_id)
    ctx.platform_config = config
    return ctx


@pytest.fixture(autouse=True)
def _default_settings(monkeypatch):
    monkeypatch.delenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", raising=False)
    monkeypatch.delenv("TIMBAL_TRACE_CACHE_TTL_SECS", raising=False)
    _parse_cache_limits.cache_clear()


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("timbal.state.tracing.providers.platform.time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def _remember(key: str, body: bytes) -> None:
    Provider._remember(key, _next_snapshot(), body)


@pytest.mark.parametrize("depth", [0, 250])
def test_cached_trace_preserves_json_values_and_deep_tool_inputs(depth):
    value = {"text": "東京 🚀", "id": 2**100, "temperature": 0.12345678901234568}
    for _ in range(depth):
        value = [value]
    _remember("tool", _body(input=value))
    assert Provider._recall("tool")["c1"].input == value


async def test_cached_reads_yield_and_recheck_the_snapshot_after_waiting():
    from timbal.platform._http_session import platform_http_session

    gate = asyncio.Semaphore(1)
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(output="first"))
    async with platform_http_session(share_trace_pool=True, cache_reads=gate):
        readers = [asyncio.create_task(Provider.get(_context(parent_id="parent"))) for _ in range(3)]
        await asyncio.sleep(0)
        # Keep the scope active until the last reader is admitted.
        assert [task.done() for task in readers] == [True, False, False]
        readers[1].cancel()
        _remember(key, _body(output="updated"))
        first, cancelled, last = await asyncio.wait_for(asyncio.gather(*readers, return_exceptions=True), 2)
    assert first["c1"].output == "first"
    assert isinstance(cancelled, asyncio.CancelledError)
    assert last["c1"].output == "updated"
    assert not gate.locked()


async def test_cache_limit_survives_idle_socket_cleanup():
    from timbal.platform._http_session import platform_http_session
    from timbal.server.jobs import JobStore
    from timbal.state.tracing.providers import platform

    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(output="local"))
    async with platform_http_session(share_trace_pool=True):
        with platform._pooled():
            pass
    await platform.close_idle_trace_pool(0)

    async def work():
        yield (await Provider.get(_context(parent_id="parent")))["c1"].output

    store = JobStore(share_trace_pool=True)
    jobs = [store.create_job(work, {})[1] for _ in range(25)]
    await asyncio.sleep(0)
    assert sum(job.done for job in jobs) == 24
    await asyncio.gather(*(job.task for job in jobs))
    assert all(job.events == [(1, "local")] for job in jobs)


async def test_only_the_immediate_history_read_can_reuse_a_session_decode():
    from timbal.platform._http_session import platform_http_session
    from timbal.state.tracing.providers import platform

    gate = asyncio.Semaphore(1)
    ctx = _context(parent_id="parent")
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(status={"code": "success"}, output={"value": 1}))
    async with platform_http_session(share_trace_pool=True, cache_reads=gate):
        with (
            patch.object(platform, "from_json", wraps=platform.from_json) as decode,
            patch.object(gate, "acquire", wraps=gate.acquire) as acquire,
        ):
            assert await ctx.get_session() == {}
            history = await ctx._get_parent_trace()
            # A second queue wait would hold the whole parsed trace behind other conversations.
            assert decode.call_count == acquire.await_count == 1
            history["c1"].output["value"] = 2
            assert (await ctx._get_parent_trace())["c1"].output == {"value": 1}
            assert decode.call_count == acquire.await_count == 2


@pytest.mark.parametrize("change", ["new_save", "new_token", "expired", "next_tick"])
async def test_session_handoff_rechecks_the_current_snapshot(change, clock):
    from timbal.state.tracing.providers import platform

    ctx = _context(parent_id="parent")
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(status={"code": "success"}, output="old"))
    await ctx.get_session()
    if change == "new_save":
        _remember(key, _body(output="new"))
    elif change == "new_token":
        ctx.platform_config = CONFIG.model_copy(
            update={"auth": PlatformAuth(type=PlatformAuthType.BEARER, token="other")}
        )
    elif change == "expired":
        clock[0] += PlatformTracingProvider._recent_ttl_s
    else:
        await asyncio.sleep(0)
    reply = _ok({"trace": [{**RECORD, "output": "remote"}]})
    with (
        patch("timbal.platform.utils._request", AsyncMock(return_value=reply)) as request,
        patch.object(platform, "from_json", wraps=platform.from_json) as decode,
    ):
        trace = await ctx._get_parent_trace()
    assert trace["c1"].output == {"new_save": "new", "next_tick": "old"}.get(change, "remote")
    assert request.await_count == int(change in ("new_token", "expired"))
    assert decode.call_count == int(change in ("new_save", "next_tick"))


async def test_reader_change_after_session_still_receives_the_context():
    ctx = _context(parent_id="parent")
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(status={"code": "success"}, output="old"))
    await ctx.get_session()
    updated = Trace([{**RECORD, "output": "custom"}])
    with patch.object(Provider, "get", AsyncMock(return_value=updated)) as get:
        assert await ctx._get_parent_trace() is updated
        get.assert_awaited_once_with(ctx)


async def test_mutable_session_values_are_private_even_before_the_next_tick():
    ctx = _context(parent_id="parent")
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(status={"code": "success"}, session={"items": [1]}))
    session = await ctx.get_session()
    session["items"].append(2)
    assert (await ctx._get_parent_trace())["c1"].session == {"items": [1]}


@pytest.mark.parametrize(
    "fields",
    [
        {"status": {"code": "cancelled"}},
        {"status": {"code": "success"}, "usage": {"suspends:required": 1}},
    ],
)
async def test_paused_or_cancelled_parents_are_read_independently(fields):
    from timbal.state.tracing.providers import platform

    ctx = _context(parent_id="parent")
    key = Provider._recent_key(CONFIG, Provider._run_path(CONFIG, "parent"))
    _remember(key, _body(**fields))
    with patch.object(platform, "from_json", wraps=platform.from_json) as decode:
        await ctx.get_session()
        assert await ctx._get_parent_trace() is not None
    assert decode.call_count == 2


async def test_custom_reader_sees_both_lookups():
    ctx = _context(parent_id="parent")
    session = Trace([{**RECORD, "status": {"code": "success"}}])
    history = Trace([{**RECORD, "output": "custom"}])
    with patch.object(Provider, "get", AsyncMock(side_effect=[session, history])) as get:
        await ctx.get_session()
        assert await ctx._get_parent_trace() is history
    assert get.await_count == 2


async def _store(run_id: str, request: AsyncMock) -> None:
    stored = _context(run_id=run_id)
    stored._trace["c1"] = dict(RECORD)
    stored._trace["c1"]._memory_dump = RECORD["memory"]
    with patch("timbal.platform.utils._request", request):
        await Provider._store(stored)


@pytest.mark.asyncio
async def test_the_next_turn_reads_the_previous_one_without_a_request():
    request = AsyncMock(return_value=_ok())
    await _store("run-1", request)
    request.reset_mock()

    with patch("timbal.platform.utils._request", request):
        trace = await Provider.get(_context(parent_id="run-1"))

    request.assert_not_called()
    assert trace is not None
    assert trace["c1"].memory[0]["content"][0]["text"] == "hola"


@pytest.mark.asyncio
async def test_the_cache_returns_what_the_platform_stores():
    """Including the run this one continued, and a turn interrupted before it assembled memory:
    the cache answers as storage would, so continuing past that turn works the same either way."""
    platform: dict[str, bytes] = {}

    async def request(method, path, content=None, **_):
        if method == "PATCH":
            platform[path] = content
            return _ok()
        return _ok(json.loads(platform[path]))

    interrupted = _context(run_id="run-2", parent_id="run-1")
    interrupted._trace["c1"] = {k: v for k, v in RECORD.items() if k != "memory"}
    with patch("timbal.platform.utils._request", request):
        await Provider._store(interrupted)
        cached = await Provider.get(_context(parent_id="run-2"))
        PlatformTracingProvider._recent.clear()
        stored = await Provider.get(_context(parent_id="run-2"))

    assert cached.parent_id == stored.parent_id == "run-1"
    assert [s.model_dump() for s in cached.values()] == [s.model_dump() for s in stored.values()]
    assert cached["c1"].memory is None


@pytest.mark.asyncio
async def test_a_reader_cannot_change_what_the_next_reader_sees():
    await _store("run-1", AsyncMock(return_value=_ok()))

    first = await Provider.get(_context(parent_id="run-1"))
    first["c1"].memory.append({"role": "assistant", "content": []})
    second = await Provider.get(_context(parent_id="run-1"))

    assert len(second["c1"].memory) == 1


@pytest.mark.asyncio
async def test_a_failed_store_is_not_remembered():
    failing = _ok()
    failing.raise_for_status = MagicMock(side_effect=RuntimeError("500"))
    with pytest.raises(RuntimeError):
        await _store("run-1", AsyncMock(return_value=failing))

    request = AsyncMock(return_value=_ok({"trace": [dict(RECORD)]}))
    with patch("timbal.platform.utils._request", request):
        await Provider.get(_context(parent_id="run-1"))

    request.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other",
    [
        CONFIG.model_copy(update={"auth": PlatformAuth(type=PlatformAuthType.BEARER, token="t2_someone_else")}),
        CONFIG.model_copy(update={"subject": PlatformSubject(org_id="9", app_id="2")}),
        CONFIG.model_copy(update={"subject": PlatformSubject(org_id="1", app_id="9")}),
    ],
    ids=["token", "org", "app"],
)
async def test_another_token_org_or_app_asks_the_platform(other):
    await _store("run-1", AsyncMock(return_value=_ok()))
    request = AsyncMock(return_value=_ok({"trace": [dict(RECORD)]}))

    with patch("timbal.platform.utils._request", request):
        await Provider.get(_context(parent_id="run-1", config=other))

    request.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_old_or_unknown_run_comes_from_the_platform(clock):
    await _store("run-1", AsyncMock(return_value=_ok()))
    clock[0] += 300.0
    request = AsyncMock(return_value=_ok({"trace": [dict(RECORD)]}))

    with patch("timbal.platform.utils._request", request):
        old = await Provider.get(_context(parent_id="run-1"))
        unknown = await Provider.get(_context(parent_id="run-9"))

    assert request.await_count == 2
    assert old is not None and unknown is not None
    assert not PlatformTracingProvider._recent


def test_keeps_only_the_most_recent(monkeypatch):
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "2")
    for run_id in ("a", "b", "c"):
        _remember(run_id, _body())

    assert list(PlatformTracingProvider._recent) == ["b", "c"]


@pytest.mark.parametrize("operation", ["hit", "miss", "write"])
def test_cache_activity_removes_all_expired_entries(monkeypatch, clock, operation):
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_TTL_SECS", "6.5")
    _remember("a", _body())
    clock[0] += 4
    _remember("b", _body())
    clock[0] += 4
    _remember("c", _body())
    clock[0] = 110.5  # a and b expired; c is still fresh.

    if operation == "write":
        _remember("d", _body())
    else:
        result = Provider._recall("c" if operation == "hit" else "missing")
        assert (result is not None) == (operation == "hit")

    assert list(PlatformTracingProvider._recent) == (["c", "d"] if operation == "write" else ["c"])


def test_resaving_a_run_replaces_its_snapshot_and_refreshes_expiry(monkeypatch, clock):
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "2")
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_TTL_SECS", "10")
    _remember("a", _body())
    _remember("b", _body())
    clock[0] += 6
    _remember("a", _body(metadata={"updated": True}))
    assert list(PlatformTracingProvider._recent) == ["b", "a"]

    clock[0] += 4
    assert Provider._recall("a")["c1"].metadata == {"updated": True}
    assert list(PlatformTracingProvider._recent) == ["a"]
    clock[0] += 6  # Reads did not extend the TTL.
    assert Provider._recall("a") is None
    assert not PlatformTracingProvider._recent


@pytest.mark.parametrize("setting", ["TIMBAL_TRACE_CACHE_MAX_ENTRIES", "TIMBAL_TRACE_CACHE_TTL_SECS"])
@pytest.mark.asyncio
async def test_zero_disables_cache_but_keeps_platform_reads_and_writes(monkeypatch, setting):
    await _store("run-1", AsyncMock(return_value=_ok()))
    monkeypatch.setenv(setting, "0")
    request = AsyncMock(return_value=_ok({"trace": [dict(RECORD)]}))
    await _store("run-2", request)
    with patch("timbal.platform.utils._request", request):
        assert await Provider.get(_context(parent_id="run-1")) is not None
    assert [call.kwargs["method"] for call in request.await_args_list] == ["PATCH", "GET"]
    assert not PlatformTracingProvider._recent


def test_lowering_capacity_applies_on_reads(monkeypatch):
    for key in ("a", "b", "c"):
        _remember(key, _body())
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "1")
    assert Provider._recall("a") is None
    assert list(PlatformTracingProvider._recent) == ["c"]


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "bad"),
        ("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "-1"),
        ("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "1.5"),
        ("TIMBAL_TRACE_CACHE_TTL_SECS", "bad"),
        ("TIMBAL_TRACE_CACHE_TTL_SECS", "-1"),
        ("TIMBAL_TRACE_CACHE_TTL_SECS", "nan"),
        ("TIMBAL_TRACE_CACHE_TTL_SECS", "inf"),
    ],
)
def test_invalid_settings_fall_back_to_bounded_defaults(monkeypatch, clock, setting, value):
    monkeypatch.setenv(setting, value)
    capacity = PlatformTracingProvider._recent_max
    for i in range(capacity + 1):
        _remember(str(i), _body())
    assert list(PlatformTracingProvider._recent) == [str(i) for i in range(1, capacity + 1)]
    clock[0] += 299
    assert Provider._recall(str(capacity)) is not None
    clock[0] += 1
    assert Provider._recall(str(capacity)) is None
    assert not PlatformTracingProvider._recent


def test_an_invalid_setting_warns_once(monkeypatch):
    monkeypatch.setenv("TIMBAL_TRACE_CACHE_TTL_SECS", "5m")
    with capture_logs() as logs:
        for i in range(5):
            _remember(str(i), _body())
            Provider._recall(str(i))

    assert [log["event"] for log in logs] == ["invalid_trace_cache_ttl"]


@pytest.mark.asyncio
async def test_a_failed_resave_stops_serving_the_older_snapshot():
    await _store("run-1", AsyncMock(return_value=_ok()))
    failing = _ok()
    failing.raise_for_status = MagicMock(side_effect=RuntimeError("timed out after the write landed"))
    with pytest.raises(RuntimeError):
        await _store("run-1", AsyncMock(return_value=failing))

    request = AsyncMock(return_value=_ok({"trace": [dict(RECORD)]}))
    with patch("timbal.platform.utils._request", request):
        await Provider.get(_context(parent_id="run-1"))

    request.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_cache_holds_what_was_sent_not_what_the_run_appended_since():
    stored = _context(run_id="run-1")
    stored._trace["c1"] = dict(RECORD)
    stored._trace["c1"]._memory_dump = [dict(RECORD["memory"][0])]

    async def request(**_):
        stored._trace["c1"]._memory_dump.append({"role": "assistant", "content": []})
        return _ok()

    with patch("timbal.platform.utils._request", request):
        await Provider._store(stored)
        trace = await Provider.get(_context(parent_id="run-1"))

    assert len(trace["c1"].memory) == 1


def test_an_oversized_snapshot_is_not_kept_and_drops_the_older_one(monkeypatch):
    _remember("a", _body())
    _remember("b", _body())
    monkeypatch.setattr(PlatformTracingProvider, "_recent_max_bytes", len(_body()) * 2)

    _remember("a", _body(metadata={"padding": "x" * len(_body()) * 2}))

    assert Provider._recall("a") is None
    assert Provider._recall("b") is not None


def test_the_byte_budget_evicts_the_oldest(monkeypatch):
    monkeypatch.setattr(PlatformTracingProvider, "_recent_max_bytes", len(_body()) * 2)
    for key in ("a", "b", "c"):
        _remember(key, _body())

    assert list(PlatformTracingProvider._recent) == ["b", "c"]


async def _overlapping_saves(
    older_fails: bool, newer_fails: bool, between=lambda: None
) -> tuple[list[str], Trace | None]:
    """Save run-1 twice; the older snapshot's PATCH stalls and finishes after the newer one's, and ``between``
    runs in the gap. Returns the request methods and what the next turn reads."""
    stored = _context(run_id="run-1")
    stored._trace["c1"] = dict(RECORD)
    older_sent, release_older = asyncio.Event(), asyncio.Event()
    methods = []

    async def request(**kwargs):
        methods.append(kwargs["method"])
        if kwargs["method"] == "GET":
            return _ok({"trace": [dict(RECORD)]})
        if len(methods) == 1:
            older_sent.set()
            await release_older.wait()
            failed = older_fails
        else:
            failed = newer_fails
        if failed:
            raise RuntimeError("timed out after the write landed")
        return _ok()

    with (
        patch("timbal.platform.utils._request", request),
        patch.object(PlatformTracingProvider, "_stall_s", 0.01),  # the newer round goes past the stalled one
    ):
        older = asyncio.create_task(Provider._store(stored))
        await older_sent.wait()
        stored._trace["c1"].metadata["snapshot"] = "newer"
        stored._trace["c1"].t1 = 1  # the run's end: the only save that goes past a stalled one
        try:
            await Provider._store(stored)
        except RuntimeError:
            pass
        between()
        release_older.set()
        await asyncio.gather(older, return_exceptions=True)
        trace = await Provider.get(_context(parent_id="run-1"))
    assert not PlatformTracingProvider._saving
    return methods, trace


@pytest.mark.asyncio
async def test_an_older_save_finishing_last_does_not_replace_a_newer_one():
    methods, trace = await _overlapping_saves(older_fails=False, newer_fails=False)

    assert methods == ["PATCH", "PATCH"]
    assert trace["c1"].metadata == {"snapshot": "newer"}


@pytest.mark.asyncio
async def test_an_older_save_failing_last_keeps_the_newer_one():
    methods, trace = await _overlapping_saves(older_fails=True, newer_fails=False)

    assert methods == ["PATCH", "PATCH"]
    assert trace["c1"].metadata == {"snapshot": "newer"}


@pytest.mark.asyncio
async def test_an_older_save_succeeding_after_a_newer_one_failed_is_not_served():
    methods, _ = await _overlapping_saves(older_fails=False, newer_fails=True)

    assert methods == ["PATCH", "PATCH", "GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_fails", [False, True], ids=["newer_saved", "newer_failed"])
@pytest.mark.parametrize("eviction", ["capacity", "ttl"])
async def test_evicting_the_newer_snapshot_does_not_let_an_older_save_in(monkeypatch, clock, eviction, newer_fails):
    def evict():
        if eviction == "capacity":
            monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "1")
            _remember("another-run", _body())
        else:
            clock[0] += PlatformTracingProvider._recent_ttl_s
            Provider._recall("another-run")

    methods, _ = await _overlapping_saves(older_fails=False, newer_fails=newer_fails, between=evict)

    assert methods == ["PATCH", "PATCH", "GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache", ["on", "off"])
async def test_a_read_waits_for_the_parents_save_in_flight(monkeypatch, cache):
    """The next turn can start while the previous one's shielded save is still on the wire; asking the
    platform then would get a 404 or an older snapshot."""
    if cache == "off":
        monkeypatch.setenv("TIMBAL_TRACE_CACHE_MAX_ENTRIES", "0")
    stored = _context(run_id="run-1")
    stored._trace["c1"] = dict(RECORD)
    platform: dict[str, dict] = {}
    patch_sent, release = asyncio.Event(), asyncio.Event()
    methods = []

    async def request(method, path, content=None, **_):
        methods.append(method)
        if method == "PATCH":
            patch_sent.set()
            await release.wait()
            platform[path] = json.loads(content)
            return _ok()
        if path not in platform:
            raise RuntimeError("404")
        return _ok(platform[path])

    with patch("timbal.platform.utils._request", request):
        save = asyncio.create_task(Provider._store(stored))
        await patch_sent.wait()
        read = asyncio.create_task(Provider.get(_context(parent_id="run-1")))
        await asyncio.sleep(0.05)
        assert not read.done()
        release.set()
        trace = await read
        await save

    assert trace["c1"].path == "voice_agent"
    assert methods == (["PATCH"] if cache == "on" else ["PATCH", "GET"])


@pytest.mark.asyncio
async def test_a_save_that_hangs_holds_the_read_only_for_the_bound(monkeypatch):
    monkeypatch.setattr(PlatformTracingProvider, "_save_wait_s", 0.05)
    stored = _context(run_id="run-1")
    stored._trace["c1"] = dict(RECORD)
    patch_sent, timed_out = asyncio.Event(), asyncio.Event()

    async def request(method, **_):
        if method == "PATCH":
            patch_sent.set()
            await timed_out.wait()  # until the read timeout ends it
            raise RuntimeError("read timeout")
        return _ok({"trace": [dict(RECORD)]})

    with patch("timbal.platform.utils._request", request):
        save = asyncio.create_task(Provider._store(stored))
        await patch_sent.wait()
        trace = await asyncio.wait_for(Provider.get(_context(parent_id="run-1")), timeout=1)
        save.cancel()  # the caller gives up; the save is not abandoned
        with pytest.raises(asyncio.CancelledError):
            await save
        assert PlatformTracingProvider._saving
        timed_out.set()
        for _ in range(5):
            await asyncio.sleep(0)

    assert trace is not None
    assert not PlatformTracingProvider._saving
    assert not PlatformTracingProvider._flights


def test_interleaved_conversations_keep_their_previous_turn():
    conversations = 64
    for conv in range(conversations):
        _remember(f"{conv}-turn-1", _body())

    assert all(Provider._recall(f"{conv}-turn-1") is not None for conv in range(conversations))
