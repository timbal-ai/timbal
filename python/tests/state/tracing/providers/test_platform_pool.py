"""Trace saves share one connection pool per event loop (one TLS handshake, not one per save)."""

import asyncio

import httpx
import pytest
from timbal.platform import _http_session
from timbal.state import RunContext
from timbal.state.tracing import uploads
from timbal.state.tracing.providers import platform as platform_module
from timbal.state.tracing.providers.platform import PlatformTracingProvider

from .test_platform_deltas import awaited_saves, run, tool_loop  # noqa: F401 (awaited_saves: autouse here too)


@pytest.fixture
def clients(monkeypatch):
    made: list[httpx.AsyncClient] = []
    requests: list[httpx.Request] = []
    real = httpx.AsyncClient

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"trace": None})
        return httpx.Response(204, headers={"X-Timbal-Snapshot": request.headers.get("X-Timbal-Snapshot", "0")})

    class Counting(real):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(answer)
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(_http_session.httpx, "AsyncClient", Counting)
    platform_module._TRACE_POOLS.clear()
    yield made, requests
    platform_module._TRACE_POOLS.clear()


async def test_every_save_of_a_run_goes_through_one_client(clients):
    made, requests = clients
    agent, provider = tool_loop(4)
    await run(agent, provider)
    patches = [r for r in requests if r.method == "PATCH"]
    assert len(patches) > 4
    assert len(made) == 1 and not made[0].is_closed
    await PlatformTracingProvider.flush(timeout=5)
    assert made[0].is_closed  # the shutdown flush closes the pool


async def test_a_new_pool_after_the_flush_closed_one(clients):
    made, _ = clients
    agent, provider = tool_loop(1)
    await run(agent, provider)
    await PlatformTracingProvider.flush(timeout=5)
    agent, provider = tool_loop(1)
    await run(agent, provider)
    assert len(made) == 2 and made[0].is_closed and not made[1].is_closed


async def test_a_caller_scoped_session_is_kept(clients):
    made, _ = clients
    async with _http_session.platform_http_session():
        agent, provider = tool_loop(2)
        await run(agent, provider)
        scoped = _http_session._SESSION.get()
        assert len(made) == 1 and scoped.client is made[0]
    assert platform_module._TRACE_POOLS == {}  # the trace pool was not used


async def test_history_preparations_return_capacity_on_the_next_turn():
    provider = PlatformTracingProvider.configured(deduplicate_history=True, pace_buffered_saves=True)
    loop = asyncio.get_running_loop()
    try:
        async with _http_session.platform_http_session(share_trace_pool=True):
            with platform_module._pooled():
                permits = platform_module._SERVER_TRACE_POOLS[loop].preparations
            for _ in range(4):
                await provider._before_buffered_save()
            assert permits.locked()
            await asyncio.sleep(0)
            assert not permits.locked()
            # No network requests are needed to admit the rest.
            await asyncio.wait_for(asyncio.gather(*(provider._before_buffered_save() for _ in range(128))), 2)
    finally:
        await provider.flush()


@pytest.mark.parametrize("shutdown", [False, True])
async def test_barrier_can_overtake_a_queued_history_preparation(monkeypatch, shutdown):
    pending = asyncio.Event()
    stored = []

    class Blocked(asyncio.Semaphore):
        async def acquire(self):
            pending.set()
            return await super().acquire()

    class Provider(PlatformTracingProvider):
        durability = "buffered"
        deduplicate_history = True
        pace_buffered_saves = True

        @classmethod
        async def put(cls, run_context):
            stored.append(run_context.root_span().t1)

    ctx = RunContext(tracing_provider=Provider)
    ctx._trace["r"] = {"call_id": "r", "path": "a", "t0": 0, "parent_call_id": None}
    loop = asyncio.get_running_loop()
    try:
        async with _http_session.platform_http_session(share_trace_pool=True):
            with platform_module._pooled():
                session = platform_module._SERVER_TRACE_POOLS[loop]
            monkeypatch.setattr(session, "preparations", Blocked(0))
            assert uploads.schedule(ctx)
            await asyncio.wait_for(pending.wait(), 2)
            assert not stored
            ctx.root_span().t1 = 1
            if shutdown:
                await uploads.flush_all(timeout=2)
            else:
                await asyncio.wait_for(ctx._save_trace(barrier=True), 2)
            await asyncio.sleep(0)
            assert stored == [1]
            assert not uploads.tracked(ctx)
    finally:
        await Provider.flush()


async def test_history_preparation_does_not_delay_a_retry(monkeypatch):
    attempted = asyncio.Event()
    calls = []

    class Provider(PlatformTracingProvider):
        durability = "buffered"
        deduplicate_history = True
        pace_buffered_saves = True
        flush_interval_s = 0

        @classmethod
        async def put(cls, run_context):
            calls.append(run_context.id)
            if len(calls) == 1:
                monkeypatch.setattr(session, "preparations", asyncio.Semaphore(0))
                raise RuntimeError("try again")
            attempted.set()

    ctx = RunContext(tracing_provider=Provider)
    ctx._trace["r"] = {"call_id": "r", "path": "a", "t0": 0, "parent_call_id": None}
    try:
        async with _http_session.platform_http_session(share_trace_pool=True):
            with platform_module._pooled():
                session = platform_module._SERVER_TRACE_POOLS[asyncio.get_running_loop()]
            assert uploads.schedule(ctx)
            await asyncio.wait_for(attempted.wait(), 2)
            assert calls == [ctx.id, ctx.id]
    finally:
        await uploads.flush_all(timeout=2)


async def test_history_preparation_is_local_to_opted_in_server_jobs(monkeypatch):
    class Unexpected:
        async def acquire(self):
            pytest.fail("unrelated caller used the server preparation queue")

    provider = PlatformTracingProvider.configured(deduplicate_history=True, pace_buffered_saves=True)
    try:
        async with _http_session.platform_http_session(share_trace_pool=True):
            with platform_module._pooled():
                session = platform_module._SERVER_TRACE_POOLS[asyncio.get_running_loop()]
            monkeypatch.setattr(session, "preparations", Unexpected())
            await PlatformTracingProvider._before_buffered_save()
            await PlatformTracingProvider.configured(deduplicate_history=True)._before_buffered_save()
            await PlatformTracingProvider.configured(pace_buffered_saves=True)._before_buffered_save()
        async with _http_session.platform_http_session():
            await provider._before_buffered_save()
        await provider._before_buffered_save()
    finally:
        await provider.flush()
