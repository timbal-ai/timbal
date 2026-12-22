"""Cancellation timing hooks for the isolated Uvicorn worker in stress_history."""

import asyncio
import time

import httpx


def _profile_dispatch(*, callbacks):
    """Benchmark only. Record long callbacks without retaining frames or task arguments."""
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

    received = {}
    connected = {}
    make = AutoHTTPProtocol.connection_made

    def made(protocol, transport):
        protocol._probe_connected = time.monotonic()
        return make(protocol, transport)

    slow = []
    original = asyncio.Handle._run
    original_receive = AutoHTTPProtocol.data_received

    def recv(protocol, data):
        # Only the synthetic 32-character run ID from the loopback driver.
        prefix = b"POST /cancel/"
        if data.startswith(prefix):
            key = data[len(prefix) : len(prefix) + 32].decode("ascii", "ignore")
            received[key] = time.monotonic()
            connected[key] = protocol._probe_connected
        return original_receive(protocol, data)

    def timed(handle):
        begin = time.monotonic()
        original(handle)
        end = time.monotonic()
        if end - begin >= 0.00025:
            cb = handle._callback
            task = getattr(cb, "__self__", None)
            f = task.get_coro() if isinstance(task, asyncio.Task) else cb
            name = getattr(f, "__qualname__", "other")
            slow.append((begin, end, name))

    AutoHTTPProtocol.connection_made = made
    AutoHTTPProtocol.data_received = recv
    if callbacks:
        asyncio.Handle._run = timed
    return received, connected, slow


def install(mode):
    """Instrument the disposable benchmark worker. Nothing is installed in the application."""
    import gc

    from httpcore._backends.anyio import AnyIOStream
    from timbal.server.jobs import JobStore

    dispatch = {}
    closing = {}
    streams = {}
    pauses = []
    gc_start = 0
    received, connected, slow = (
        _profile_dispatch(callbacks=mode == "callbacks") if mode in ("dispatch", "callbacks") else ({}, {}, [])
    )
    cancel = JobStore.cancel_job
    send = httpx.AsyncHTTPTransport.handle_async_request
    close = AnyIOStream.aclose

    def observe_gc(phase, info):
        nonlocal gc_start
        if info["generation"] != 2:
            return
        if phase == "start":
            gc_start = time.monotonic()
        elif gc_start:
            pauses.append((gc_start, time.monotonic()))
            gc_start = 0

    def on_cancel(store, job_id):
        dispatch[job_id] = time.monotonic()
        return cancel(store, job_id)

    async def on_send(transport, req):
        response = await send(transport, req)
        if key := req.headers.get("x-timbal-run-id"):
            streams[id(response.extensions["network_stream"])] = key
        return response

    async def on_close(stream):
        # A previous keep-alive response may have used this same socket.
        if (key := streams.pop(id(stream), None)) in dispatch:
            closing.setdefault(key, time.monotonic())
        await close(stream)

    gc.callbacks.append(observe_gc)
    JobStore.cancel_job = on_cancel
    httpx.AsyncHTTPTransport.handle_async_request = on_send
    AnyIOStream.aclose = on_close

    def reset():
        pauses.clear()
        slow.clear()
        received.clear()
        connected.clear()
        dispatch.clear()
        closing.clear()
        streams.clear()

    def sample(ids):
        return {
            "dispatch": [dispatch.get(k) for k in ids],
            "closing": [closing.get(k) for k in ids],
            "gc": pauses.copy(),
            "slow": slow.copy(),
            "connected": [connected.get(k) for k in ids],
            "received": [received.get(k) for k in ids],
        }

    return reset, sample
