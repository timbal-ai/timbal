"""Loopback-only diagnostics for stress_server.py. No driver imports in the worker."""

import asyncio
import contextlib
import http.client
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path


def tracked_protocol(closed):
    from uvicorn.protocols.http.h11_impl import H11Protocol

    class TrackedH11(H11Protocol):
        reason = "other"
        last_response = None

        def connection_made(self, transport):
            self.opened = time.monotonic_ns()
            super().connection_made(transport)

        def timeout_keep_alive_handler(self):
            if not self.transport.is_closing():
                self.reason = "keepalive"
            super().timeout_keep_alive_handler()

        def on_response_complete(self):
            self.last_response = time.monotonic_ns()
            super().on_response_complete()

        def connection_lost(self, exc):
            if self.client:
                closed.append(
                    [
                        self.client[1],
                        self.opened,
                        time.monotonic_ns(),
                        self.last_response,
                        self.reason,
                        type(exc).__name__ if exc else None,
                    ]
                )
            super().connection_lost(exc)

    return TrackedH11


@contextlib.contextmanager
def track_peer():
    # HTTPX doesn't return a response object on a failed read. Record the
    # local port at the last point where the socket is still available.
    from unittest.mock import patch

    from anyio import TypedAttributeLookupError
    from httpcore import AsyncHTTP11Connection

    original = AsyncHTTP11Connection._send_request_headers

    async def record(self, request):
        stamp = request.extensions.get("bench")
        if stamp is not None:
            try:
                stamp["port"] = self._network_stream.get_extra_info("client_addr")[1]
            except (OSError, TypeError, TypedAttributeLookupError):
                pass
        await original(self, request)

    with patch.object(AsyncHTTP11Connection, "_send_request_headers", record):
        yield


def _tracked_types(generation=None):
    """Count types only. Keeping sample objects would change the next collection."""
    import gc

    objects = gc.get_objects() if generation is None else gc.get_objects(generation)
    counts = Counter(map(type, objects))
    totals = Counter()
    for cls, n in counts.items():
        totals[f"{cls.__module__}.{cls.__qualname__}"] += n
    return totals


def _heap_sample():
    counts = _tracked_types()
    return {
        "tracked": sum(counts.values()),
        "tasks": counts["_asyncio.Task"],
        "contexts": counts["timbal.state.context.RunContext"],
        "spans": counts["timbal.state.tracing.span.Span"],
        "events": sum(n for name, n in counts.items() if name.startswith("timbal.types.events.")),
        "responses": counts["httpx.Response"],
    }


def track_pauses():
    """Instrument the isolated worker only. Leave GC policy and scheduling untouched."""
    import gc

    from timbal.server.jobs import JobStore

    collections, sweeps = [], []
    began = 0
    census = bool(os.environ.get("STRESS_ALLOCATIONS"))
    samples = []
    minor = 0

    def track_gc(phase, info):
        nonlocal began, minor
        now = time.monotonic_ns()
        if phase == "start":
            began = now
            if census:
                # The frame is where collection started, not the source of all
                # allocations. Never retain the frame or request contents.
                gen = info["generation"]
                if gen == 2:
                    frame = sys._getframe(1)
                    site = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:{frame.f_code.co_name}"
                    samples.append((began, {"site": site, "counts": gc.get_count(), "before": _heap_sample()}))
                elif gen == 0:
                    minor += 1
                    if minor % 8 == 0:
                        samples.append((began, {"young": _tracked_types(0).most_common(20)}))
        else:
            collections.append((began, (now - began) / 1e6, info["generation"], info["collected"]))
            if census and info["generation"] == 2:
                samples[-1][1]["after"] = _heap_sample()

    reap = JobStore.reap

    def measure_reap(store, *args, **kwargs):
        now = time.monotonic_ns()
        reap(store, *args, **kwargs)
        sweeps.append((now, (time.monotonic_ns() - now) / 1e6))

    gc.callbacks.append(track_gc)
    JobStore.reap = measure_reap

    def finish():
        gc.callbacks.remove(track_gc)
        JobStore.reap = reap
        return {"gc": collections, "reap": sweeps, "samples": samples, "thresholds": gc.get_threshold()}

    return finish


def _stream_objects():
    """Summarize objects traced since the first stream started, before the first cancellation."""
    import gc
    import tracemalloc

    # Take the list once. Never keep a reference to a request in the report.
    objects = gc.get_objects()
    sites, types = Counter(), Counter()
    try:
        for obj in objects:
            trace = tracemalloc.get_object_traceback(obj)
            if trace:
                frame = trace[0]
                types[type(obj).__name__] += 1
                sites[(frame.filename, frame.lineno, type(obj).__name__)] += 1
    finally:
        tracemalloc.stop()

    # Strip absolute paths, including the wheel installation directory.
    top = []
    for (filename, line, kind), count in sites.most_common(100):
        parts = Path(filename).parts
        name = "/".join(parts[parts.index("timbal") :]) if "timbal" in parts else "/".join(parts[-2:])
        top.append({"file": name, "line": line, "type": kind, "count": count})
    return {"tracked_with_trace": sum(types.values()), "types": dict(types.most_common(40)), "sites": top}


def track_pool():
    """Instrument the isolated loopback worker only. No hooks in the production transport."""
    from unittest.mock import patch

    import httpx
    from httpcore._async.connection_pool import AsyncConnectionPool, AsyncPoolRequest
    from timbal.core.llm.http_transport import ProviderClient
    from timbal.state import get_run_context

    records = {}
    counts = Counter()
    borrow = ProviderClient.borrow
    send = httpx.AsyncClient.send
    assign = AsyncConnectionPool._assign_requests_to_connections
    clear = AsyncPoolRequest.clear_connection

    @contextlib.asynccontextmanager
    async def timed_borrow(client):
        row = records[get_run_context().id] = {"queued": time.monotonic_ns()}
        async with borrow(client) as http:
            row["admitted"] = time.monotonic_ns()
            yield http

    async def timed_send(client, request, **kwargs):
        row = records.get(request.headers.get("x-timbal-run-id"))
        if row is None:
            return await send(client, request, **kwargs)

        async def trace(event, _info):
            if event == "connection.connect_tcp.started":
                row["fresh"] = True
            if event == "http11.send_request_headers.started":
                row["sending"] = time.monotonic_ns()

        request.extensions["trace"] = trace
        request.extensions["pool_probe"] = row
        try:
            response = await send(client, request, **kwargs)
        except Exception as exc:
            reuse = "fresh" if row.get("fresh") else "reused"
            counts[f"send_error/{reuse}/{type(exc).__name__}"] += 1
            if row.get("closing"):
                counts["errors_after_close"] += 1
            raise
        row["headers"] = time.monotonic_ns()
        return response

    def timed_assign(pool):
        start = time.monotonic_ns()
        result = assign(pool)
        counts["scan_ns"] += time.monotonic_ns() - start
        counts["scans"] += 1
        if result:
            for req in pool._requests:
                if req.connection in result:
                    counts["closing_assigned"] += 1
                    if row := req.request.extensions.get("pool_probe"):
                        row["closing"] = True
        return result

    def lost_claim(request):
        counts["lost_claims"] += 1
        return clear(request)

    hooks = contextlib.ExitStack()
    hooks.enter_context(patch.object(ProviderClient, "borrow", timed_borrow))
    hooks.enter_context(patch.object(httpx.AsyncClient, "send", timed_send))
    hooks.enter_context(patch.object(AsyncConnectionPool, "_assign_requests_to_connections", timed_assign))
    hooks.enter_context(patch.object(AsyncPoolRequest, "clear_connection", lost_claim))

    def finish():
        hooks.close()
        return {"records": records, **counts}

    return finish


def pool_summary(worker, driver, first_wave_end):
    # All three processes share the host monotonic clock. Omit warm and final /run probes.
    records = worker.pop("records")
    rows = []
    sends = Counter()
    for run_id, (start, asgi, first) in driver.items():
        row = records[run_id]
        stamps = [start, asgi, row["queued"], row["admitted"], row["sending"], row["headers"], first]
        assert stamps == sorted(stamps)
        rows.append([start, *((b - a) / 1e6 for a, b in zip(stamps[:-1], stamps[1:], strict=True))])
        phase = "initial" if start < first_wave_end else "repeat"
        sends[f"{phase}/{'fresh' if row.get('fresh') else 'reused'}"] += 1
    fields = ["to_asgi", "to_borrow", "admission", "to_send", "to_headers", "to_text"]
    return {
        "scans_including_probes": worker["scans"],
        "scan_ms_including_probes": round(worker["scan_ns"] / 1e6, 3),
        "lost_claims_including_probes": worker.get("lost_claims", 0),
        "closing_assigned_including_probes": worker.get("closing_assigned", 0),
        "send_errors_after_close": worker.get("errors_after_close", 0),
        "upstream_sends": dict(sends),
        "send_errors": {key: n for key, n in worker.items() if key.startswith("send_error/")},
        "phases_ms": summary(rows, fields),
    }


def observe_worker(app, closed):
    """Expose the instant ASGI dispatched a request, excluding time queued before ASGI."""
    counts = Counter()
    path = os.environ.get("STRESS_PROFILE")
    if path:
        import cProfile

        profile = cProfile.Profile()
        profile.enable()
    finish_pool = track_pool() if os.environ.get("STRESS_POOL") else None
    finish_pauses = track_pauses() if os.environ.get("STRESS_PAUSES") else None
    stalls = []
    timer = None
    trace_objects = os.environ.get("STRESS_STREAM_OBJECTS")
    stream_objects = None

    def tick(planned):
        now = time.monotonic_ns()
        stalls.append([planned, (now - planned) / 1e6])
        asyncio.get_running_loop().call_later(0.01, tick, now + 10_000_000)

    async def measured(scope, receive, send):
        nonlocal timer, stream_objects
        if timer is None:
            timer = asyncio.get_running_loop().call_later(0.01, tick, time.monotonic_ns() + 10_000_000)
        if scope["type"] != "http":
            return await app(scope, receive, send)
        start = time.monotonic_ns()
        name = scope["path"].split("/")[1]
        counts[name] += 1
        if trace_objects and counts[name] == 1:
            if name == "stream":
                import tracemalloc

                tracemalloc.start(1)
            elif name == "cancel":
                stream_objects = _stream_objects()

        async def stamp(message):
            if message["type"] == "http.response.start":
                counts[f"{name}_{message['status']}"] += 1
                message["headers"].extend(
                    [
                        (b"x-bench-start", str(start).encode()),
                        (b"x-bench-send", str(time.monotonic_ns()).encode()),
                    ]
                )
            await send(message)

        await app(scope, receive, stamp)

    @app.get("/__counts")
    async def counters():
        if path:
            profile.disable()
            profile.dump_stats(path)
        pauses = finish_pauses() if finish_pauses else None
        result = {**counts, "stalls": stalls, "closed": closed, "pauses": pauses}
        if finish_pool:
            result["pool"] = finish_pool()
        if trace_objects:
            result["stream_objects"] = stream_objects
        return result

    return measured


def health(port, home, name):
    """Serial or fixed-rate probe in a separate process. Keep a socket per thread."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()
    connections = []

    def check(planned):
        t = time.monotonic_ns()
        if not hasattr(local, "conn"):
            local.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            connections.append(local.conn)
        elif t - local.used > 3_000_000_000:
            local.conn.close()
        conn = local.conn
        conn.request("GET", "/healthcheck")
        response = conn.getresponse()
        response.read()
        end = local.used = time.monotonic_ns()
        assert response.status == 204
        entered = int(response.getheader("x-bench-start"))
        sent = int(response.getheader("x-bench-send"))
        assert t <= entered <= sent <= end
        return [
            t,
            (end - t) / 1e6,
            (entered - t) / 1e6,
            (sent - entered) / 1e6,
            (end - sent) / 1e6,
            (t - planned) / 1e6,
        ]

    def schedule():
        planned = time.monotonic_ns()
        while not (home / f"stop-{name}").exists():
            time.sleep(max(0, (planned - time.monotonic_ns()) / 1e9))
            yield planned
            planned += 20_000_000
            if name == "health":
                planned = max(planned, time.monotonic_ns())

    try:
        # The serial probe waits through each stall. Fixed rate allows probes to
        # overlap and reports scheduling delay separately from round-trip time.
        (home / f"ready-{name}").touch()
        if name == "health":
            samples = [check(t) for t in schedule()]
        else:
            with ThreadPoolExecutor(max_workers=64) as executor:
                futures = [executor.submit(check, t) for t in schedule()]
                samples = [f.result() for f in futures]
    finally:
        for conn in connections:
            conn.close()
    (home / "health.json").write_text(json.dumps(samples))


async def provider(port, home, chunks):
    import uvicorn
    from stress_server import Upstream

    upstream = Upstream(chunks)
    tls = {}
    if (home / "provider.pem").exists():
        tls = {"ssl_certfile": str(home / "provider.pem"), "ssl_keyfile": str(home / "provider.key")}
    server = uvicorn.Server(
        uvicorn.Config(upstream, host="127.0.0.1", port=port, log_level="error", lifespan="off", **tls)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            raise RuntimeError("Provider startup failed")
        await asyncio.sleep(0.01)
    (home / "ready-provider").touch()
    while not (home / "stop-provider").exists():
        await asyncio.sleep(0.05)
    server.should_exit = True
    await task
    (home / "provider.json").write_text(json.dumps(upstream.counters()))


@contextlib.asynccontextmanager
async def separate_process(name, port, home, chunks=0):
    home = Path(home)
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        name,
        str(port),
        str(home),
        str(chunks),
        env={"PATH": os.environ["PATH"], "HOME": str(home), "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    try:
        async with asyncio.timeout(15):
            while not (home / f"ready-{name}").exists():
                if child.returncode is not None:
                    raise RuntimeError(f"{name} exited during startup")
                await asyncio.sleep(0.02)
        yield
    finally:
        (home / f"stop-{name}").touch()
        try:
            code = await asyncio.wait_for(child.wait(), 10)
        except TimeoutError:
            child.kill()
            await child.wait()
            raise
        if code:
            raise RuntimeError(f"{name} exited with {code}")


def os_error(exc):
    """anyio and HTTPX may wrap socket errors via context, cause or an exception group."""
    check = [exc]
    seen = set()
    while check:
        item = check.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, OSError) and item.errno is not None:
            return item.errno
        check.extend([item.__context__, item.__cause__, *getattr(item, "exceptions", ())])
    return None


class Trace:
    def __init__(self):
        self.failures = Counter()
        self.socket_errors = []
        self.cancels = []
        self.pending = []
        self.sends = Counter()

    async def start(self, request):
        name = request.url.path.split("/")[1]
        start = time.monotonic_ns()
        times = {"start": start}
        request.extensions["bench"] = times

        async def trace(event, info):
            if event == "connection.connect_tcp.started":
                times["fresh"] = True
            if event == "http11.send_request_headers.started":
                times["send"] = time.monotonic_ns()
                self.sends[f"{name}/{'fresh' if times.get('fresh') else 'reused'}"] += 1
                self.pending.append([start, (times["send"] - start) / 1e6])
            if event.endswith(".failed") and "exception" in info:
                reuse = "fresh" if times.get("fresh") else "reused"
                exc = info["exception"]
                if isinstance(exc, GeneratorExit):
                    return
                key = f"{name}/{reuse}/{event}/{type(exc).__name__}/errno={os_error(exc)}"
                self.failures[key] += 1
                if "send" in times and "port" in times:
                    self.socket_errors.append((name, times["port"], times["send"], time.monotonic_ns()))

        request.extensions["trace"] = trace

    async def response(self, response):
        if response.request.url.path.startswith("/cancel/"):
            end = time.monotonic_ns()
            stamp = response.request.extensions["bench"]
            entered = int(response.headers["x-bench-start"])
            sent = int(response.headers["x-bench-send"])
            self.cancels.append(
                [
                    stamp["start"],
                    (end - stamp["start"]) / 1e6,
                    (stamp["send"] - stamp["start"]) / 1e6,
                    (entered - stamp["send"]) / 1e6,
                    (sent - entered) / 1e6,
                    (end - sent) / 1e6,
                ]
            )


def summarize(values):
    if not values:
        return {}
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 100)}


def summary(rows, fields):
    return {key: summarize([round(row[i + 1], 3) for row in rows]) for i, key in enumerate(fields)}


def match_closes(errors, closed):
    """Match the loopback client port and lifetime. Discard addresses and absolute times."""
    for name, port, send, failed in errors:
        row = {"path": name, "read_ms": round((failed - send) / 1e6, 3)}
        for peer, opened, lost, last, reason, exc in closed:
            if peer == port and opened <= send <= lost:
                row.update(
                    close=reason,
                    exception=exc,
                    closed_after_send_ms=round((lost - send) / 1e6, 3),
                    since_previous_ms=round((send - last) / 1e6, 3) if last else None,
                )
                break
        yield row


def pause_summary(pauses, windows, rows):
    """Report separate intersections. GC can happen during a sweep."""

    def overlap(events, start, end):
        return sum(
            max(0, min(s + ms * 1e6, end) - max(start, s)) / 1e6
            for s, ms, *_ in events
            if s < end and start < s + ms * 1e6
        )

    slow = [row for row in rows if row[1] >= 60]
    result = {"checks_ge_60ms": len(slow), "total_slow_ms": round(sum(row[1] for row in slow), 3)}
    result["thresholds"] = pauses["thresholds"]
    result["generations"] = {}
    for gen in range(3):
        reclaimed = [n for s, _, g, n in pauses["gc"] if g == gen and any(a <= s < b for a, b in windows)]
        result["generations"][gen] = {"collections": len(reclaimed), "collected": sum(reclaimed)}
    full = [event for event in pauses["gc"] if event[2] == 2]
    for key, events in (("gc", pauses["gc"]), ("full_gc", full), ("reap", pauses["reap"])):
        durations = [round(ms, 4) for s, ms, *_ in events if any(a <= s < b for a, b in windows)]
        wave_time = [round(overlap(events, a, b), 3) for a, b in windows]
        blocked = [overlap(events, t, t + ms * 1e6) for t, ms, *_ in slow]
        result[key] = dict(
            count=len(durations),
            duration_ms=summarize(durations),
            wave_ms=wave_time,
            overlap_count=sum(value > 0 for value in blocked),
            overlap_ms=round(sum(blocked), 3),
        )
    return result


def analyze(report, home, trace, windows, timings):
    health_rows = json.loads((Path(home) / "health.json").read_text())

    def active(t):
        return any(start <= t < end for start, end in windows)

    rows = [row for row in health_rows if active(row[0])]
    local = [row for row in timings if active(row[0])]
    cancels = [row for row in trace.cancels if active(row[0])]
    stalls = [r for r in report["server"].pop("stalls") if active(r[0])]

    def overlaps(row):
        start, end = row[0], row[0] + row[1] * 1e6
        return any(s < end and s + ms * 1e6 > start and ms >= 10 for s, ms in stalls)

    slow = [r for r in rows if r[1] >= 100]
    if pauses := report["server"].pop("pauses"):
        report["pauses"] = pause_summary(pauses, windows, rows)
        if pauses["samples"]:
            samples = [data for t, data in pauses["samples"] if active(t)]
            young = Counter()
            for data in samples:
                if "young" in data:
                    young.update(dict(data["young"]))
            report["allocations"] = {
                "young_samples": sum("young" in data for data in samples),
                "young_top_types": young.most_common(15),
                "full": [data for data in samples if "before" in data],
            }
    closed = report["server"].pop("closed")
    report["timing"] = {
        "socket_errors": list(match_closes(trace.socket_errors, closed)),
        "closed_by": dict(Counter(c[4] for c in closed)),
        "loop_lag_ms": summary(stalls, ["late"])["late"],
        "health_over_100ms": len(slow),
        "overlap_loop_stall": sum(overlaps(r) for r in slow),
        "max_before_asgi_ms": max((round(r[2], 3) for r in rows), default=None),
        "health_samples": len(rows),
        "independent_ms": summary(rows, ["total", "before_asgi", "asgi", "return", "scheduler_late"]),
        "driver_ms": summary(local, ["total", "before_asgi", "asgi", "return"]),
        "driver_samples": len(local),
        "cancel_samples": len(cancels),
        "cancel_ms": summary(cancels, ["total", "pool_connect", "before_asgi", "asgi", "return"]),
        "failed_io": dict(trace.failures),
        "header_sends": dict(trace.sends),
        "pool_to_send_ms": summary([row for row in trace.pending if active(row[0])], ["wait"])["wait"],
    }


if __name__ == "__main__":
    _, name, port, home, chunks = sys.argv
    if name in ("health", "fixed"):
        health(int(port), Path(home), name)
    elif name == "provider":
        asyncio.run(provider(int(port), Path(home), int(chunks)))
