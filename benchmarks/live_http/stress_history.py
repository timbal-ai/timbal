"""HTTP streaming with real platform persistence and deterministic providers on loopback."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import uvicorn
from httpx_sse import aconnect_sse
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from stress_diagnostics import summarize
from stress_server import MODELS, frames, free_port, worker


def tools(anthropic, model, index, opening):
    args = json.dumps({"index": index})
    name = f"call_{index}"
    if anthropic:
        yield {"type": "message_start", "message": {"id": "m", "model": model, "usage": {"input_tokens": 10}}}
        if opening:
            yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
            yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Starting."}}
            yield {"type": "content_block_stop", "index": 0}
        yield {
            "type": "content_block_start",
            "index": int(opening),
            "content_block": {"type": "tool_use", "id": name, "name": "lookup", "input": {}},
        }
        yield {
            "type": "content_block_delta",
            "index": int(opening),
            "delta": {"type": "input_json_delta", "partial_json": args},
        }
        yield {"type": "content_block_stop", "index": int(opening)}
        yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 10}}
        yield {"type": "message_stop"}
    else:
        if opening:
            yield from list(frames(False, model, ["Starting."]))[:-1]
        else:
            yield {"type": "response.created", "response": {"model": model}}
        item = {
            "type": "function_call",
            "id": "f",
            "call_id": name,
            "name": "lookup",
            "arguments": "",
            "status": "in_progress",
        }
        yield {"type": "response.output_item.added", "item": item, "output_index": int(opening)}
        yield {
            "type": "response.output_item.done",
            "item": {**item, "arguments": args, "status": "completed"},
            "output_index": int(opening),
        }
        yield {
            "type": "response.completed",
            "response": {
                "model": model,
                "status": "completed",
                "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
            },
        }


class Fixture:
    def __init__(self):
        self.steps = Counter()
        self.closed = {}
        self.peers = set()
        self.bad = self.live = self.peak = self.finished = 0

    async def __call__(self, scope, receive, send):
        req = Request(scope, receive)
        if req.url.path == "/stats":
            return await JSONResponse(
                dict(
                    models=sum(self.steps.values()),
                    runs=len(self.steps),
                    bad=self.bad,
                    active=self.live,
                    peak=self.peak,
                    finished=self.finished,
                    closed=self.closed,
                    peers=len(self.peers),
                )
            )(scope, receive, send)
        if req.url.path.startswith("/benchmark/"):
            # Exercise the real snapshot, compression and HTTP pool on loopback.
            # Parents must fit the worker cache. There is no remote storage here.
            assert req.method == "PATCH", "Trace fixture does not implement uncached parent reads"
            await req.body()
            await asyncio.sleep(0.20)
            headers = {
                "x-timbal-snapshot": req.headers["x-timbal-snapshot"],
                "x-timbal-snapshot-applied": "true",
                "accept-encoding": "gzip, zstd",
            }
            return await Response(status_code=204, headers=headers)(scope, receive, send)
        self.peers.add(scope["client"])
        raw = await req.body()
        run = req.headers["x-timbal-run-id"]
        turn = int(run[-7:-5], 16)
        stop = run[-5] == "1"
        step = self.steps[run]
        self.steps[run] += 1
        anthropic = req.url.path == "/v1/messages"
        model = MODELS[int(anthropic)].split("/")[1]
        assert req.url.path in ("/v1/messages", "/v1/responses") and model.encode() in raw
        # The final pre-cancel tool results must appear again on the next turn.
        expected = turn * 2 + step
        if raw.count(b"ledger-") != expected or any(
            f"ledger-{run[-4:]}-{i:02d} ".encode() not in raw for i in range(expected)
        ):
            self.bad += 1

        async def generate():
            self.live += 1
            self.peak = max(self.live, self.peak)
            complete = False
            try:
                await asyncio.sleep(0.08)
                if step < 2:
                    events = tools(anthropic, model, expected, not step)
                else:
                    events = frames(anthropic, model, [run] + [" ok"] * 64)
                for event in events:
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    if event["type"] in ("content_block_delta", "response.output_text.delta"):
                        if step == 2:
                            await asyncio.sleep(30 if stop else 0.015)
                        elif not step:
                            await asyncio.sleep(0.10)
                complete = True
            finally:
                self.live -= 1
                if complete:
                    self.finished += 1
                else:
                    self.closed[run] = time.monotonic()

        await StreamingResponse(generate(), media_type="text/event-stream")(scope, receive, send)


@contextlib.asynccontextmanager
async def fixture(home, keepalive, *, script=__file__):
    port = free_port()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-SB",
        str(Path(script).resolve()),
        "--fixture",
        str(port),
        "--fixture-keepalive",
        str(keepalive),
        env={"HOME": str(home), "PATH": os.environ["PATH"], "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as upstream:
            async with asyncio.timeout(15):
                while proc.returncode is None:
                    try:
                        (await upstream.get("/stats")).raise_for_status()
                        break
                    except httpx.ConnectError:
                        await asyncio.sleep(0.02)
                assert proc.returncode is None
            yield upstream
    finally:
        if proc.returncode is None:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), 10)


async def stream(client, canceller, run, model, parent, stop, replay, profile):
    checksum = hashlib.sha256() if replay is not None else None
    parts = []
    cursor = 0
    event = {}
    errors = []
    body = {
        "model": model,
        "prompt": f"Synthetic history exercise {run[-7:]}.",
        "context": {"id": run, "parent_id": parent},
        "max_retries": 0,
    }
    start = time.monotonic()
    t = {}

    async def sent(name, _info):
        if name == "connection.connect_tcp.started":
            t["connect"] = True
        if name == "http11.send_request_headers.started":
            t["sent"] = time.monotonic()

    async with aconnect_sse(client, "POST", "/stream", json=body) as source:
        source.response.raise_for_status()
        async for message in source.aiter_sse():
            cursor += 1
            if checksum is not None:
                checksum.update(message.data.encode("ascii"))
                checksum.update(b"\n")
            event = message.json()
            assert int(message.id) == cursor and event["run_id"] == run
            if error := event.get("error"):
                # Only expose error classes and source locations. Messages can include data or URLs.
                if isinstance(error, dict):
                    frames = re.findall(r'File "[^"]*/([a-zA-Z_0-9]+[.]py)", line (\d+)', error.get("traceback") or "")
                    chain = re.findall(r"^((?:httpx|httpcore)[.][a-zA-Z]+):", error.get("traceback") or "", re.M)
                    errors.append((error.get("type"), chain, frames[-3:]))
            if event["type"] != "DELTA":
                continue
            item = event["item"]
            text = item.get("text") or item.get("text_delta")
            if not text:
                continue
            if not parts:
                t["first_at"] = time.monotonic()
                t["first"] = t["first_at"] - start
            parts.append(text)
            if text == run and "answer" not in t:
                t["answer"] = time.monotonic() - start
                if stop:
                    t["cancel_at"] = time.monotonic()
                    cancel = await canceller.post("/cancel/" + run, extensions={"trace": sent} if profile else None)
                    t["cancel_204"] = time.monotonic() - t["cancel_at"]
                    assert cancel.status_code == 204
    t["wall"] = time.monotonic() - start
    assert parts and parts[0] == "Starting." and "answer" in t, (
        cursor,
        len(parts),
        event.get("type"),
        (event.get("status") or {}).get("code"),
        errors,
    )
    if stop:
        assert not (event["type"] == "OUTPUT" and event["status"]["code"] == "success")
        t["cancel_eof"] = time.monotonic() - t["cancel_at"]
    else:
        assert event["type"] == "OUTPUT" and event["status"]["code"] == "success"
        assert "".join(parts) == "Starting." + run + " ok" * 64, (len(parts), sum(map(len, parts)))
    if checksum is not None:
        replay[run] = (cursor, checksum.digest())
    return t


def ms(values):
    return summarize([round(s * 1000, 3) for s in values])


async def run_wave(args, turn, parents, proc, control, upstream, clients, canceller):
    width = len(parents)
    step = turn % args.turns
    # Only interrupt even-numbered turns that have a subsequent resumption.
    # Split cancellations equally across providers and keep the same users each time.
    interrupt = step % 2 == 1 and step + 1 < args.turns
    targets = [interrupt and i % 8 in (0, 3) for i in range(width)]
    # The fixture recovers the zero-based turn, cancellation flag and user from this suffix.
    ids = [uuid4().hex[:-7] + f"{step:02x}{int(stop)}{i:04x}" for i, stop in enumerate(targets)]
    rss = []
    health = []
    outstanding = []
    driver_lag = []

    def memory():
        return round(proc.memory_info().rss / 2**20, 2)

    async def watch():
        while True:
            start = time.monotonic()
            rss.append([round(start - begin, 3), memory()])
            await asyncio.sleep(0.025)
            driver_lag.append(max(0, time.monotonic() - start - 0.025))

    stopping = False

    async def monitor():
        while not stopping:
            start = time.monotonic()
            r = await control.get("/healthcheck")
            assert r.status_code == 204
            health.append(time.monotonic() - start)
            outstanding.append((await control.get("/__progress")).raise_for_status().json())
            await asyncio.sleep(0.03)

    def cpu():
        usage = proc.cpu_times()
        return usage.system + usage.user

    if args.warm_cancel and any(targets):
        # Diagnostic only. Do not include priming in the wave's timed region.
        for reply in await asyncio.gather(*(canceller.get("/healthcheck") for _ in range(16))):
            reply.raise_for_status()
    path = "/__wave?profile=true" if turn + 1 in args.profile_turn else "/__wave"
    (await control.post(path)).raise_for_status()
    before = cpu()
    begin = time.monotonic()
    sample = asyncio.create_task(watch())
    probe = asyncio.create_task(monitor())
    try:
        results = await asyncio.gather(
            *(
                stream(
                    clients[i % len(clients)],
                    canceller,
                    run,
                    MODELS[i % 2],
                    parents[i],
                    targets[i],
                    args.replay,
                    args.cancel_profile,
                )
                for i, run in enumerate(ids)
            ),
            return_exceptions=True,
        )
        wall = time.monotonic() - begin
        async with asyncio.timeout(90):
            while any((await control.get("/__progress")).raise_for_status().json().values()):
                await asyncio.sleep(0.05)
        drained = time.monotonic() - begin
        used = cpu() - before
    finally:
        # Cancellation during HTTP client cleanup can be consumed before
        # monitor reaches its next sleep. Always stop at the loop boundary.
        stopping = True
        sample.cancel()
        probe.cancel()
        for task in (sample, probe):
            with contextlib.suppress(asyncio.CancelledError):
                await task
    m = (await control.post("/__measure", json=ids)).raise_for_status().json()
    u = (await upstream.get("/stats")).raise_for_status().json()
    details = (await control.get("/__stress")).raise_for_status().json()
    trace = details.pop("trace")
    trace["patches"] = len(trace["patch_ms"])
    trace["latency"] = summarize(trace.pop("patch_ms"))
    failures = Counter(
        str(r) if isinstance(r, AssertionError) else type(r).__name__ for r in results if isinstance(r, BaseException)
    )
    if failures:
        raise RuntimeError(
            f"Turn {turn + 1}: {failures}, {trace['counts']}, models={u['models']}, bad history={u['bad']}"
        )
    closed = u.pop("closed")
    phases = []
    for i, r in enumerate(results):
        if targets[i]:
            stamp = r.pop("cancel_at")
            end = closed[ids[i]]
            if args.cancel_profile:
                sent = r.pop("sent")
                handler = m["dispatch"][i]
                close = m["closing"][i]
                assert handler is not None and close is not None, "Missing worker socket or job timestamp"
                assert stamp <= sent <= handler <= close <= end, (stamp, sent, handler, close, end)
                r["write"] = sent - stamp
                r["dispatch"] = handler - sent
                r["unwind"] = close - handler
                r["disconnect"] = end - close
                r["gc"] = sum(max(0, min(end, b) - max(stamp, a)) for a, b in m["gc"])
                new_connection = bool(r.pop("connect", False))
                activity = Counter()
                for a, b, source in m["slow"]:
                    overlap = min(end, b) - max(stamp, a)
                    if overlap > 0:
                        activity[source] += round(overlap * 1000, 3)
                received = m["received"][i]
                made = m["connected"][i]
                if args.cancel_profile == "dispatch":
                    assert made and received and made <= received <= handler, (
                        "Missing Uvicorn connection or request timestamp"
                    )
                if args.fresh_cancel:
                    assert new_connection
                phases.append(
                    dict(
                        fresh=new_connection,
                        before_finish=end < min(m["finished"]),
                        made_ms=round((made - sent) * 1000, 3) if made and new_connection else None,
                        read_ms=round((received - sent) * 1000, 3) if received else None,
                        slow=dict(activity),
                    )
                )
            r["cancel_upstream"] = end - stamp
            r["cancel_finished"] = m["finished"][i] - stamp
            if m["ack"][i] is not None:
                r["cancel_saved"] = m["ack"][i] - stamp
    keys = ["first", "answer", "wall", "cancel_204", "cancel_eof", "cancel_upstream", "cancel_finished", "cancel_saved"]
    if args.cancel_profile:
        keys += ["write", "dispatch", "unwind", "disconnect", "gc"]
    if args.ack_mode:
        from ack_probe import first_text_overlap, intervals

        for i, r in enumerate(results):
            stop = m["finished"][i] - r["cancel_finished"] if targets[i] else None
            r.update(intervals(m["ack_steps"][i], begin, m["finished"][i], stop))
            if not targets[i]:
                r["success"] = r["wall"]
        keys += [
            "first_ack",
            "terminal",
            "to_barrier",
            "previous",
            "prepare",
            "queued",
            "headers",
            "body",
            "reply",
            "finish",
            "success",
        ]
    per = {k: ms([r[k] for r in results if k in r]) for k in keys}
    lags = m["lag"]
    wave = dict(
        turn=turn + 1,
        width=width,
        cancels=sum(targets),
        wall_s=round(wall, 3),
        drained_s=round(drained, 3),
        cpu_s=round(used, 3),
        rss_mib=memory(),
        peak_mib=max(r[1] for r in rss),
        lag_ms=summarize(lags),
        longest_stalls=sorted(lags, reverse=True)[:5],
        ticks=len(lags),
        over50=sum(t > 50 for t in lags),
        driver_lag_ms=ms(driver_lag),
        health_ms=ms(health),
        times_ms=per,
        peak_jobs=m["peak"],
        packed_jobs=m["packed"],
        peak_uploads=max((r["uploads"] for r in outstanding), default=0),
        worker=details,
        trace=trace,
        upstream=u,
        rss=rss,
    )
    if turn + 1 in args.profile_turn:
        wave["profile"] = m["profile"]
    if args.ack_mode:
        wave["overlap"] = first_text_overlap(
            results, [steps for _, steps in m["ack_steps"]], ready="ready", sent="start"
        )
    if args.cancel_profile:
        wave.update(
            checkpoints=phases,
            before_first_finish=sum(p["before_finish"] for p in phases),
            fresh_tcp=sum(p["fresh"] for p in phases),
            full_gc_ms=[round((b - a) * 1000, 3) for a, b in m["gc"]],
        )
    wave["samples_ms"] = {k: [round(r[k] * 1000, 3) for r in results if k in r] for k in keys}
    wave["samples_ms"].update(
        lag=lags, health=[round(x * 1000, 3) for x in health], driver=[round(x * 1000, 3) for x in driver_lag]
    )
    print(  # noqa: T201
        "turn",
        turn + 1,
        "peak MiB",
        wave["peak_mib"],
        "lag",
        wave["lag_ms"],
        "TTFT",
        per["first"],
        "cancel",
        per["cancel_eof"],
        "PATCHes",
        trace["patches"],
        "history errors",
        u["bad"],
        flush=True,
    )
    assert u["models"] == 3 * width * (turn + 1) and u["bad"] == u["active"] == 0, u
    assert u["finished"] + len(closed) == u["models"]
    assert len(closed) == sum(targets) + args.interrupted
    args.interrupted = len(closed)
    assert details["busy"] == details["inflight"] == details["running"] == 0
    assert not any(trace[k] for k in ("queued", "unsaved", "retries", "flights", "busy", "pending"))
    if args.live or args.trace_fixture:
        if args.trace_socket_idle is not None:
            assert trace["socket_idle_s"] == args.trace_socket_idle, "Worker did not apply --trace-socket-idle"
        assert trace["runs"] == width and all(m["ack"])
        assert all(r.get("cancel_saved", 0) >= 0 for r in results)
        counts = trace["counts"]
        assert counts["echo"] == counts["applied"] == trace["patches"] and not counts["rejected"]
    return ids, wave


def platform_config():
    from timbal.state.config_loader import resolve_platform_config

    config = resolve_platform_config()
    assert config and config.subject and str(config.subject.app_id) == os.environ["TIMBAL_APP_ID"]
    return config


async def verify(samples):
    from timbal.state.context import RunContext
    from timbal.state.tracing.providers.platform import PlatformTracingProvider as Platform

    config = platform_config()
    results = Counter()
    pending = asyncio.Semaphore(4)

    async def check(turn, run, stop):
        async with pending:
            trace = await Platform.get_strict(
                RunContext(platform_config=config, parent_id=run, tracing_provider=Platform)
            )
            assert trace and trace._root_call_id
            root = trace[trace._root_call_id]
            status = root.status["code"] if root.status else "missing"
            results[status] += 1
            assert root.t1 is not None and status == ("cancelled" if stop else "success")
            assert len(trace.get_path("history_stress.lookup")) == 2
            models = trace.get_path("history_stress.llm")
            assert len(models) == 3
            for i, span in enumerate(models):
                assert json.dumps(span.input["messages"]).count("ledger-") == 2 * turn + i

    try:
        await asyncio.gather(*(check(*sample) for sample in samples))
    finally:
        await Platform.flush()
    print("verified", dict(results), flush=True)  # noqa: T201
    return results


async def check_pages(replay, clients):
    """Check all event payloads, page boundaries and cursors after memory sampling."""
    elapsed = []
    pages = []
    start = time.monotonic()

    async def reader(client, items):
        for run, (expected, digest) in items:
            checksum = hashlib.sha256()
            cursor = 0
            before = time.monotonic()
            while True:
                result = (
                    (await client.get(f"/runs/{run}/events", params={"after": cursor, "limit": 31}))
                    .raise_for_status()
                    .json()
                )
                assert not result["expired"] and result["run_id"] == run
                rows = result["events"]
                assert len(rows) == min(31, expected - cursor)
                pages.append(len(rows))
                for row in rows:
                    cursor += 1
                    assert row["seq"] == cursor
                    checksum.update(json.dumps(row["data"]).encode("ascii"))
                    checksum.update(b"\n")
                assert result["next_cursor"] == cursor
                assert result["done"] == (cursor == expected)
                if result["done"]:
                    break
            assert cursor == expected and checksum.digest() == digest
            elapsed.append(time.monotonic() - before)

    items = list(replay.items())
    await asyncio.gather(*(reader(c, items[i :: len(clients)]) for i, c in enumerate(clients)))
    return dict(
        jobs=len(items),
        pages=len(pages),
        events=sum(pages),
        seconds=round(time.monotonic() - start, 3),
        per_job_ms=ms(elapsed),
    )


async def run(args):
    args.replay = {} if args.check_replay else None
    opts = SimpleNamespace(
        target=args.target,
        route="local",
        diagnose=False,
        retention=None,
        tracing="platform" if args.live or args.trace_fixture else "memory",
        trace_fixture=args.trace_fixture,
        ack_mode=args.ack_mode,
        ack_limit=args.ack_limit,
        trace_socket_profile=args.trace_socket_profile,
        trace_socket_idle=args.trace_socket_idle,
        history_bytes=args.size,
        dedup=args.dedup,
        pace_buffered_saves=args.pace_buffered_saves,
        cancel_profile=args.cancel_profile,
    )
    args.interrupted = 0
    waves = []
    picks = []
    with tempfile.TemporaryDirectory() as temp:
        home = Path(temp)
        async with (
            fixture(home, args.fixture_keepalive) as upstream,
            worker(opts, home, str(upstream.base_url).rstrip("/")) as (proc, _, control),
            contextlib.AsyncExitStack() as stack,
        ):
            clients = [
                await stack.enter_async_context(
                    httpx.AsyncClient(base_url=control.base_url, trust_env=False, timeout=120)
                )
                for _ in range(min(args.width, 16))
            ]
            options = {"limits": httpx.Limits(max_keepalive_connections=0)} if args.fresh_cancel else {}
            canceller = await stack.enter_async_context(
                httpx.AsyncClient(base_url=control.base_url, trust_env=False, timeout=90, **options)
            )
            (await control.get("/__stress")).raise_for_status()
            baseline = round(proc.memory_info().rss / 2**20, 2)
            for t in range(args.turns * args.cycles):
                if t % args.turns == 0:
                    parents = [None] * args.width
                parents, wave = await run_wave(args, t, parents, proc, control, upstream, clients, canceller)
                waves.append(wave)
                for i in range(args.width):
                    if i < 4 or parents[i][-5] == "1":
                        picks.append((t % args.turns, parents[i], parents[i][-5] == "1"))
            await asyncio.sleep(args.idle)
            idle = (await control.get("/__stress")).raise_for_status().json()
            idle["rss_mib"] = round(proc.memory_info().rss / 2**20, 2)
            if args.check_replay:
                storage = (await control.get("/__replay")).raise_for_status().json()
                storage["rss_mib"] = round(proc.memory_info().rss / 2**20, 2)
                assert storage["jobs"] == len(args.replay) == args.turns * args.cycles * args.width
                assert storage["logical"] == idle["replay_bytes"]
                storage["verification"] = await check_pages(args.replay, clients)
                assert storage["verification"]["events"] == storage["events"]
                idle["replay_storage"] = storage
                print("replay", storage, flush=True)  # noqa: T201
    checks = await verify(picks) if args.live else {}
    args.output.write_text(
        json.dumps(
            dict(
                width=args.width,
                cycles=args.cycles,
                size=args.size,
                dedup=args.dedup,
                live=args.live,
                trace_fixture=args.trace_fixture,
                ack_mode=args.ack_mode,
                ack_limit=args.ack_limit,
                cancel_profile=args.cancel_profile,
                trace_socket_profile=args.trace_socket_profile,
                trace_socket_idle=args.trace_socket_idle,
                warm_cancel=args.warm_cancel,
                fresh_cancel=args.fresh_cancel,
                pace_buffered_saves=args.pace_buffered_saves,
                start_mib=baseline,
                waves=waves,
                idle=idle,
                idle_seconds=args.idle,
                fixture_keepalive=args.fixture_keepalive,
                checked=checks,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check-replay",
        action="store_true",
        help="Measure retained replay storage and compare every page to the SSE stream after idle",
    )
    p.add_argument(
        "--cycles", type=int, default=1, help="Start fresh conversations on the same worker after each set of turns"
    )
    p.add_argument(
        "--profile-turn",
        type=int,
        action="append",
        default=[],
        help="Profile a one-based worker wave with cProfile. Repeatable. Run separately from latency measurements.",
    )
    p.add_argument(
        "--cancel-profile",
        choices=["stages", "dispatch", "callbacks"],
        help="Time cancellation across processes, optionally sampling worker callbacks",
    )
    sockets = p.add_mutually_exclusive_group()
    sockets.add_argument(
        "--fresh-cancel",
        action="store_true",
        help="Disable keep-alive only on the driver client that sends cancellations",
    )
    sockets.add_argument(
        "--warm-cancel",
        action="store_true",
        help="Prime cancel-client sockets before timed waves to isolate connection setup",
    )
    p.add_argument(
        "--trace-socket-profile",
        action="store_true",
        help="Count HTTP/1.1 trace reuse and retirement in httpcore 1.0.9",
    )
    p.add_argument("--trace-socket-idle", type=float, help="Override TIMBAL_TRACE_SOCKET_IDLE_SECS for this worker")
    p.add_argument(
        "--ack-mode",
        choices=("fifo", "priority", "protected", "terminal", "adaptive"),
        help="Time trace barriers and optionally prioritize cancelled runs in this benchmark worker",
    )
    p.add_argument(
        "--ack-limit",
        type=int,
        default=128,
        help="Admission threshold for queued PATCHes. Bypassed requests still count toward it",
    )
    p.add_argument("--target", type=Path)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--size", type=int, default=12288)
    p.add_argument("--output", type=Path)
    p.add_argument("--dedup", action="store_true")
    p.add_argument("--pace-buffered-saves", action="store_true", help="Opt into background trace pacing with --dedup")
    tracing = p.add_mutually_exclusive_group()
    tracing.add_argument(
        "--trace-fixture",
        action="store_true",
        help="Acknowledge PATCHes on loopback with 200 ms delay. Requires cache hits for all parent reads.",
    )
    tracing.add_argument("--live", action="store_true", help="Write persistent traces to the selected platform app")
    p.add_argument("--idle", type=float, default=12)
    p.add_argument("--fixture-keepalive", type=int, default=5, help="Loopback model server idle timeout in seconds")
    p.add_argument("--fixture", type=int, help=argparse.SUPPRESS)
    options = p.parse_args()
    if options.fixture:
        uvicorn.run(
            Fixture(),
            timeout_keep_alive=options.fixture_keepalive,
            host="127.0.0.1",
            port=options.fixture,
            log_level="error",
            lifespan="off",
        )
    else:
        if not __debug__ or not options.target or not options.output or options.output.exists():
            p.error("Use --target and a new --output with assertions enabled")
        if not (options.target / "timbal").is_dir():
            p.error("Expected --target containing the SDK-free timbal installation")
        if options.live and not os.getenv("TIMBAL_APP_ID"):
            p.error("Set the test TIMBAL_APP_ID")
        if options.ack_limit < 1 or (options.ack_mode and not (options.live or options.trace_fixture)):
            p.error("Acknowledgement probes require platform tracing and a positive limit")
        if options.trace_socket_idle is not None and (
            not math.isfinite(options.trace_socket_idle) or options.trace_socket_idle < 0
        ):
            p.error("--trace-socket-idle requires a finite, non-negative number of seconds")
        if (options.trace_socket_profile or options.trace_socket_idle is not None) and not (
            options.live or options.trace_fixture
        ):
            p.error("Trace socket options require --live or --trace-fixture")
        if options.pace_buffered_saves and not options.dedup:
            p.error("--pace-buffered-saves requires --dedup")
        if options.cycles < 1:
            p.error("Expected positive --cycles")
        if not (1 <= options.turns <= 16 and 1 <= options.width <= 65536 and options.size > 0):
            p.error("Expected 1–16 turns, 1–65536 conversations and positive tool result size")
        if any(t < 1 or t > options.turns * options.cycles for t in options.profile_turn):
            p.error("--profile-turn must identify a wave in this run")
        if options.live:
            platform_config()
        elif options.dedup and not options.trace_fixture:
            p.error("--dedup requires --live or --trace-fixture")
        asyncio.run(run(options))
