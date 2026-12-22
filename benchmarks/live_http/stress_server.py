"""Stress one SDK-free Timbal worker over TCP. Defaults to loopback upstreams."""

import argparse
import asyncio
import contextlib
import json
import math
import os
import socket
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import httpx
import psutil
import uvicorn
from bench_server import check_output, credentials, elapsed, ready
from httpx_sse import aconnect_sse
from starlette.requests import Request
from starlette.responses import StreamingResponse
from stress_diagnostics import Trace, analyze, os_error, pool_summary, separate_process, summarize, track_peer

WORKER = Path(__file__).with_name("stress_worker.py").resolve()
MODELS = ("openai/gpt-4.1-mini", "anthropic/claude-haiku-4-5")
MODES = ("run", "stream", "cancel", "drop", "stream", "cancel", "run", "stream")


def frames(anthropic, model, pieces):
    """Minimal real SSE framing. One unique answer per upstream TCP request."""
    if anthropic:
        yield {"type": "message_start", "message": {"id": "m", "model": model, "usage": {"input_tokens": 10}}}
        yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        for text in pieces:
            yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}
        yield {"type": "content_block_stop", "index": 0}
        yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": len(pieces)}}
        yield {"type": "message_stop"}
    else:
        item = {"type": "message", "id": "m"}
        yield {"type": "response.created", "response": {"model": model}}
        yield {"type": "response.output_item.added", "item": item}
        yield {"type": "response.content_part.added", "item_id": "m", "part": {"type": "output_text", "text": ""}}
        for text in pieces:
            yield {"type": "response.output_text.delta", "item_id": "m", "delta": text}
        yield {"type": "response.output_item.done", "item": item}
        usage = {"input_tokens": 10, "output_tokens": len(pieces), "total_tokens": 10 + len(pieces)}
        yield {"type": "response.completed", "response": {"model": model, "status": "completed", "usage": usage}}


class Upstream:
    def __init__(self, chunks, *, delay=0.008):
        self.chunks = chunks
        self.delay = delay
        self._peers = set()
        self.started = self.active = self.peak = self.interrupted = 0

    def counters(self):
        return dict(
            started=self.started,
            active=self.active,
            peak=self.peak,
            interrupted=self.interrupted,
            chunks=self.chunks,
            connections=len(self._peers),
        )

    async def __call__(self, scope, receive, send):
        self._peers.add(scope["client"])
        request = Request(scope, receive)
        data = await request.json()
        run_id = request.headers["x-timbal-run-id"]
        assert request.url.path in ("/v1/messages", "/v1/responses")
        anthropic = request.url.path == "/v1/messages"
        assert data["stream"] and data["model"] == MODELS[int(anthropic)].split("/")[1]
        slow = "250" in (data["messages"] if anthropic else data["input"])[-1]["content"][0]["text"]

        async def generate():
            self.started += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            finished = False
            try:
                pieces = [run_id] + [" ok"] * self.chunks
                for event in frames(anthropic, data["model"], pieces):
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    if event["type"] in ("content_block_delta", "response.output_text.delta"):
                        await asyncio.sleep(0.1 if slow else self.delay)
                finished = True
            finally:
                self.active -= 1
                self.interrupted += int(not finished)

        await StreamingResponse(generate(), media_type="text/event-stream")(scope, receive, send)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.asynccontextmanager
async def worker(args, home, upstream):
    port = free_port()
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONPATH": str(args.target.resolve()),
        "STRESS_PORT": str(port),
    }
    if size := getattr(args, "history_bytes", 0):
        if getattr(args, "cancel_profile", False):
            env["STRESS_CANCEL_PROFILE"] = args.cancel_profile
        if getattr(args, "pace_buffered_saves", False):
            env["STRESS_PACE_BUFFERED"] = "1"
        if getattr(args, "trace_socket_profile", False):
            env["STRESS_TRACE_SOCKET_PROFILE"] = "1"
        if getattr(args, "trace_socket_idle", None) is not None:
            env["TIMBAL_TRACE_SOCKET_IDLE_SECS"] = str(args.trace_socket_idle)
        if getattr(args, "ack_mode", None):
            env["STRESS_ACK"] = args.ack_mode
            env["STRESS_ACK_LIMIT"] = str(args.ack_limit)
        env["STRESS_HISTORY_BYTES"] = str(size)
        env["STRESS_DEDUP"] = str(int(args.dedup))
    if args.diagnose:
        env["PYTHONPATH"] += os.pathsep + str(WORKER.parent)
        env["STRESS_DIAGNOSTICS"] = "1"
        if args.worker_extra:
            env["PYTHONPATH"] += os.pathsep + str(args.worker_extra.resolve())
        env["STRESS_HTTP"] = args.http
        env["STRESS_LOOP"] = args.loop
        if args.trace_pool:
            env["STRESS_POOL"] = "1"
        if args.trace_pauses:
            env["STRESS_PAUSES"] = "1"
        if args.trace_allocations:
            env["STRESS_ALLOCATIONS"] = "1"
        if args.trace_stream_objects:
            env["STRESS_STREAM_OBJECTS"] = "1"
        if args.trace_sockets:
            env["STRESS_SOCKETS"] = "1"
        env["STRESS_KEEPALIVE"] = str(args.server_ttl)
        if args.profile:
            env["STRESS_PROFILE"] = str(args.profile.resolve())
    if args.retention is not None:
        env["STRESS_RETENTION"] = str(args.retention)
    if args.route == "local":
        env.update(
            OPENAI_API_KEY="test",
            ANTHROPIC_API_KEY="test",
            OPENAI_BASE_URL=upstream + "/v1",
            ANTHROPIC_BASE_URL=upstream,
        )
        if mode := getattr(args, "tracing", None):
            env["STRESS_TRACING"] = mode
            if mode == "platform" and getattr(args, "trace_fixture", False):
                assert upstream.startswith("http://127.0.0.1:")
                env.update(
                    TIMBAL_API_HOST="trace.invalid",
                    TIMBAL_API_KEY="test",
                    TIMBAL_ORG_ID="1",
                    TIMBAL_APP_ID="1",
                    STRESS_TRACE_FIXTURE=upstream,
                )
            elif mode == "platform":
                # Only this arm gets the selected profile. Model traffic stays on loopback.
                env["HOME"] = os.environ["HOME"]
                for key in ("TIMBAL_API_KEY", "TIMBAL_API_HOST", "TIMBAL_ORG_ID", "TIMBAL_APP_ID", "TIMBAL_PROFILE"):
                    if key in os.environ:
                        env[key] = os.environ[key]
        if upstream.startswith("https://"):
            env["SSL_CERT_FILE"] = str(home / "ca-bundle.pem")
    elif args.route == "direct":
        for model in MODELS:
            env.update(credentials(model, args.env_file))
    else:
        env["HOME"] = os.environ["HOME"]
        for key in ("TIMBAL_API_KEY", "TIMBAL_API_HOST", "TIMBAL_ORG_ID"):
            if key in os.environ:
                env[key] = os.environ[key]
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-SB",
        str(WORKER),
        cwd=home,
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base, trust_env=False, timeout=30) as control:
            await ready(control, process, "3.0.0b1")
            yield psutil.Process(process.pid), port, control
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 8)
            except TimeoutError:
                process.kill()
                await process.wait()


async def request(client, model, mode, args, pool, barrier):
    run_id = uuid4().hex
    tracing = getattr(args, "tracing", None)
    if tracing:
        args.run_ids.append(run_id)
    expected = run_id + " ok" * args.chunks if args.route == "local" else "TIMBAL OK"
    prompt = "Reply with exactly TIMBAL OK and nothing else."
    if mode == "cancel":
        prompt = "Print every integer from 1 to 250 separated by spaces. No prose."
    body = {"model": model, "prompt": prompt, "context": {"id": run_id}, "max_retries": 0}
    if pool is not None:
        # Distinct dummy credentials exercise independent cache entries on loopback.
        body["api_key"] = f"synthetic-{pool}"
    if args.trace_pool:
        start_ns = time.monotonic_ns()
    start = time.perf_counter()
    parts = []
    first = cancel_ms = last_text = None
    if mode == "run":
        response = await client.post("/run", json=body)
        response.raise_for_status()
        event = response.json()
    else:
        event = None
        cursor = 0
        async with aconnect_sse(client, "POST", "/stream", json=body) as source:
            source.response.raise_for_status()
            async for message in source.aiter_sse():
                cursor += 1
                event = message.json()
                assert int(message.id) == cursor and event["run_id"] == run_id
                if event["type"] != "DELTA":
                    continue
                item = event["item"]
                text = item.get("text") or item.get("text_delta")
                if not text:
                    continue
                parts.append(text)
                if tracing and len(parts) == args.chunks + 1:
                    last_text = elapsed(start)
                if first is None:
                    first = elapsed(start)
                    if args.trace_pool:
                        args.stream_times[run_id] = (
                            start_ns,
                            int(source.response.headers["x-bench-start"]),
                            time.monotonic_ns(),
                        )
                    if mode == "cancel":
                        if barrier is not None:
                            # Record first text before the rendezvous. No stream
                            # may cancel until every participant received text.
                            await asyncio.wait_for(barrier.wait(), 5)
                        stamp = time.perf_counter()
                        cancel = await client.post(f"/cancel/{run_id}")
                        cancel.raise_for_status()
                        assert cancel.status_code == 204
                        cancel_ms = elapsed(stamp)
                    elif mode == "drop":
                        break
        if mode == "cancel":
            assert cancel_ms is not None and not (event["type"] == "OUTPUT" and event["status"]["code"] == "success")
            return elapsed(start), first, cancel_ms
        if mode == "drop":
            assert first is not None
            # A disconnected reader must leave its job running and replayable.
            while True:
                page = await client.get(f"/runs/{run_id}/events", params={"after": cursor, "wait_ms": 1000})
                page.raise_for_status()
                replay = page.json()
                assert not replay["expired"] and replay["run_id"] == run_id
                for row in replay["events"]:
                    cursor += 1
                    assert row["seq"] == cursor
                    event = row["data"]
                    if event["type"] == "DELTA":
                        item = event["item"]
                        parts.append(item.get("text") or item.get("text_delta") or "")
                if replay["done"]:
                    break
        assert "".join(parts).strip() == expected
    assert event["run_id"] == run_id and any(k.startswith(model + ":output") for k in event["usage"])
    check_output(event, expected, True)
    duration = elapsed(start)
    if tracing:
        assert last_text is not None
        args.tails.append(round(duration - last_text, 3))
    return duration, first, None


async def exercise(args, process, port, control):
    trace = Trace()
    timings, windows = [], []
    first_text = []
    recovered_text = []
    samples, waves = [], []
    start = time.perf_counter()
    phase = "start"
    models = MODELS if args.provider == "both" else (MODELS[int(args.provider == "anthropic")],)

    async def sample():
        then = time.perf_counter()
        stamp = time.monotonic_ns()
        health = await control.get("/healthcheck")
        if args.diagnose:
            end = time.monotonic_ns()
            entered, sent = (int(health.headers[k]) for k in ("x-bench-start", "x-bench-send"))
            timings.append(
                [stamp, (end - stamp) / 1e6, (entered - stamp) / 1e6, (sent - entered) / 1e6, (end - sent) / 1e6]
            )
        health.raise_for_status()
        ms = elapsed(then)
        response = await control.get("/__stress")
        response.raise_for_status()
        sockets = [s for s in process.net_connections(kind="tcp") if s.laddr.port != port]
        row = dict(
            t=round(time.perf_counter() - start, 3),
            phase=phase,
            rss=round(process.memory_info().rss / 2**20, 2),
            fds=process.num_fds(),
            upstream=len(sockets),
            close_wait=sum(s.status == "CLOSE_WAIT" for s in sockets),
            health_ms=ms,
            **response.json(),
        )
        samples.append(row)
        return row

    async def monitor():
        while True:
            await asyncio.sleep(args.interval)
            await sample()

    async def one(client, model, mode, pool, delay, barrier):
        if delay:
            await asyncio.sleep(delay)
        try:
            async with asyncio.timeout(60):
                return await request(client, model, mode, args, pool, barrier)
        except Exception as exc:
            # Never include upstream messages or credentials.
            if (code := os_error(exc)) is not None:
                return f"{mode}:{type(exc).__name__}:errno={code}"
            tail = exc.__traceback__
            while tail.tb_next:
                tail = tail.tb_next
            return f"{mode}:{type(exc).__name__}:{tail.tb_lineno}"

    def load_client(count, keepalive=0):
        limits = httpx.Limits(
            max_connections=2 * count + 10, max_keepalive_connections=keepalive, keepalive_expiry=args.client_ttl
        )
        hooks = {"request": [trace.start], "response": [trace.response]} if args.diagnose else None
        return httpx.AsyncClient(
            base_url=control.base_url, trust_env=False, timeout=45, limits=limits, event_hooks=hooks
        )

    async def wave(n, modes, shared=None):
        nonlocal phase
        phase = f"load-{n}"
        pool = n if args.rotate and isinstance(n, int) else None
        start_ns = time.monotonic_ns()
        start_at = time.perf_counter()
        barrier = asyncio.Barrier(len(modes)) if args.cancel_together and isinstance(n, int) else None
        step = args.spread_ms / len(modes) / 1000 if isinstance(n, int) else 0
        async with contextlib.AsyncExitStack() as stack:
            clients = shared or [await stack.enter_async_context(load_client(len(modes)))]
            results = await asyncio.gather(
                *(
                    one(clients[i % len(clients)], models[i % len(models)], mode, pool, i * step, barrier)
                    for i, mode in enumerate(modes)
                )
            )
        wall = elapsed(start_at)
        if isinstance(n, int):
            windows.append((start_ns, time.monotonic_ns()))
        phase = f"drain-{n}"
        await asyncio.sleep(0.25)
        drained = await sample()
        valid = [r for r in results if isinstance(r, tuple)]
        if isinstance(n, int):
            first_text.extend(r[1] for r in valid if r[1] is not None)
            if args.recovery and modes[0] == "stream":
                recovered_text.extend(r[1] for r in valid if r[1] is not None)
        row = dict(
            wave=n,
            modes=Counter(modes),
            errors=Counter(r for r in results if isinstance(r, str)),
            wall_ms=wall,
            total_ms=summarize([r[0] for r in valid]),
            first_ms=summarize([r[1] for r in valid if r[1] is not None]),
            cancel_ms=summarize([r[2] for r in valid if r[2] is not None]),
        )
        waves.append(row)
        print(  # noqa: T201
            n,
            dict(row["errors"]),
            {
                k: drained[k]
                for k in ("rss", "jobs", "running", "inflight", "busy", "idle", "upstream", "close_wait", "tasks")
            },
            flush=True,
        )
        if drained["rss"] > 600:
            raise RuntimeError("Worker RSS exceeded 600 MiB")

    await sample()
    task = asyncio.create_task(monitor())
    try:
        await wave("warm", ["run", "run"])
        # Reuse downstream sockets in prolonged high-churn runs. Every
        # cancellation still forces a new upstream HTTP/1.1 connection.
        async with contextlib.AsyncExitStack() as stack:
            shared = []
            if args.reuse:
                count = math.ceil(args.concurrency / args.pools)
                for _ in range(args.pools):
                    shared.append(await stack.enter_async_context(load_client(count, 2 * count)))
            for n in range(args.waves):
                if args.recovery:
                    modes = ["stream" if n % 2 else "cancel"] * args.concurrency
                elif args.cancel_only or args.stream_only:
                    modes = ["cancel" if args.cancel_only else "stream"] * args.concurrency
                else:
                    modes = [MODES[(i + n) % len(MODES)] for i in range(args.concurrency)]
                await wave(n + 1, modes, shared)
                if task.done():
                    task.result()
                if waves[-1]["errors"] and args.stop_on_error:
                    break
        phase = "idle"
        await asyncio.sleep(args.cooldown)
        await sample()
        await wave("probe", ["run", "run"])
        phase = "settled"
        await asyncio.sleep(1)
        await sample()
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    report = {
        "route": args.route,
        "models": models,
        "spread_ms": args.spread_ms,
        "cancel_together": args.cancel_together,
        "stream_only": args.stream_only,
        "recovery": args.recovery,
        "first_text_ms": summarize(first_text),
        "reuse": args.reuse,
        "client_ttl": args.client_ttl,
        "pools": args.pools,
        "rotate": args.rotate,
        "waves": waves,
        "samples": samples,
        "concurrency": args.concurrency,
        "cooldown_s": args.cooldown,
        "interval_s": args.interval,
    }
    if args.recovery:
        report["recovered_first_text_ms"] = summarize(recovered_text)
    if args.diagnose:
        report["inline_provider"] = args.inline_provider
        report["fixed_rate"] = args.fixed_rate
        report["server_ttl"] = args.server_ttl
        report["trace_sockets"] = args.trace_sockets
        report["loop"] = args.loop
        report["http"] = args.http
        report["server"] = (await control.get("/__counts")).json()
        if args.trace_pool:
            report["pool_trace"] = pool_summary(report["server"].pop("pool"), args.stream_times, windows[0][1])
    return report, trace, windows, timings


def finish(args, report):
    samples, waves = report["samples"], report["waves"]
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(  # noqa: T201
        "summary",
        len(samples),
        "peak RSS",
        max(s["rss"] for s in samples),
        "all-phase driver health",
        summarize([s["health_ms"] for s in samples]),
        report.get("provider"),
    )
    if "timing" in report:
        t = report["timing"]
        print(  # noqa: T201
            "active health p95 ms",
            "independent",
            t["independent_ms"]["total"].get("p95"),
            "driver",
            t["driver_ms"]["total"].get("p95"),
            "I/O failures",
            t["failed_io"],
        )
    final = samples[-1]
    assert not any(w["errors"] for w in waves)
    assert final["clients"] == len(report["models"]) and final["proxy_clients"] == (
        2 if args.route == "platform" else 0
    )
    assert final["busy"] == final["running"] == final["inflight"] == final["close_wait"] == 0
    assert final["upstream"] <= 2
    idle = next(row for row in reversed(samples) if row["phase"] == "idle")
    if args.cooldown >= 11:
        assert idle["upstream"] == idle["clients"] == idle["inflight"] == idle["running"] == 0
    if args.cooldown >= idle["retention_s"] + 6:
        assert idle["jobs"] == idle["finished_ids"] == idle["events"] == 0
    if args.trace_stream_objects:
        assert report["server"]["stream_objects"]["tracked_with_trace"] > 0
    if args.diagnose:
        cancels = sum(w["modes"]["cancel"] for w in waves)
        assert report["server"].get("cancel", 0) == report["server"].get("cancel_204", 0) == cancels
        assert report["timing"]["cancel_samples"] == cancels
    if args.route == "local":
        assert report["provider"]["started"] == args.waves * args.concurrency + 4
        assert report["provider"]["interrupted"] == sum(w["modes"]["cancel"] for w in waves)
        assert report["provider"]["active"] == 0
        if args.cancel_together:
            assert report["provider"]["peak"] == args.concurrency


@contextlib.asynccontextmanager
async def provider_server(args, home):
    if args.route != "local":
        yield "", None
        return
    port = free_port()
    address = f"http://127.0.0.1:{port}"
    if args.diagnose and not args.inline_provider:
        async with separate_process("provider", port, home, args.chunks):
            yield address, None
        return
    upstream = Upstream(args.chunks)
    server = uvicorn.Server(uvicorn.Config(upstream, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError("Upstream failed to bind")
            await asyncio.sleep(0.01)
        yield address, upstream
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", choices=("local", "direct", "platform"), default="local")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--chunks", type=int, default=32)
    parser.add_argument("--cooldown", type=float, default=12)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--retention", type=float)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cancel-only", action="store_true")
    modes.add_argument("--recovery", action="store_true", help="Alternate immediate cancel and complete bursts")
    modes.add_argument("--stream-only", action="store_true", help="Read every stream through its final output")
    parser.add_argument("--pools", type=int, default=1, help="Number of persistent load-generator clients")
    parser.add_argument("--reuse", action="store_true", help="Reuse client TCP connections across load waves")
    parser.add_argument("--rotate", action="store_true", help="Rotate dummy loopback keys between waves")
    parser.add_argument(
        "--diagnose", action="store_true", help="Isolate provider and health reader, trace HTTP phases (local only)"
    )
    parser.add_argument(
        "--inline-provider", action="store_true", help="Share driver and provider loop during diagnostics"
    )
    parser.add_argument(
        "--fixed-rate",
        action="store_true",
        help="Send a health check every 20 ms even if previous probes are outstanding",
    )
    parser.add_argument(
        "--trace-sockets",
        action="store_true",
        help="Match client failures with Uvicorn h11 connection closures (loopback only)",
    )
    parser.add_argument("--server-ttl", type=int, default=5, help="Diagnostic worker HTTP keepalive in seconds")
    parser.add_argument("--worker-extra", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--loop", choices=("auto", "asyncio", "uvloop"), default="auto")
    parser.add_argument("--http", choices=("auto", "h11", "httptools"), default="auto")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop after the first wave with an error")
    parser.add_argument(
        "--client-ttl", type=float, default=5, help="HTTPX keepalive expiry in seconds in the generator"
    )
    parser.add_argument(
        "--spread-ms", type=float, default=0, help="Space out the launches in each numbered wave over this time"
    )
    parser.add_argument(
        "--cancel-together",
        action="store_true",
        help="Wait for first text from every client before cancelling on loopback",
    )
    parser.add_argument(
        "--trace-pauses",
        action="store_true",
        help="Correlate health requests with GC and job expiry in the diagnostic worker",
    )
    parser.add_argument(
        "--trace-allocations",
        action="store_true",
        help="Sample GC-tracked objects with --trace-pauses. Run separately because sampling distorts latency.",
    )
    parser.add_argument(
        "--trace-stream-objects",
        action="store_true",
        help="Profile live GC-tracked allocation sites once all clients see text. Run separately from timings.",
    )
    parser.add_argument("--trace-pool", action="store_true", help="Trace provider pool waits, contention and reuse")
    parser.add_argument("--provider", choices=("both", "openai", "anthropic"), default="both", help="Loopback workload")
    args = parser.parse_args()
    if args.recovery and (args.route != "local" or args.waves % 2):
        parser.error("--recovery requires pairs of cancel and complete bursts on loopback")
    if args.provider != "both" and args.route != "local":
        parser.error("--provider is loopback-only")
    if args.trace_pool:
        if not (args.diagnose and args.stream_only):
            parser.error("--trace-pool requires --diagnose --stream-only")
        args.stream_times = {}
    if args.trace_stream_objects and not (args.diagnose and args.cancel_together and args.waves == 1):
        parser.error("--trace-stream-objects requires --diagnose --cancel-together --waves 1")
    if args.trace_allocations and not args.trace_pauses:
        parser.error("--trace-allocations requires --trace-pauses")
    if args.cancel_together and (not args.cancel_only or args.route != "local"):
        parser.error("--cancel-together needs --cancel-only on loopback")
    if args.trace_pauses and not args.diagnose:
        parser.error("--trace-pauses requires --diagnose")
    if args.trace_sockets:
        if not args.diagnose or args.http == "httptools":
            parser.error("--trace-sockets needs --diagnose and h11")
        args.http = "h11"
    if args.server_ttl < 0 or (args.server_ttl != 5 and not args.diagnose):
        parser.error("--server-ttl requires --diagnose and a nonnegative value")
    if args.diagnose and args.route != "local":
        parser.error("--diagnose is loopback-only")
    if min(args.waves, args.concurrency, args.chunks, args.interval) <= 0 or args.cooldown < 0:
        parser.error("Use positive counts and sampling interval, and a nonnegative cooldown")
    if args.spread_ms < 0 or args.client_ttl < 0:
        parser.error("Use a nonnegative launch spread and client keepalive expiry")
    if not 1 <= args.pools <= args.concurrency or (args.pools > 1 and not args.reuse):
        parser.error("--pools requires --reuse and a count within the concurrency limit")
    if args.rotate and args.route != "local":
        parser.error("--rotate is loopback-only")
    if args.route != "local" and args.waves * args.concurrency > 100:
        parser.error("Use a smaller live run (at most 100 requests plus warm and final probes)")
    if (
        args.fixed_rate
        or args.inline_provider
        or args.worker_extra
        or args.profile
        or args.loop != "auto"
        or args.http != "auto"
    ) and not args.diagnose:
        parser.error("Use --diagnose for worker and isolation options")
    with tempfile.TemporaryDirectory() as home:
        async with provider_server(args, home) as (address, upstream):
            async with worker(args, home, address) as params:
                probe = "fixed" if args.fixed_rate else "health"
                monitor = separate_process(probe, params[1], home) if args.diagnose else contextlib.nullcontext()
                async with monitor:
                    with track_peer() if args.trace_sockets else contextlib.nullcontext():
                        report, trace, windows, timings = await exercise(args, *params)
        if args.route == "local":
            report["provider"] = (
                upstream.counters() if upstream else json.loads((Path(home) / "provider.json").read_text())
            )
        if args.diagnose:
            analyze(report, home, trace, windows, timings)
        finish(args, report)


if __name__ == "__main__":
    asyncio.run(main())
