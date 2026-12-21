"""Sustained loopback streams on one SDK-free production-lifespan HTTP worker."""

import argparse
import asyncio
import contextlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import uvicorn
from starlette.responses import JSONResponse
from stress_diagnostics import summarize
from stress_server import MODELS, Upstream, free_port, request, worker

MODES = ("stream", "cancel", "stream", "drop", "stream", "stream", "cancel", "stream")
MIB = 1024**2


def serve_fixture(port, chunks):
    # The same 100 ms cadence for both providers, including cancellation cases.
    fixture = Upstream(chunks, delay=0.1)

    async def app(scope, receive, send):
        if scope["path"] == "/counts":
            await JSONResponse(fixture.counters())(scope, receive, send)
        else:
            await fixture(scope, receive, send)

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", lifespan="off")


@contextlib.asynccontextmanager
async def upstream(home, chunks):
    port = free_port()
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--fixture",
        str(port),
        "--chunks",
        str(chunks),
        env={"PATH": os.environ["PATH"], "HOME": str(home), "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
            async with asyncio.timeout(20):
                while True:
                    if child.returncode is not None:
                        raise RuntimeError("Fixture exited")
                    try:
                        (await client.get("/counts")).raise_for_status()
                        break
                    except httpx.ConnectError:
                        await asyncio.sleep(0.05)
            yield client
    finally:
        if child.returncode is None:
            child.terminate()
            try:
                await asyncio.wait_for(child.wait(), 10)
            except TimeoutError:
                child.kill()
                await child.wait()


async def run(args, file, fixture, process, port, control):
    totals, failures = Counter(), Counter()
    latency = {key: [] for key in ("first", "cancel", "health")}
    start = time.monotonic()

    def emit(**fields):
        row = dict(t=round(time.monotonic() - start, 3), **fields)
        print(json.dumps(row, separators=(",", ":")), file=file, flush=True)

    async def sample(phase):
        stats = (await control.get("/__stress")).raise_for_status().json()
        counts = (await fixture.get("/counts")).raise_for_status().json()
        if (stats["retention_s"], stats["max_events"], stats["max_bytes"]) != (300, 50_000, 32 * MIB):
            raise RuntimeError("Check production defaults before comparing this run")
        sockets = [s for s in process.net_connections(kind="tcp") if s.laddr.port != port]
        rss = round(process.memory_info().rss / MIB, 2)
        emit(
            phase=phase,
            rss=rss,
            fds=process.num_fds(),
            upstream=len(sockets),
            close_wait=sum(s.status == "CLOSE_WAIT" for s in sockets),
            provider={k: counts[k] for k in ("active", "peak", "started", "interrupted")},
            totals=dict(totals),
            failures=dict(failures),
            ms={k: summarize(v) for k, v in latency.items()},
            **stats,
        )
        for group in latency.values():
            group.clear()
        if rss > 2048:
            raise RuntimeError("Worker RSS exceeded 2 GiB")
        return stats, counts, sockets

    async def monitor():
        next_sample = time.monotonic() + args.interval
        while True:
            await asyncio.sleep(1)
            then = time.monotonic()
            response = await control.get("/healthcheck")
            if response.status_code != 204:
                failures["health"] += 1
            latency["health"].append(round(1000 * (time.monotonic() - then), 3))
            if time.monotonic() >= next_sample:
                await sample("load")
                next_sample += args.interval

    async def slot(i, client, deadline):
        model = MODELS[i % len(MODELS)]
        seq = (i // 2) % len(MODES)
        while time.monotonic() < deadline:
            mode = MODES[seq]
            seq = (seq + 1) % len(MODES)
            try:
                async with asyncio.timeout(60):
                    _, first, cancel = await request(client, model, mode, args, None, None)
                totals[mode] += 1
                latency["first"].append(first)
                if cancel is not None:
                    latency["cancel"].append(cancel)
            except Exception as exc:
                failures[f"{mode}:{type(exc).__name__}"] += 1
                if failures.total() >= 128:
                    raise RuntimeError("Too many request failures") from exc
                await asyncio.sleep(0.25)

    async def probes():
        await asyncio.gather(*(request(control, model, "run", args, None, None) for model in MODELS))

    emit(
        phase="config",
        pid=process.pid,
        clients_target=args.concurrency,
        seconds=args.seconds,
        chunks=args.chunks,
        interval=args.interval,
        cooldown=args.cooldown,
        unix_start=time.time(),
    )
    await sample("start")
    await probes()
    await sample("warm")
    async with contextlib.AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url=control.base_url,
                    trust_env=False,
                    timeout=45,
                    limits=httpx.Limits(max_keepalive_connections=16, max_connections=48),
                )
            )
            for _ in range(16)
        ]
        deadline = time.monotonic() + args.seconds
        async with asyncio.TaskGroup() as group:
            probe = group.create_task(monitor())
            slots = [group.create_task(slot(i, clients[i % len(clients)], deadline)) for i in range(args.concurrency)]
            await asyncio.gather(*slots)
            probe.cancel()

    await asyncio.sleep(0.5)
    _, counts, _ = await sample("drained")
    end = time.monotonic() + args.cooldown
    while time.monotonic() < end:
        await asyncio.sleep(min(args.interval, end - time.monotonic()))
        stats, _, sockets = await sample("idle")
    await probes()
    await sample("probe")
    assert not failures, failures
    assert counts["started"] == totals.total() + 2 and counts["interrupted"] == totals["cancel"], counts
    assert counts["active"] == 0
    if args.cooldown >= 310:
        assert not sockets
        assert all(stats[k] == 0 for k in ("jobs", "events", "finished_ids", "clients", "inflight", "running", "pools"))
    emit(phase="passed", totals=dict(totals))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--chunks", type=int, default=100)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--cooldown", type=int, default=315)
    parser.add_argument("--fixture", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture:
        await asyncio.to_thread(serve_fixture, args.fixture, args.chunks)
        return
    if (
        not args.target
        or not args.output
        or min(args.seconds, args.concurrency, args.chunks, args.interval, args.cooldown) < 1
    ):
        parser.error("Provide --target and a new --output path and use positive parameters")
    args.route = "local"
    args.trace_pool = False
    options = SimpleNamespace(target=args.target, route="local", retention=None, diagnose=False)
    with args.output.open("x") as file, tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        async with (
            upstream(home, args.chunks) as fixture,
            worker(options, home, str(fixture.base_url).rstrip("/")) as state,
        ):
            await run(args, file, fixture, *state)


if __name__ == "__main__":
    asyncio.run(main())
