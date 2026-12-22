"""Offline diagnostic for terminal trace acknowledgement. Run in a disposable process."""

import argparse
import asyncio
import contextlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import httpx
import psutil
from ack_probe import Window, first_text_overlap
from history_worker import history_agent
from stress_history import MODELS, Fixture, stream

now = time.monotonic


class Body(httpx.AsyncByteStream):
    """Stream ASGI frames immediately instead of buffering to EOF."""

    def __init__(self):
        self.queue = asyncio.Queue()
        self.headers = asyncio.get_running_loop().create_future()

    async def send(self, message):
        if message["type"] == "http.response.start":
            self.headers.set_result(message)
        else:
            assert message["type"] == "http.response.body"
            if message.get("body"):
                self.queue.put_nowait(message["body"])

    async def __aiter__(self):
        while (item := await self.queue.get()) is not None:
            yield item
        await self.task

    async def aclose(self):
        if not self.task.done():
            self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


async def call(app, request):
    scope = dict(
        type="http",
        asgi={"version": "3.0", "spec_version": "2.4"},
        http_version="1.1",
        method=request.method,
        scheme=request.url.scheme,
        path=request.url.path,
        raw_path=request.url.raw_path.split(b"?")[0],
        query_string=request.url.query,
        headers=request.headers.raw,
        client=("127.0.0.1", 1),
        server=(request.url.host, 80),
        root_path="",
    )
    pending = dict(type="http.request", body=await request.aread(), more_body=False)
    body = Body()

    async def receive():
        nonlocal pending
        if pending is None:
            await asyncio.Event().wait()
        item, pending = pending, None
        return item

    async def invoke():
        try:
            await app(scope, receive, body.send)
        finally:
            if not body.headers.done():
                body.headers.set_result(None)
            body.queue.put_nowait(None)

    body.task = asyncio.create_task(invoke())
    try:
        headers = await body.headers
        if not headers:
            await body.task
            raise RuntimeError("Missing response")
        return httpx.Response(headers["status"], headers=headers["headers"], stream=body)
    except BaseException:
        await body.aclose()
        raise


def p95(items):
    return round(sorted(items)[math.ceil(len(items) * 0.95) - 1] * 1000, 2) if items else None


class Sink:
    def __init__(self, opts, folder):
        self.opts = opts
        self.folder = folder
        self.window = Window(opts.limit, opts.mode)
        self.free = 0
        self.history = defaultdict(list)
        self.barriers = {}

    async def patch(self, req):
        from timbal.state import get_run_context

        ctx = get_run_context()
        run = ctx.id
        assert run == req.url.path.split("/")[-1] and req.method == "PATCH"
        seq = req.headers["x-timbal-snapshot"]
        turn = int(run[-7:-5], 16) + 1
        start = now()
        raw = await req.aread()
        prior = self.history[run]
        previous_s = prior[-1]["ack"] - prior[-1]["sent"] if prior else 0
        async with self.window.slot(ctx, not prior, previous_s):
            sent = now()
            rate = self.opts.slow_rate if turn == self.opts.slow_turn else self.opts.rate
            # A shared serial link and independent request/response delay.
            self.free = max(self.free, sent) + (len(raw) / (2**20 * rate) if rate else 0)
            await asyncio.sleep(max(0, self.free + self.opts.delay - sent))
            (self.folder / run).write_bytes(raw)
            prior = self.history[run]
            assert not prior or (int(seq) > prior[-1]["seq"] and prior[-1]["ack"] <= start)
            prior.append(
                dict(
                    start=start,
                    sent=sent,
                    ack=now(),
                    seq=int(seq),
                    size=len(raw),
                    encoding=req.headers.get("content-encoding"),
                )
            )
        return httpx.Response(
            204,
            headers={"x-timbal-snapshot": seq, "x-timbal-snapshot-applied": "true", "accept-encoding": "gzip, zstd"},
        )

    def verify(self, run, turn, stop):
        import zstandard

        body = (self.folder / run).read_bytes()
        if self.history[run][-1]["encoding"] == "zstd":
            body = zstandard.ZstdDecompressor().decompress(body)
        trace = json.loads(body)["trace"]
        assert isinstance(trace, list)
        root = next(v for v in trace if not v.get("parent_call_id"))
        assert root["t1"] and root["status"]["code"] == ("cancelled" if stop else "success")
        models = [v for v in trace if v["path"] == "history_stress.llm"]
        assert len(models) == 3 and sum(v["path"] == "history_stress.lookup" for v in trace) == 2
        for i, v in enumerate(models):
            assert json.dumps(v["input"]["messages"]).count("ledger-") == 2 * turn + i


async def run(opts, folder):
    os.environ.update(
        TIMBAL_LOG_LEVEL="CRITICAL",
        TIMBAL_LOG_EVENTS="",
        TIMBAL_RUNNABLE=f"{Path(__file__).resolve()}::agent",
        STRESS_PACE_BUFFERED="1",
        STRESS_DEDUP="1",
        TIMBAL_API_KEY="test",
        TIMBAL_API_HOST="trace.invalid",
        TIMBAL_APP_ID="1",
        TIMBAL_ORG_ID="1",
        TIMBAL_TRACE_SOCKET_IDLE_SECS="15",
        OPENAI_API_KEY="test",
        ANTHROPIC_API_KEY="test",
        OPENAI_BASE_URL="http://model.invalid/v1",
        ANTHROPIC_BASE_URL="http://model.invalid",
    )
    from timbal.server.http import create_app
    from timbal.server.jobs import JobStore
    from timbal.state.tracing import uploads
    from timbal.state.tracing.providers import platform
    from timbal.state.tracing.providers.platform import PlatformTracingProvider as Provider

    app = create_app()
    app.state.runnable = history_agent(Provider, 12288)
    store = app.state.job_store = JobStore(retain_tasks=False, share_trace_pool=True)
    fx = Fixture()
    sink = Sink(opts, folder)
    original = uploads.write_through

    async def marked(run_context, *args, **kwargs):
        if platform._ended(run_context):
            sink.barriers.setdefault(run_context.id, now())
        return await original(run_context, *args, **kwargs)

    uploads.write_through = marked

    async def route(_transport, request):
        if request.url.host == "server.invalid":
            return await call(app, request)
        if request.url.host == "model.invalid":
            return await call(fx, request)
        if request.url.host == "trace.invalid":
            return await sink.patch(request)
        raise AssertionError("Unexpected destination")

    httpx.AsyncHTTPTransport.handle_async_request = route
    proc = psutil.Process()
    mem = []

    async def sample():
        while True:
            mem.append(proc.memory_info().rss / 2**20)
            await asyncio.sleep(0.025)

    watcher = asyncio.create_task(sample())
    packer = asyncio.create_task(store.pack_finished())
    groups = []
    parents = [None] * opts.width
    checks = []
    async with httpx.AsyncClient(base_url="http://server.invalid", trust_env=False) as client:
        for t in range(opts.turns):
            stops = [(t % 2 == 1 and t + 1 < opts.turns and i % 8 in (0, 3)) for i in range(opts.width)]
            ids = [uuid4().hex[:-7] + f"{t:02x}{int(stop)}{i:04x}" for i, stop in enumerate(stops)]
            start = now()
            async with asyncio.timeout(90):
                results = await asyncio.gather(
                    *(
                        stream(client, client, k, MODELS[i % 2], parents[i], stops[i], None, None)
                        for i, k in enumerate(ids)
                    )
                )
            elapsed = now() - start
            assert not fx.live and not fx.bad and sum(fx.steps.values()) == opts.width * (t + 1) * 3
            times = defaultdict(list)
            for k, r, stop in zip(ids, results, stops, strict=True):
                checks.append((k, t, stop))
                logs = sink.history[k]
                last = logs[-1]
                end = store._jobs[k].finished_at
                assert last["ack"] <= end
                times["first"].append(r["first"])
                times["wall"].append(r["wall"])
                times["first_ack"].append(logs[0]["ack"] - start)
                if not stop:
                    times["success"].append(r["wall"])
                    continue
                cancel = r["cancel_at"]
                barrier = sink.barriers[k]
                assert cancel <= barrier <= last["start"] and last["ack"] <= cancel + r["cancel_eof"]
                times["disconnect"].append(fx.closed[k] - cancel)
                times["to_barrier"].append(barrier - cancel)
                times["previous"].append(max(0, logs[-2]["ack"] - barrier) if len(logs) > 1 else 0)
                times["before_patch"].append(last["start"] - barrier)
                times["queued"].append(last["sent"] - last["start"])
                times["request"].append(last["ack"] - last["sent"])
                times["saved"].append(last["ack"] - cancel)
                times["close"].append(r["cancel_eof"] - (last["ack"] - cancel))
                times["eof"].append(r["cancel_eof"])
            row = dict(
                turn=t + 1,
                elapsed=round(elapsed, 3),
                peak_rss=round(max(mem), 2),
                patches=sum(len(sink.history[k]) for k in ids),
                mib=round(sum(x["size"] for k in ids for x in sink.history[k]) / 2**20, 3),
                p95_ms={k: p95(v) for k, v in times.items()},
            )
            row["overlap"] = first_text_overlap(results, [sink.history[k] for k in ids], ready="start", sent="sent")
            print(row, flush=True)  # noqa: T201
            row["samples_ms"] = {k: [round(1000 * v, 3) for v in vs] for k, vs in times.items()}
            groups.append(row)
            parents = ids
    watcher.cancel()
    packer.cancel()
    await asyncio.gather(watcher, packer, return_exceptions=True)
    assert not await Provider.flush()
    assert not Provider._unsaved and not Provider._flights and not uploads.pending_runs()
    assert not sink.window.active and not sink.window.pending
    assert len(fx.closed) == sum(stop for _, _, stop in checks)
    for check in checks:
        sink.verify(*check)
    out = dict(peak_model=fx.peak, jobs=len(checks), cancelled=len(fx.closed), verified=len(checks), waves=groups)
    out["conditions"] = {k: v for k, v in vars(opts).items() if k != "output"}
    opts.output.write_text(json.dumps(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--rate", type=float, default=2.8)
    parser.add_argument("--slow-rate", type=float, default=0.6)
    parser.add_argument("--slow-turn", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.12)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--mode", choices=("fifo", "protected", "priority", "terminal", "adaptive"), default="fifo")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Use a fresh output file and enable assertions")
    if args.limit < 1 or args.width < 1 or args.width > 65536 or not 1 <= args.turns <= 16:
        parser.error("Use a positive limit, 1–65536 conversations and 1–16 turns")
    if any(not math.isfinite(x) or x < 0 for x in (args.rate, args.slow_rate, args.delay)):
        parser.error("Rates and delay must be finite and nonnegative")
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(run(args, Path(tmp)))
