"""Measure HTTP streaming costs of off, in-process and live platform tracing."""

import argparse
import asyncio
import json
import os
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx
from stress_diagnostics import separate_process, summarize
from stress_server import MODELS, free_port, request, worker


async def verify(ids):
    # The driver is a separate process with no worker trace cache. Validate terminal roots after timing.
    from timbal.state.config_loader import resolve_platform_config
    from timbal.state.context import RunContext
    from timbal.state.tracing.providers.platform import (
        PlatformTracingProvider as Platform,
    )

    config = resolve_platform_config()
    assert config and config.subject and config.subject.app_id
    try:
        for run_id in ids:
            ctx = RunContext(platform_config=config, parent_id=run_id, tracing_provider=Platform)
            trace = await Platform.get_strict(ctx)
            assert trace and trace._root_call_id
            spans = trace.model_dump()
            root = next(span for span in spans if span["parent_call_id"] is None)
            assert root["t1"] is not None and root["status"]["code"] == "success"
            assert len(spans) >= 2 and run_id in json.dumps(spans)
    finally:
        await Platform.flush()
    return len(ids)


async def exercise(opts, home, upstream, width, waves):
    async with (
        worker(opts, home, upstream) as (proc, _, control),
        AsyncExitStack() as stack,
    ):
        clients = [
            await stack.enter_async_context(httpx.AsyncClient(base_url=control.base_url, trust_env=False, timeout=90))
            for _ in range(min(16, width))
        ]

        def rss():
            return round(proc.memory_info().rss / 2**20, 3)

        async def sample():
            r = (await control.get("/__stress")).raise_for_status().json()
            trace = r.pop("trace")
            latencies = trace.pop("patch_ms")
            trace.update(patches=len(latencies), patch_ms=summarize(latencies))
            return dict(rss_mib=rss(), trace=trace, **r)

        def cpu():
            t = proc.cpu_times()
            return t.system + t.user

        async def monitor(samples):
            while True:
                samples.append(rss())
                await asyncio.sleep(0.025)

        baseline = await sample()
        assert baseline["clients"] == baseline["jobs"] == 0
        batches = []
        check = []
        for n in range(waves):
            opts.run_ids = []
            opts.tails = []
            samples = []
            watch = asyncio.create_task(monitor(samples))
            before = cpu()
            start = time.perf_counter()
            try:
                results = await asyncio.gather(
                    *(
                        request(
                            clients[i % len(clients)],
                            MODELS[i % 2],
                            "stream",
                            opts,
                            None,
                            None,
                        )
                        for i in range(width)
                    )
                )
                elapsed = time.perf_counter() - start
                used = cpu() - before
            finally:
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
            after = await sample()
            trace = after["trace"]
            print(  # noqa: T201
                opts.tracing,
                n + 1,
                round(elapsed, 3),
                after["rss_mib"],
                after["idle"],
                trace,
                flush=True,
            )
            assert after["jobs"] == (n + 1) * width and after["events"] > 0
            assert after["busy"] == after["inflight"] == after["running"] == 0
            assert len(opts.run_ids) == len(opts.tails) == width
            assert trace["stored"] == ((n + 1) * width if opts.tracing == "memory" else 0)
            assert trace["runs"] == (width if opts.tracing == "platform" else 0)
            assert trace["pending"] == trace["unsaved"] == trace["retries"] == trace["busy"] == 0
            if opts.tracing == "platform":
                assert trace["counts"]["echo"] >= width and not trace["counts"]["rejected"]
                check.extend(opts.run_ids[:2])
            batches.append(
                dict(
                    first_ms=summarize([r[1] for r in results]),
                    end_ms=summarize([r[0] for r in results]),
                    tail_ms=summarize(opts.tails),
                    wall_s=round(elapsed, 5),
                    streams_s=round(width / elapsed, 3),
                    cpu_s=round(used, 5),
                    peak_mib=max(*samples, after["rss_mib"]),
                    after=after,
                )
            )
        trickle = []
        if opts.trickle:
            # Exercise the idle siblings of the one pool that still handles traffic.
            for i in range(8):
                await asyncio.sleep(0.35)
                await request(clients[0], MODELS[i % 2], "stream", opts, None, None)
                check.append(opts.run_ids[-1])
                row = await sample()
                assert row["trace"]["runs"] == row["trace"]["counts"]["echo"] == 1
                trickle.append(row["trace"]["connections"])
            assert 0 < trickle[-1] <= 16
        idle = None
        if opts.check_idle:
            await asyncio.sleep(11)
            idle = await sample()
            assert idle["clients"] == idle["idle"] == idle["trace"]["connections"] == 0
            assert idle["trace"]["pending"] == idle["trace"]["unsaved"] == 0
        return baseline, batches, check, idle, trickle


async def trial(args, mode):
    opts = SimpleNamespace(
        target=args.target,
        route="local",
        diagnose=False,
        trace_pool=False,
        retention=None,
        chunks=args.chunks,
        tracing=mode,
    )
    opts.trickle = args.trickle and mode == "platform"
    opts.check_idle = (args.check_idle or opts.trickle) and mode == "platform"
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        port = free_port()
        async with separate_process("provider", port, home, args.chunks):
            baseline, batches, check, idle, trickle = await exercise(
                opts, home, f"http://127.0.0.1:{port}", args.width, args.waves
            )
        upstream = json.loads((home / "provider.json").read_text())
    assert upstream["started"] == args.waves * args.width + len(trickle)
    assert upstream["interrupted"] == upstream["active"] == 0
    assert upstream["peak"] == args.width, upstream
    checked = await verify(check) if check else 0
    return dict(
        mode=mode,
        width=args.width,
        baseline=baseline,
        batches=batches,
        upstream=upstream,
        readbacks=checked,
        idle=idle,
        trickle_connections=trickle,
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--chunks", type=int, default=128)
    parser.add_argument("--canary", action="store_true", help="One two-stream burst per mode")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Write synthetic platform runs to TIMBAL_APP_ID",
    )
    parser.add_argument("--platform-only", action="store_true", help="Skip the local controls for a follow-up")
    parser.add_argument("--check-idle", action="store_true", help="Wait for the platform worker's idle reaper")
    parser.add_argument(
        "--trickle", action="store_true", help="Follow a live burst with eight single streams and idle checks"
    )
    args = parser.parse_args()
    if args.trickle and (not args.live or args.chunks < 128 or args.canary):
        parser.error("--trickle needs a live burst with at least 128 chunks")
    if args.platform_only and not args.live:
        parser.error("--platform-only requires --live")
    if min(args.rounds, args.waves, args.chunks) < 1:
        parser.error("Use positive rounds, waves, and chunks")
    args.width = 2 if args.canary else 128
    if args.canary:
        args.rounds = args.waves = 1
    modes = [] if args.platform_only else ["off", "memory"]
    if args.live:
        if not os.getenv("TIMBAL_APP_ID"):
            parser.error("Choose the receiving app with TIMBAL_APP_ID")
        modes.append("platform")
    with args.output.open("x") as out:
        for n in range(args.rounds):
            for mode in modes:
                row = await trial(args, mode)
                print(json.dumps(dict(round=n + 1, **row)), file=out, flush=True)
            modes = modes[1:] + modes[:1]


if __name__ == "__main__":
    asyncio.run(main())
