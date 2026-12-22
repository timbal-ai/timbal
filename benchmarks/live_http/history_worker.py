"""Loopback worker hooks for the multi-turn HTTP stress test."""

import asyncio
import os
import random
import sys
import time
from collections import Counter

import httpx
from timbal import Agent, Tool
from timbal.state import get_run_context
from timbal.state.tracing.providers import platform


def history_agent(provider, size):
    if os.environ["STRESS_DEDUP"] == "1":
        if not hasattr(provider, "deduplicate_history"):
            raise RuntimeError("Missing support for deduplicate_history")
        provider = provider.configured(deduplicate_history=True)
        if os.getenv("STRESS_PACE_BUFFERED"):
            if not hasattr(provider, "pace_buffered_saves"):
                raise RuntimeError("Missing support for pace_buffered_saves")
            provider = provider.configured(pace_buffered_saves=True)

    def report(seed):
        rng = random.Random(seed)
        return "".join(
            f"{rng.getrandbits(96):024x} | region-{rng.randrange(16):02} | shipped {rng.randrange(500)} items | amount {rng.randrange(1000000) / 100:.2f} USD | verified\n"
            for _ in range(size // 64 + 1)
        )[:size]

    reports = [report(i) for i in range(32)]

    async def lookup(index: int) -> str:
        # Keep each conversation distinguishable even when two users read the same report.
        run_id = get_run_context().id
        await asyncio.sleep(0.01)
        return f"ledger-{run_id[-4:]}-{index:02d} " + reports[index]

    return Agent(
        name="history_stress",
        model="openai/gpt-4.1-mini",
        max_tokens=512,
        tools=[Tool(name="lookup", handler=lookup, read_only=True)],
        tracing_provider=provider,
        max_iter=4,
    )


def monitor(app, probe):
    """Measure lag in the worker and stamp the last acknowledged save for each run."""
    steps = None
    if mode := os.getenv("STRESS_ACK"):
        from ack_probe import AckProbe

        steps = AckProbe(mode, int(os.environ["STRESS_ACK_LIMIT"]))
    if os.getenv("STRESS_TRACE_SOCKET_PROFILE"):
        from trace_socket_probe import install as profile_sockets

        probe.sample_sockets = profile_sockets()

    if mode := os.getenv("STRESS_CANCEL_PROFILE"):
        from cancel_probe import install

        reset, sample = install(mode)

    if endpoint := os.getenv("STRESS_TRACE_FIXTURE"):
        from timbal.platform import utils

        # The worker has a temporary HOME and a synthetic platform identity.
        # Only synthetic PATCHes go to the local acknowledgement fixture.
        assert endpoint.startswith("http://127.0.0.1:")

        def resolve(service, path, headers, platform_config):
            assert service is None and platform_config.host == "trace.invalid"
            return endpoint + "/benchmark/" + path, headers

        utils._resolve_url_and_headers = resolve

    request = httpx.AsyncClient.request
    ack = {}
    lags = []
    timer = None
    peak = 0

    def tick(planned):
        nonlocal timer
        now = time.monotonic()
        lags.append(max(0, now - planned))
        timer = asyncio.get_running_loop().call_later(0.01, tick, now + 0.01)

    async def timed(client, method, url, **kwargs):
        if steps and method == "PATCH":
            response = await steps.patch(request, client, method, url, **kwargs)
        else:
            response = await request(client, method, url, **kwargs)
        if method == "PATCH":
            counts = probe.counts
            counts["zstd"] += int(kwargs["headers"].get("Content-Encoding") == "zstd")
            if response.headers.get("x-timbal-snapshot-applied") == "true":
                ack[response.request.url.path.rsplit("/", 1)[-1]] = time.monotonic()
                counts["applied"] += 1
        if method == "GET" and "/runs/" in response.request.url.path:
            probe.counts["parent_get"] += 1
        return response

    httpx.AsyncClient.request = timed
    if hasattr(platform, "_history_snapshot"):
        snapshot = platform._history_snapshot

        def shared(*args):
            result = snapshot(*args)
            probe.counts["shared"] += int(result is not None)
            return result

        platform._history_snapshot = shared

    profiler = None

    @app.post("/__wave")
    async def wave(profile: bool = False):
        nonlocal timer, peak, profiler
        if profile:
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        if timer is not None:
            timer.cancel()
        lags.clear()
        ack.clear()
        if steps:
            steps.reset()
        if mode:
            reset()
        peak = 0
        timer = asyncio.get_running_loop().call_later(0.01, tick, time.monotonic() + 0.01)
        return True

    @app.get("/__progress")
    async def progress():
        nonlocal peak
        jobs = app.state.job_store._jobs
        running = sum(not job.done for job in jobs.values())
        peak = max(peak, running)
        return {"active": running, "uploads": probe.pending, "unsaved": len(platform.PlatformTracingProvider._unsaved)}

    @app.post("/__measure")
    async def measure(ids: list[str]):
        nonlocal profiler
        profile = []
        if profiler is not None:
            profiler.disable()
            # Function names and totals only. Keep arguments and machine paths out of the report.
            for entry in sorted(profiler.getstats(), key=lambda item: -item.totaltime):
                code = entry.code
                if isinstance(code, str) or "/timbal/" not in code.co_filename.replace(os.sep, "/"):
                    continue
                profile.append(
                    dict(
                        file=os.path.basename(code.co_filename),
                        function=code.co_qualname,
                        calls=entry.callcount,
                        cumulative_ms=round(entry.totaltime * 1000, 3),
                        self_ms=round(entry.inlinetime * 1000, 3),
                    )
                )
                if len(profile) == 100:
                    break
            profiler = None
        if timer is not None:
            timer.cancel()
        jobs = app.state.job_store._jobs
        return {
            "lag": [round(x * 1000, 3) for x in lags],
            "peak": peak,
            "packed": sum(getattr(job, "_packed", None) is not None for job in jobs.values()),
            "finished": [jobs[k].finished_at for k in ids],
            "ack": [ack.get(k) for k in ids],
            **(steps.sample(ids) if steps else {}),
            **(sample(ids) if mode else {}),
            **({"profile": profile} if profile else {}),
        }

    @app.get("/__replay")
    async def storage():
        """Measure retained payload and container bytes only after timing."""
        jobs = app.state.job_store._jobs
        q = getattr(app.state.job_store, "_pack_queue", None)
        if q is not None:
            await asyncio.wait_for(q.join(), 30)
        sizes = Counter()
        for job in jobs.values():
            sizes["jobs"] += 1
            sizes["logical"] += job._nbytes
            sizes["events"] += len(job._sizes)
            sizes["stored"] += len(job._prefix)
            sizes["objects"] += sys.getsizeof(job._sizes) + sys.getsizeof(job._entries)
            if job._prefix:
                sizes["objects"] += sys.getsizeof(job._prefix)
            packed = getattr(job, "_packed", None)
            if packed is None:
                sizes["stored"] += sum(map(len, job._entries))
                sizes["objects"] += sum(map(sys.getsizeof, job._entries))
            else:
                sizes["packed"] += 1
                sizes["blocks"] += len(packed.blocks)
                sizes["stored"] += sum(map(len, packed.blocks))
                sizes["objects"] += sum(map(sys.getsizeof, (packed, packed.blocks, packed.ends)))
                sizes["objects"] += sum(map(sys.getsizeof, packed.blocks)) + sum(map(sys.getsizeof, packed.ends))
        return sizes
