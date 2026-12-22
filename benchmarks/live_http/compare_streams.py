"""Measure cold and warm 128-stream bursts against isolated SDK-free server installs."""

import argparse
import asyncio
import json
import subprocess
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import certifi
import httpx
from stress_diagnostics import separate_process, summarize
from stress_server import MODELS, free_port, request, worker

WIDTH = 128


async def run_worker(target, home, upstream, keys, chunks, waves, *, samples=False):
    opts = SimpleNamespace(
        target=target, route="local", diagnose=False, trace_pool=False, retention=None, chunks=chunks
    )
    async with worker(opts, home, upstream) as (proc, _, control), AsyncExitStack() as stack:
        # Keep HTTPX queues in the load driver small, separate from the provider pools.
        clients = [
            await stack.enter_async_context(httpx.AsyncClient(base_url=control.base_url, trust_env=False, timeout=60))
            for _ in range(16)
        ]

        async def sample():
            stats = (await control.get("/__stress")).raise_for_status().json()
            assert stats["running"] == stats["inflight"] == stats["busy"] == 0
            return dict(rss_mib=round(proc.memory_info().rss / 2**20, 3), **stats)

        def cpu():
            times = proc.cpu_times()
            return times.user + times.system

        def stream(i):
            # Cycle both providers for every credential. Reconnect one eighth of readers via replay.
            pair = i // len(MODELS)
            mode = "drop" if pair % 8 == 0 else "stream"
            return request(clients[i % len(clients)], MODELS[i % len(MODELS)], mode, opts, pair % keys, None)

        baseline = await sample()
        assert baseline["clients"] == 0
        batches = []
        for n in range(waves):
            before = cpu()
            start = time.perf_counter()
            results = await asyncio.gather(*(stream(i) for i in range(WIDTH)))
            elapsed = time.perf_counter() - start
            used = cpu() - before
            sample_end = await sample()
            assert sample_end["jobs"] == (n + 1) * WIDTH
            assert sample_end["clients"] == len(MODELS) * keys and sample_end["idle"] == WIDTH, sample_end
            first = [row[1] for row in results]
            assert all(t is not None for t in first)
            batches.append(
                dict(
                    first_ms=summarize(first),
                    end_ms=summarize([row[0] for row in results]),
                    wall_s=round(elapsed, 4),
                    cpu_s=round(used, 4),
                    after=sample_end,
                )
            )
            if samples:
                batches[-1]["first_samples_ms"] = first
        return baseline, batches


def setup_tls(home):
    # A one-day loopback certificate. Keep all normal trust roots to measure full CA parsing.
    cert = home / "provider.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(home / "provider.key"),
            "-out",
            str(cert),
        ],
        check=True,
        stderr=subprocess.PIPE,
    )
    (home / "ca-bundle.pem").write_bytes(Path(certifi.where()).read_bytes() + b"\n" + cert.read_bytes())


async def trial(target, keys, chunks, waves, tls, *, samples=False):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        scheme = "https" if tls else "http"
        if tls:
            setup_tls(home)
        port = free_port()
        async with separate_process("provider", port, home, chunks):
            baseline, batches = await run_worker(
                target, home, f"{scheme}://127.0.0.1:{port}", keys, chunks, waves, samples=samples
            )
        upstream = json.loads((home / "provider.json").read_text())
    assert upstream["started"] == WIDTH * waves and upstream["interrupted"] == upstream["active"] == 0
    assert upstream["peak"] == upstream["connections"] == WIDTH, upstream
    return dict(
        target=target.name, tls=tls, keys_per_provider=keys, baseline=baseline, batches=batches, upstream=upstream
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", type=Path)
    parser.add_argument("--tls", action="store_true", help="Use verified provider HTTPS on loopback (requires OpenSSL)")
    parser.add_argument("--samples", action="store_true", help="Include individual first-text timings in the JSONL")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--waves", type=int, default=5)
    parser.add_argument("--chunks", type=int, default=128)
    parser.add_argument("--keys", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.waves < 2 or not all(1 <= k <= WIDTH // len(MODELS) for k in args.keys):
        parser.error("Use at least one round, two waves and 1–64 keys per provider.")
    with args.output.open("x") as out:
        for i in range(args.rounds):
            for keys in args.keys:
                for target in args.targets if i % 2 == 0 else reversed(args.targets):
                    row = await trial(target, keys, args.chunks, args.waves, args.tls, samples=args.samples)
                    print(json.dumps(dict(round=i + 1, **row)), file=out, flush=True)
                    batches = row["batches"]
                    first = [b["first_ms"]["p95"] for b in batches]
                    print(  # noqa: T201
                        i + 1,
                        target.name,
                        keys * len(MODELS),
                        "cold/warm p95 ms",
                        first[0],
                        round(median(first[1:]), 3),
                        "final RSS MiB",
                        batches[-1]["after"]["rss_mib"],
                        flush=True,
                    )


if __name__ == "__main__":
    asyncio.run(main())
