"""Count actual connection attempts and tool response sockets separately from timings."""

import argparse
import asyncio
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from bench_mcp import burst
from bench_mcp_warm import environment, fixture


async def observe(port, connections, waves):
    import httpx

    original = httpx.AsyncHTTPTransport.handle_async_request
    attempts = Counter()
    sockets = defaultdict(list)
    kinds = Counter()
    phases = Counter()
    pauses = Counter()
    starts = {}
    counts = Counter()

    samples = []

    def snapshot(phase):
        rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024
        samples.append(dict(phase=phase, rss_mib=rss, fds=len(os.listdir("/dev/fd"))))

    def collect(event, info):
        generation = info["generation"]
        if event == "start":
            starts[generation] = time.perf_counter()
        elif generation in starts:
            elapsed = time.perf_counter() - starts.pop(generation)
            if 2 <= len(samples) < waves + 2:
                pauses[generation] += elapsed * 1000

    async def send(transport, request):
        method = json.loads(request.content)["method"] if request.method == "POST" else request.method
        tool = method == "tools/call"
        session = request.headers.get("mcp-session-id")
        phase = "warm" if tool and counts[session] else "cold" if tool else method
        if tool:
            counts[session] += 1

        async def trace(event, _info):
            if event == "connection.connect_tcp.started":
                attempts[phase] += 1
            if tool and event.startswith("http11.receive_response_body."):
                phases[event.rsplit(".", 1)[-1]] += 1

        request.extensions["trace"] = trace
        response = await original(transport, request)
        if tool:
            kinds[response.headers["content-type"].split(";")[0]] += 1
            stream = response.extensions["network_stream"]
            sockets[session].append(stream.get_extra_info("client_addr")[1])
        return response

    gc.callbacks.append(collect)
    try:
        with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", send):
            await burst(port, connections, waves, observe=snapshot)
    finally:
        gc.callbacks.remove(collect)
    assert len(sockets) == connections and all(len(ports) == waves + 1 for ports in sockets.values())
    await asyncio.sleep(0.1)
    snapshot("settled")
    return dict(
        samples=samples,
        sessions=len(sockets),
        tool_responses=sum(kinds.values()),
        content_type=dict(kinds),
        connects=dict(attempts),
        warm_connects=attempts["warm"],
        tool_socket_count=sum(len(set(ports)) for ports in sockets.values()),
        same_socket_calls=sum(a == b for ports in sockets.values() for a, b in zip(ports, ports[1:], strict=False)),
        body_events=dict(phases),
        warm_gc_ms=dict(pauses),
    )


def driver():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", type=Path)
    parser.add_argument("--connections", type=int, default=128)
    parser.add_argument("--waves", type=int, default=12)
    parser.add_argument(
        "--barrier", action="store_true", help="Hold every tool until all calls in its wave have arrived"
    )
    args = parser.parse_args()
    out = {}
    with fixture(args.targets[0], args.connections if args.barrier else 0) as port:
        for path in args.targets:
            cmd = [
                sys.executable,
                "-SB",
                str(Path(__file__).resolve()),
                "probe",
                str(port),
                str(args.connections),
                str(args.waves),
            ]
            data = subprocess.check_output(cmd, env=environment(path), timeout=120)
            out[path.name] = json.loads(data.splitlines()[-1])
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        print(json.dumps(asyncio.run(observe(*map(int, sys.argv[2:])))))  # noqa: T201
    else:
        driver()
