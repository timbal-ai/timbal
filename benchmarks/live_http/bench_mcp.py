"""Measure MCP configuration and real tool calls in isolated, precompiled server installs."""

import json
import os
import sys
import time
from pathlib import Path


def serve(port, parties=0):
    import asyncio

    from mcp.server.fastmcp import FastMCP

    server = FastMCP("probe", host="127.0.0.1", port=port or 8000, log_level="ERROR")

    barrier = asyncio.Barrier(parties) if parties else None

    @server.tool()
    async def lookup_ticket(text: str) -> str:
        """Echo the argument over the selected MCP transport."""
        if barrier is not None:
            await asyncio.wait_for(barrier.wait(), 20)
        return text

    server.run(transport="streamable-http" if port else "stdio")


def client(port):
    import asyncio
    import resource
    from statistics import median

    def peak():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)

    def imports():
        return sorted(
            name
            for name in ("mcp", "mcp.server.fastmcp", "jsonschema", "uvicorn", "jwt", "cryptography")
            if name in sys.modules
        )

    start = time.perf_counter()
    from timbal import Agent

    stats = {"agent_ms": (time.perf_counter() - start) * 1000, "agent_peak_mib": peak()}
    assert "mcp" not in sys.modules
    from timbal.core import MCPServer

    if port:
        server = MCPServer(transport="http", url=f"http://127.0.0.1:{port}/mcp")
    else:
        server = MCPServer(
            transport="stdio",
            command=sys.executable,
            args=["-SB", str(Path(__file__).resolve()), "serve", "0"],
            env={"PYTHONPATH": os.environ["PYTHONPATH"]},
        )
    agent = Agent(name="probe", model="openai/gpt-4o-mini", tools=[server])
    assert agent.tools
    stats.update(config_ms=(time.perf_counter() - start) * 1000, config_peak_mib=peak(), config_imports=imports())

    async def run():
        gaps = []

        async def watch():
            last = time.perf_counter()
            while True:
                await asyncio.sleep(0.002)
                now = time.perf_counter()
                gaps.append((now - last) * 1000 - 2)
                last = now

        monitor = asyncio.create_task(watch())
        await asyncio.sleep(0)
        try:
            begin = time.perf_counter()
            (tool,) = await server.resolve()
            stats["resolve_ms"] = (time.perf_counter() - begin) * 1000
            assert tool.name == "lookup_ticket"
            lap = time.perf_counter()
            assert await tool.handler(text="first") == "first"
            finish = time.perf_counter()
            stats["call_ms"] = (finish - lap) * 1000
            stats["total_ms"] = (finish - start) * 1000
            await asyncio.sleep(0.004)
            stats["max_lag_ms"] = max(gaps)
            stats["first_peak_mib"] = peak()
            stats["first_imports"] = imports()
            session = server._session
            assert session is not None
            warm = []
            for n in range(10):
                then = time.perf_counter()
                assert await tool.handler(text=str(n)) == str(n)
                warm.append((time.perf_counter() - then) * 1000)
            stats["warm_ms"] = median(warm)
            inputs = [f"overlap-{n}" for n in range(8)]
            assert await asyncio.gather(*(tool.handler(text=s) for s in inputs)) == inputs
            assert (await server.resolve())[0] is tool and server._session is session
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await server.close()
        assert server._session is None

    asyncio.run(run())
    print(json.dumps(stats))  # noqa: T201


async def burst(port, count, waves, *, observe=None):
    """Simultaneously open independent MCP sessions, then reuse and close them all."""
    import asyncio
    import resource
    from statistics import median

    from timbal.core import MCPServer

    clients = [MCPServer(transport="http", url=f"http://127.0.0.1:{port}/mcp") for _ in range(count)]
    gaps = []

    async def watch():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            gaps.append((now - last) * 1000 - 2)
            last = now

    async def call(index, client):
        (tool,) = await client.resolve()
        assert await tool.handler(text=str(index)) == str(index)
        return (time.perf_counter() - start) * 1000

    if observe:
        observe("before")
    monitor = asyncio.create_task(watch())
    await asyncio.sleep(0)
    try:
        start = time.perf_counter()
        cold = await asyncio.gather(*(call(i, client) for i, client in enumerate(clients)))
        await asyncio.sleep(0.004)
        worst = max(gaps)
        sessions = [client._session for client in clients]
        assert len(set(map(id, sessions))) == count
        if observe:
            observe("cold")
        reuse = []
        for _ in range(waves):
            start = time.perf_counter()
            warm = await asyncio.gather(*(call(i, client) for i, client in enumerate(clients)))
            assert all(client._session is session for client, session in zip(clients, sessions, strict=True))
            reuse.append(max(warm))
            if observe:
                observe("warm")
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        await asyncio.gather(*(client.close() for client in clients))
    assert all(client._session is None and client._owner_task is None for client in clients)
    if observe:
        observe("closed")
    return dict(
        first_ms=min(cold),
        median_ms=median(cold),
        last_ms=max(cold),
        max_lag_ms=worst,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        reuse_ms=reuse[0],
        reuse_median_ms=median(reuse),
        waves_ms=reuse,
    )


def cli_sample(target, port, version):
    import asyncio
    import tempfile
    from types import SimpleNamespace

    from bench_server import benchmark

    options = SimpleNamespace(
        warm=3, burst=0, tool=True, preload=None, replay=None, api=None, mcp_url=f"http://127.0.0.1:{port}/mcp"
    )
    with tempfile.TemporaryDirectory() as home:
        row = asyncio.run(benchmark("offline", options, Path(home), target=target, expected_version=version))
    if row["cold_health_max_ms"] is None:
        raise RuntimeError("No health probe completed during the cold stream")
    return dict(
        ready_ms=row["ready_ms"],
        ready_rss_mib=row["rss_ready_mib"],
        first_stream_ms=row["cold_stream"]["total_ms"],
        ready_plus_stream_ms=row["ready_ms"] + row["cold_stream"]["total_ms"],
        health_max_ms=row["cold_health_max_ms"],
        stream_rss_mib=row["rss_cold_mib"],
        warm_ms=sorted(item["total_ms"] for item in row["warm_stream"])[1],
    )


def benchmark():
    import argparse
    import platform
    import socket
    import subprocess
    from importlib.metadata import distributions
    from statistics import median

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", type=Path)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--stdio-rounds", type=int, default=3)
    parser.add_argument("--server-rounds", type=int, default=6)
    parser.add_argument("--burst-rounds", type=int, default=0)
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--reuse-waves", type=int, default=1)
    args = parser.parse_args()
    targets = [p.absolute() for p in args.targets]
    if len({p.name for p in targets}) != len(targets):
        parser.error("Use a unique directory name per variant")
    if args.reuse_waves < 1:
        parser.error("Use at least one reuse wave")
    if args.connections < 1:
        parser.error("Use at least one connection")
    out = {"python": platform.python_version(), "arch": platform.machine(), "versions": {}, "runs": {}, "median": {}}
    for path in targets:
        packages = {dist.name: dist.version for dist in distributions(path=[str(path)])}
        out["versions"][path.name] = {k: packages.pop(k) for k in ("timbal", "mcp", "cryptography")}
        if path == targets[0]:
            common = packages
        assert common == packages
    out["common"] = common

    def env(path):
        return dict(PATH=os.environ["PATH"], PYTHONPATH=str(path), PYTHON_DOTENV_DISABLED="1", NO_PROXY="127.0.0.1")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-SB", str(Path(__file__).resolve())]
    server = subprocess.Popen([*command, "serve", str(port)], env=env(targets[0]), stdout=subprocess.DEVNULL)
    try:
        for _ in range(250):
            if server.poll() is not None:
                raise RuntimeError("HTTP fixture exited during start")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.04)
        else:
            raise TimeoutError("HTTP fixture did not start")

        for mode, value, count in (
            ("http", port, args.rounds),
            ("stdio", 0, args.stdio_rounds),
            ("cli", port, args.server_rounds),
            (f"burst{args.connections}", port, args.burst_rounds),
        ):
            if count <= 0:
                continue
            rows = out["runs"][mode] = {path.name: [] for path in targets}
            for i in range(-1, count):
                offset = i % len(targets)
                for path in targets[offset:] + targets[:offset]:
                    if mode == "cli":
                        sample = cli_sample(path, port, out["versions"][path.name]["timbal"])
                    else:
                        sub = (
                            ["burst", str(port), str(args.connections), str(args.reuse_waves)]
                            if mode.startswith("burst")
                            else ["client", str(value)]
                        )
                        data = subprocess.check_output([*command, *sub], env=env(path), timeout=45)
                        sample = json.loads(data.splitlines()[-1])
                    if i >= 0:
                        rows[path.name].append(sample)
            out["median"][mode] = {
                name: {k: median(r[k] for r in runs) for k, v in runs[0].items() if isinstance(v, (int, float))}
                for name, runs in rows.items()
            }
    finally:
        server.terminate()
        server.wait(timeout=10)
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(*map(int, sys.argv[2:]))
    elif sys.argv[1:2] == ["burst"]:
        import asyncio

        print(json.dumps(asyncio.run(burst(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])))))  # noqa: T201
    elif sys.argv[1:2] == ["client"]:
        client(int(sys.argv[2]))
    else:
        benchmark()
