"""End-to-end integration checks and timings against a fresh python -m timbal.server."""

import argparse
import asyncio
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import dotenv_values
from httpx_sse import aconnect_sse

AGENT = Path(__file__).with_name("bench_agent.py").resolve()
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def credentials(model, env_file):
    provider = model.partition("/")[0]
    if provider not in KEYS or not model.partition("/")[2]:
        raise ValueError("Expected openai/MODEL or anthropic/MODEL")
    key = KEYS[provider]
    source = dotenv_values(env_file, interpolate=False) if env_file else os.environ
    if not source.get(key):
        raise ValueError(f"Missing {key}")
    return {key: source[key]}


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 3)


def check_output(event, expected, live):
    if event.get("type") != "OUTPUT" or event.get("path") != "probe":
        raise RuntimeError("Missing terminal root OUTPUT")
    if event["status"]["code"] != "success" or event.get("error"):
        # Provider exception text can include credentials. Only expose the class and HTTP status.
        error = str(event.get("error"))
        details = sorted(set(re.findall(r"\b(?:[A-Za-z]+Error|[45]\d\d)\b", error)))
        raise RuntimeError(f"Agent failed ({event['status']['code']}, {details})")
    answer = "".join(part["text"] for part in event["output"]["content"] if part["type"] == "text")
    if answer.strip() != expected:
        raise RuntimeError("Unexpected final answer")
    if live and not any("output" in k and v > 0 for k, v in event["usage"].items()):
        raise RuntimeError("Missing output token usage")


async def request(client, endpoint, live, tool, *, model_override=None):
    run_id = uuid4().hex
    expected = "PINE 842" if tool else "TIMBAL OK"
    prompt = (
        "Call lookup_ticket once. Reply with only the exact code it returns, without punctuation."
        if tool
        else "Reply with exactly the following text and nothing else: TIMBAL OK"
    )
    body = {"context": {"id": run_id}, "prompt": prompt, "max_retries": 0}
    if model_override:
        body["model"] = model_override
    row = {}
    parts = []
    tool_calls = 0
    start = time.perf_counter()
    if endpoint == "run":
        response = await client.post("/run", json=body)
        response.raise_for_status()
        event = response.json()
    else:
        event = {}
        async with aconnect_sse(client, "POST", "/stream", json=body) as source:
            source.response.raise_for_status()
            async for message in source.aiter_sse():
                event = message.json()
                if message.event == "expired" or event.get("run_id") != run_id:
                    raise RuntimeError("Expired stream or wrong run ID")
                row.setdefault("first_event_ms", elapsed(start))
                if event["type"] == "OUTPUT" and event["path"] == "probe.lookup_ticket":
                    if event["status"]["code"] != "success" or event["output"] != expected:
                        raise RuntimeError("Tool failed")
                    tool_calls += 1
                if event["type"] == "DELTA":
                    item = event["item"]
                    text = item.get("text") or item.get("text_delta")
                    if text:
                        row.setdefault("first_text_ms", elapsed(start))
                        parts.append(text)
    row["total_ms"] = elapsed(start)
    check_output(event, expected, live)
    if event["run_id"] != run_id:
        raise RuntimeError("Wrong final run ID")
    if tool and event["usage"].get("lookup_ticket:requests") != 1:
        raise RuntimeError("Expected one lookup_ticket request")
    if endpoint == "stream" and tool_calls != int(tool):
        raise RuntimeError("Unexpected number of tool outputs")
    if endpoint == "stream" and live and "".join(parts).strip() != expected:
        raise RuntimeError("Streamed text did not match the expected response")
    if live:
        row["usage"] = event["usage"]
    return row


def rss_mib(process):
    """Snapshot resident pages without adding a memory profiler to either worker."""
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(process.pid)])) / 1024


async def ready(client, process, expected_version=None):
    async with asyncio.timeout(20):
        while process.returncode is None:
            try:
                response = await client.get("/healthcheck")
            except httpx.ConnectError:
                await asyncio.sleep(0.01)
                continue
            if response.status_code != 204 or response.headers.get("x-timbal-version") != (
                expected_version or version("timbal")
            ):
                raise RuntimeError("Wrong server or mismatched Timbal version")
            return
    raise RuntimeError(f"Timbal exited during startup ({process.returncode})")


async def with_health_probe(client, work):
    """Can the same worker still serve another socket while it runs the model?"""
    latencies = []
    task = asyncio.create_task(work)
    try:
        while not task.done():
            await asyncio.sleep(0.01)
            if task.done():
                break
            start = time.perf_counter()
            response = await client.get("/healthcheck")
            response.raise_for_status()
            latencies.append(elapsed(start))
        return await task, max(latencies, default=None)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def measure(client, model, args, process=None):
    live = model != "offline"

    async def stream():
        return await request(client, "stream", live, args.tool)

    first, health = await with_health_probe(client, stream())
    results = {"cold_stream": first, "cold_health_max_ms": health}
    if process:
        await asyncio.sleep(0.2)
        results["rss_cold_mib"] = rss_mib(process)
    if second := getattr(args, "then", None):
        second_stream = await request(client, "stream", live, args.tool, model_override=second)
        await asyncio.sleep(0.2)
        results.update(second_model=second, second_stream=second_stream, rss_both_mib=rss_mib(process))
    for endpoint in ("stream", "run"):
        results[f"warm_{endpoint}"] = [await request(client, endpoint, live, args.tool) for _ in range(args.warm)]
    if args.burst:

        async def burst():
            start = time.perf_counter()
            rows = await asyncio.gather(*(stream() for _ in range(args.burst)))
            return rows, elapsed(start)

        (rows, wall), health = await with_health_probe(client, burst())
        results.update(burst_stream=rows, burst_ms=wall, burst_health_max_ms=health)
    if process and (args.warm or args.burst):
        await asyncio.sleep(0.2)
        results["rss_warm_mib"] = rss_mib(process)
    return results


async def benchmark(model, args, home, *, target=None, expected_version=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Avoid loading project .env files, user platform config, trace uploads or provider URL overrides.
    env = {"HOME": str(home), "PATH": os.environ["PATH"], "PYTHON_DOTENV_DISABLED": "1", "BENCH_MODEL": model}
    if target and args.replay:
        (home / "response.sse").write_bytes(args.replay)
        env["BENCH_REPLAY"] = "1"
        env[KEYS[model.split("/")[0]]] = "offline"
    elif model != "offline":
        env.update(credentials(model, args.env_file))
        if second := getattr(args, "then", None):
            env.update(credentials(second, args.env_file))
    if args.preload:
        env["BENCH_PRELOAD"] = args.preload
    if args.tool:
        env["BENCH_TOOL"] = "1"
    if getattr(args, "mcp_url", None):
        env["BENCH_MCP_URL"] = args.mcp_url
    if target:
        # -S and a single target directory keep the driver's dev dependencies out of the worker.
        env["PYTHONPATH"] = str(target.resolve())
        env["BENCH_TARGET"] = env["PYTHONPATH"]
        if args.api:
            env["TIMBAL_OPENAI_API"] = args.api
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=45) as client:
        start = time.perf_counter()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            *(["-S", "-B"] if target else []),
            "-m",
            "timbal.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--import_spec",
            f"{AGENT}::agent",
            cwd=home,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await ready(client, process, expected_version)
            info = {"model": model, "ready_ms": elapsed(start), "loaded_at_start": (home / "loaded").read_text()}
            if args.preload:
                info["preload_mode"] = args.preload
                info["preload_ms"] = round(float((home / "preload_ms").read_text()), 3)
            if target:
                await asyncio.sleep(0.2)
                info["rss_ready_mib"] = rss_mib(process)
            return info | await measure(client, model, args, process if target else None)
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    process.kill()
                    await process.wait()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", nargs="+", metavar="PROVIDER/MODEL", help="Send billable requests")
    parser.add_argument("--env-file", type=Path, help="Read selected API keys here instead of the shell")
    parser.add_argument(
        "--preload",
        nargs="?",
        const="client",
        choices=("client", "decoder"),
        help="Prepare SDK client and optionally OpenAI response decoding before readiness",
    )
    parser.add_argument("--tool", action="store_true", help="Exercise a two-pass model/tool/model turn")
    parser.add_argument("--warm", type=int, default=3, help="Warm requests per endpoint")
    parser.add_argument("--burst", type=int, default=3, help="Simultaneous warm streams")
    args = parser.parse_args()
    if min(args.warm, args.burst) < 0 or ((args.preload or args.tool) and not args.live):
        parser.error("Counts must be nonnegative and --preload / --tool require --live")
    if args.preload == "decoder" and any(not name.startswith("openai/") for name in args.live):
        parser.error("Decoder preloading is specific to OpenAI Responses")
    versions = {name: version(name) for name in ("timbal", "httpx", "uvicorn")}
    for package in KEYS:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    for model in args.live or ["offline"]:
        with tempfile.TemporaryDirectory() as home:
            result = await benchmark(model, args, Path(home))
        print(  # noqa: T201
            json.dumps({"python": platform.python_version(), "versions": versions, "tool": args.tool, **result}),
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
