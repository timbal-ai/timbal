"""Loopback-only Uvicorn worker for stress_server.py. No driver dependencies."""

import asyncio
import os
import sys
from importlib.util import find_spec
from pathlib import Path

import uvicorn
from timbal import Agent
from timbal.core.llm import clients
from timbal.server.http import create_app

tracing = os.getenv("STRESS_TRACING")
provider = None
if tracing:
    from trace_probe import TraceProbe, select_provider

    provider = select_provider(tracing)
if size := os.environ.get("STRESS_HISTORY_BYTES"):
    from history_worker import history_agent, monitor

    agent = history_agent(provider, int(size))
else:
    agent = Agent(name="probe", model="openai/gpt-4.1-mini", max_tokens=192, tracing_provider=provider)


def serve():
    if any(find_spec(pkg) for pkg in ("openai", "anthropic")):
        raise RuntimeError("Run in an isolated installation without provider SDKs")
    os.environ["TIMBAL_RUNNABLE"] = f"{Path(__file__).resolve()}::agent"
    app = create_app()

    probe = TraceProbe(tracing) if tracing else None

    if size:
        monitor(app, probe)

    @app.get("/__stress")
    async def stats():
        store = app.state.job_store
        if seconds := os.environ.get("STRESS_RETENTION"):
            store._retention_secs = float(seconds)
        jobs = store._jobs.values()
        pools = [
            group.http._transport._pool
            for client in clients._CLIENT_CACHE.values()
            for group in getattr(client, "_pools", [client])
        ]
        connections = [conn for pool in pools for conn in pool.connections]
        return {
            **({"trace": probe.sample()} if probe else {}),
            "retention_s": store._retention_secs,
            "max_events": store._max_events,
            "max_bytes": store._max_bytes,
            "replay_bytes": sum(job._nbytes for job in jobs),
            "jobs": len(jobs),
            "running": sum(not job.done for job in jobs),
            "events": sum(job.last_seq - job.forgotten_through for job in jobs),
            "finished_ids": len(store._finished_ids),
            "tasks": len(asyncio.all_tasks()),
            "blocks": sys.getallocatedblocks(),
            "clients": len(clients._CLIENT_CACHE),
            "pools": len(pools),
            "proxy_clients": sum(key[-1] for key in clients._CLIENT_CACHE),
            "inflight": sum(len(pool._requests) for pool in pools),
            "busy": sum(not conn.is_idle() for conn in connections),
            "idle": sum(conn.is_idle() for conn in connections),
        }

    asgi = app
    http = os.environ.get("STRESS_HTTP", "auto")
    if os.environ.get("STRESS_DIAGNOSTICS"):
        from stress_diagnostics import observe_worker, tracked_protocol

        closed = []
        asgi = observe_worker(app, closed)
        if os.environ.get("STRESS_SOCKETS"):
            http = tracked_protocol(closed)

    uvicorn.run(
        asgi,
        host="127.0.0.1",
        port=int(os.environ["STRESS_PORT"]),
        log_level="error",
        loop=os.environ.get("STRESS_LOOP", "auto"),
        http=http,
        timeout_keep_alive=int(os.environ.get("STRESS_KEEPALIVE", "5")),
    )


if __name__ == "__main__":
    serve()
