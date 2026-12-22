"""Reproduce HTTP/1.1 expiry between trace bursts, with no external service or credentials."""

import argparse
import asyncio
import json
import socket

import httpx
import uvicorn
from timbal.platform._http_session import platform_http_session, request_client
from timbal.state.tracing.providers import platform
from trace_socket_probe import install


async def run(peer_timeout):
    sample = install()
    peers = set()
    started = asyncio.Event()
    n = 0

    async def app(scope, receive, send):
        nonlocal n
        assert scope["method"] == "PATCH"
        peers.add(scope["client"])
        while (await receive()).get("more_body"):
            pass
        n += 1
        if n == width:
            started.set()
        await asyncio.wait_for(started.wait(), 10)
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def patch():
        async with platform_http_session(share_trace_pool=True):
            with platform._pooled():
                async with request_client(httpx.Timeout(15)) as client:
                    (await client.patch(url, content=b"{}")).raise_for_status()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/trace"
        cfg = uvicorn.Config(app, lifespan="off", log_level="error", timeout_keep_alive=peer_timeout)
        server = uvicorn.Server(cfg)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Fixture stopped before startup")
                await asyncio.sleep(0.01)
            stats = []
            for width in (128, 8, 128):
                if stats:
                    await asyncio.sleep(3)
                    await platform.close_idle_trace_pool(5)
                started.clear()
                n = 0
                await asyncio.gather(*(patch() for _ in range(width)))
                assert n == width
                sockets = sample()
                assert sockets.get("new", 0) + sockets.get("reused", 0) == width
                stats.append(dict(requests=width, peers=len(peers), **sockets))
            await platform.close_idle_trace_pool(0)
            assert asyncio.get_running_loop() not in platform._SERVER_TRACE_POOLS
            cleanup = sample()
            assert cleanup["pool_retired"] == 128
            assert sum(b.get("new", 0) for b in stats) == len(peers)
            return dict(peer_timeout=peer_timeout, bursts=stats, cleanup=cleanup)
        finally:
            await platform.close_idle_trace_pool(0)
            server.should_exit = True
            await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer-timeout", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.peer_timeout))))  # noqa: T201
