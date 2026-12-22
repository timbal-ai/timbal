"""Measure reuse, concurrency and first text at the provider transport boundary."""

import argparse
import asyncio
import json
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import uvicorn
from starlette.responses import JSONResponse
from stress_diagnostics import summarize
from stress_history import Fixture, fixture
from timbal.core.llm.anthropic_http import AnthropicClient
from timbal.core.llm.openai_http import OpenAIClient

WIDTH = 128
now = time.monotonic


class Observed:
    """A fresh fixture per burst. Keep existing Uvicorn connections between bursts."""

    def __init__(self):
        self.model = Fixture()
        self.end = {}

    async def __call__(self, scope, receive, send):
        if scope["path"] == "/stats":
            model = self.model
            result = dict(
                ends=self.end,
                peak=model.peak,
                active=model.live,
                finished=model.finished,
                bad=model.bad,
                received=sum(model.steps.values()),
                unique=len(model.steps),
            )
            self.model = Fixture()
            self.end = {}
            return await JSONResponse(result)(scope, receive, send)

        async def record(message):
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                self.end[scope["client"][1]] = now()

        await self.model(scope, receive, record)


def ms(seconds):
    return summarize([round(s * 1000, 3) for s in seconds])


def observe_httpcore(stack):
    """Diagnostics only. Match requests to sockets before their headers are sent."""
    from httpcore._async.http11 import AsyncHTTP11Connection as Conn

    events = {}
    original = Conn._send_request_headers
    closed = Conn._response_closed
    done = {}

    async def headers(conn, request):
        if request.method != b"POST":
            return await original(conn, request)
        run = dict(request.headers)[b"x-timbal-run-id"].decode()
        port = str(conn._network_stream.get_extra_info("client_addr")[1])
        start = now()
        try:
            return await original(conn, request)
        finally:
            events[run] = (port, start, now(), done.get(port))

    async def close(conn):
        await closed(conn)
        if conn.is_idle():
            port = str(conn._network_stream.get_extra_info("client_addr")[1])
            done[port] = now()

    stack.enter_context(patch.object(Conn, "_send_request_headers", headers))
    stack.enter_context(patch.object(Conn, "_response_closed", close))
    return events


async def burst(args, clients, upstream, prior, measured):
    payload = "x" * args.size

    async def send(i):
        run = uuid4().hex[:-7] + f"000{i:04x}"
        headers = {"x-timbal-run-id": run}
        client = clients[i % len(clients)]
        first = None
        last = None
        start = now()
        try:
            if isinstance(client, OpenAIClient):
                stream = await client.responses.create(
                    stream=True, input=payload, model="gpt-4.1-mini", extra_headers=headers
                )
                terminal = "response.completed"
            else:
                stream = await client.messages.create(
                    stream=True,
                    messages=[{"role": "user", "content": payload}],
                    model="claude-haiku-4-5",
                    max_tokens=512,
                    extra_headers=headers,
                )
                terminal = "message_stop"
            async for event in stream:
                last = event["type"]
                if last in ("response.output_text.delta", "content_block_delta"):
                    text = event["delta"]
                    if isinstance(text, dict):
                        text = text.get("text")
                    if text:
                        assert text == "Starting." and first is None
                        first = now() - start
        except Exception as exc:
            if isinstance(exc, AssertionError) or first is not None:
                raise
            return run, first, type(exc).__name__ + "/" + type(exc.__cause__).__name__
        assert first is not None and last == terminal
        return run, first, None

    start = now()
    rows = await asyncio.gather(*(send(i) for i in range(WIDTH)))
    wall = now() - start
    stats = (await upstream.get("/stats")).raise_for_status().json()
    ports = stats.pop("ends")
    errors = Counter(error for _, _, error in rows if error)
    assert stats["active"] == stats["bad"] == 0
    assert stats["unique"] == stats["received"] == stats["finished"] == WIDTH - sum(errors.values())
    assert len(ports) == stats["received"]
    for client in clients:
        assert client.users == 0
        for pool in client._pools:
            transport = pool.http._transport._pool
            assert not transport._requests and all(conn.is_idle() for conn in transport.connections)
    stats.update(
        wall_ms=round(wall * 1000, 3),
        errors=dict(errors),
        reuse=len(ports.keys() & prior.keys()),
        ttft_ms=ms(first for _, first, error in rows if not error),
    )
    stats["first_samples_ms"] = [round(first * 1000, 3) for _, first, error in rows if not error]
    if measured and prior:
        for failed in (False, True):
            traces = [measured[r] for r, _, error in rows if bool(error) == failed and measured[r][0] in prior]
            stats["failed" if failed else "ok"] = dict(
                count=len(traces),
                drain_ms=ms(finish - prior[p] for p, _, _, finish in traces),
                start_age_ms=ms(s - prior[p] for p, s, _, _ in traces),
                write_ms=ms(w - s for _, s, w, _ in traces),
                write_age_ms=ms(w - prior[p] for p, _, w, _ in traces),
            )
    return stats, ports


async def main(args):
    trial = []
    with tempfile.TemporaryDirectory() as home, ExitStack() as stack:
        events = observe_httpcore(stack) if args.diagnose else {}
        async with fixture(Path(home), args.fixture_keepalive, script=__file__) as upstream:
            base = str(upstream.base_url).rstrip("/")
            for gap in args.gaps:
                clients = []
                if args.provider != "anthropic":
                    clients.append(OpenAIClient(api_key="test", default_headers={}, base_url=base + "/v1"))
                if args.provider != "openai":
                    clients.append(AnthropicClient(api_key="test", default_headers={}, base_url=base))
                try:
                    cold, ports = await burst(args, clients, upstream, {}, events)
                    assert not cold["errors"], cold
                    start = now()
                    await asyncio.sleep(gap)
                    actual = now() - start
                    warm, _ = await burst(args, clients, upstream, ports, events)
                    trial.append(dict(gap=gap, elapsed_s=round(actual, 4), cold=cold, warm=warm))
                    print(gap, warm["errors"], warm["reuse"], warm["peak"], warm["ttft_ms"], flush=True)  # noqa: T201
                finally:
                    await asyncio.gather(*(c.close() for c in clients))
    args.output.write_text(
        json.dumps(
            dict(
                size=args.size,
                server=args.fixture_keepalive,
                provider=args.provider,
                diagnose=args.diagnose,
                trials=trial,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture-keepalive", type=int, default=5)
    p.add_argument("--fixture", type=int, help=argparse.SUPPRESS)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--size", type=int, default=122880)
    p.add_argument("--provider", choices=["openai", "anthropic", "mixed"], default="openai")
    p.add_argument("--gaps", type=float, nargs="+", default=[0, 4.5, 4.9, 4.95, 5.05])
    p.add_argument("--output", type=Path)
    opt = p.parse_args()
    if opt.fixture:
        uvicorn.run(
            Observed(),
            host="127.0.0.1",
            port=opt.fixture,
            timeout_keep_alive=opt.fixture_keepalive,
            log_level="error",
            lifespan="off",
        )
    else:
        if not __debug__ or not opt.output or opt.output.exists():
            p.error("Use assertions and provide a new --output path")
        asyncio.run(main(opt))
