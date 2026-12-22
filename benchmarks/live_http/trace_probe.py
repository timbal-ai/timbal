"""Aggregate counters for the isolated benchmark worker. Never export run IDs or headers."""

import asyncio
import time
from collections import Counter

import httpx
from httpx._transports import default as transports
from timbal.state.config_loader import resolve_platform_config
from timbal.state.tracing import uploads
from timbal.state.tracing.providers import platform
from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider as Memory
from timbal.state.tracing.providers.platform import PlatformTracingProvider as Platform


def select_provider(mode):
    if mode == "platform":
        config = resolve_platform_config()
        if not (config and config.subject and config.subject.app_id):
            raise RuntimeError("Platform tracing needs an app ID and a configured profile")
    return {"off": None, "memory": Memory, "platform": Platform}[mode]


class TraceProbe:
    """Observe actual HTTP attempts, including retries, without decoding payloads on the hot path."""

    def __init__(self, mode):
        self.provider = select_provider(mode)
        self.counts = Counter()
        self.runs = set()
        self.ms = []
        self.pending = self.peak = 0
        request = httpx.AsyncClient.request
        create = transports.create_ssl_context
        init = httpx.AsyncClient.__init__

        def context(**kwargs):
            if kwargs.get("verify") is not True:
                return create(**kwargs)
            start = time.perf_counter_ns()
            try:
                return create(**kwargs)
            finally:
                self.counts["ca_loads"] += 1
                self.counts["ca_us"] += (time.perf_counter_ns() - start) // 1000

        def client_init(client, *args, **kwargs):
            if kwargs.get("cookies") is not None:
                self.counts["session_clients"] += 1
            init(client, *args, **kwargs)

        async def event(name, _info):
            if name == "connection.connect_tcp.started":
                self.counts["connect"] += 1
            if name == "connection.start_tls.complete":
                self.counts["tls"] += 1

        transports.create_ssl_context = context
        httpx.AsyncClient.__init__ = client_init

        async def measured(client, method, url, **kwargs):
            if method != "PATCH":
                return await request(client, method, url, **kwargs)
            extensions = kwargs.setdefault("extensions", {})
            if hook := extensions.get("trace"):

                async def observe(name, info):
                    await hook(name, info)
                    await event(name, info)

                extensions["trace"] = observe
            else:
                extensions["trace"] = event
            headers = kwargs["headers"]
            self.counts["wire_bytes"] += len(kwargs["content"])
            self.counts["gzip"] += int(headers.get("Content-Encoding") == "gzip")
            self.counts["deltas"] += int(headers["Content-Type"] == platform.DELTA_MEDIA_TYPE)
            self.pending += 1
            self.peak = max(self.peak, self.pending)
            start = time.perf_counter()
            try:
                response = await request(client, method, url, **kwargs)
            except Exception as exc:
                self.counts[type(exc).__name__] += 1
                raise
            finally:
                self.ms.append(round((time.perf_counter() - start) * 1000, 3))
                self.pending -= 1
            self.counts[str(response.status_code)] += 1
            if response.is_success:
                self.runs.add(response.request.url.path.rsplit("/", 1)[-1])
                self.counts["echo"] += int(response.headers.get("x-timbal-snapshot") == headers["X-Timbal-Snapshot"])
                self.counts["rejected"] += int(response.headers.get("x-timbal-snapshot-applied") == "false")
            return response

        httpx.AsyncClient.request = measured

    def sample(self):
        loop = asyncio.get_running_loop()
        session = getattr(platform, "_SERVER_TRACE_POOLS", {}).get(loop) or platform._TRACE_POOLS.get(loop)
        clients = [pool.client for pool in getattr(session, "pools", [])]
        if session and session.client:
            clients.append(session.client)
        connections = [conn for client in clients for conn in client._transport._pool.connections]
        sample = dict(
            durability=uploads.durability(self.provider) if self.provider else None,
            stored=len(Memory._storage),
            recent=len(Platform._recent),
            cache_bytes=sum(len(body) for _, body in Platform._recent.values()),
            queued=len(uploads._RUNS),
            retries=len(Platform._retries),
            unsaved=len(Platform._unsaved),
            flights=len(Platform._flights),
            socket_idle_s=getattr(session, "socket_idle_s", None),
            connections=len(connections),
            busy=sum(not conn.is_idle() for conn in connections),
            pending=self.pending,
            peak=self.peak,
            runs=len(self.runs),
            counts=dict(self.counts),
            patch_ms=self.ms,
        )
        if hasattr(self, "sample_sockets"):
            sample["sockets"] = self.sample_sockets()
        self.runs.clear()
        self.counts.clear()
        self.ms = []
        self.peak = self.pending
        return sample
