"""Connection reuse for buffered platform requests.

Scopes own their pools. Server traces use a separate pool on the same event
loop, retired on idle or when the server flushes.
Retiring a scope stops new borrowers but lets requests already in flight finish.
The last borrower then closes the pool. Detached tasks with an inherited retired
scope fall back to a short-lived client on their next request.
"""

import asyncio
import os
import ssl
from contextlib import asynccontextmanager
from contextvars import ContextVar
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx


class _NoResponseCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):  # noqa: ARG002 - CookiePolicy interface
        # The previous per-request clients did not carry response cookies
        # between calls. Preserve that isolation even when auth changes.
        return False


class _Session:
    def __init__(self, *, share_trace_pool: bool = False) -> None:
        self.loop = asyncio.get_running_loop()
        self.pid = os.getpid()
        self.client: httpx.AsyncClient | None = None
        self.borrowers = 0
        self.retired = False
        self.share_trace_pool = share_trace_pool

    def usable(self) -> bool:
        return not self.retired and self.loop is asyncio.get_running_loop() and self.pid == os.getpid()

    async def close_if_idle(self) -> None:
        if self.retired and self.borrowers == 0 and self.client is not None:
            client, self.client = self.client, None
            await client.aclose()


class _TracePool:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.users = 0
        self.idle_since = 0.0
        self.start = asyncio.Lock()


class _ServerTraceSession(_Session):
    """Loop-owned trace connections. Each call supplies its own URL, credentials and timeout."""

    _MAX_POOLS = 8
    _GROW_AT = 8
    _CONNECTIONS_PER_POOL = 16

    def __init__(self, *, socket_idle_s: float) -> None:
        super().__init__()
        self.socket_idle_s = socket_idle_s
        # Space out bursts of buffered snapshot preparation. Permits return on
        # the next loop turn, independently of the connection and response.
        self.preparations = asyncio.Semaphore(4)
        self.pools: list[_TracePool] = []
        self.idle_since = self.loop.time()
        self.verify: ssl.SSLContext | None = None

    def _new_pool(self, timeout: httpx.Timeout, verify: ssl.SSLContext) -> _TracePool:
        # Keep HTTP/1.1 idle socket scans small, with 128 connections across eight pools.
        client = httpx.AsyncClient(
            timeout=timeout,
            verify=verify,
            cookies=CookieJar(policy=_NoResponseCookies()),
            limits=httpx.Limits(
                max_connections=self._CONNECTIONS_PER_POOL,
                max_keepalive_connections=self._CONNECTIONS_PER_POOL,
                # Keep spare sockets across uneven bursts of trace writes. The
                # server still reaps entire quiet pools after five idle seconds.
                keepalive_expiry=self.socket_idle_s,
            ),
        )
        pool = _TracePool(client)
        self.pools.append(pool)
        return pool

    @asynccontextmanager
    async def borrow(self, timeout: httpx.Timeout):
        self.borrowers += 1
        try:
            if self.verify is None:
                from ..core._http_trust import load_trust

                self.verify = await load_trust()
            pool = min(self.pools, key=lambda p: p.users, default=None)
            if pool is None or (pool.users >= self._GROW_AT and len(self.pools) < self._MAX_POOLS):
                pool = self._new_pool(timeout, self.verify)
            pool.users += 1
            try:
                # Give httpcore two turns to claim a socket before it assigns the next
                # request in this pool. Never wait for a response before admitting a peer.
                await pool.start.acquire()
                self.loop.call_soon(self.loop.call_soon, pool.start.release)
                yield pool.client
            finally:
                pool.users -= 1
                if not pool.users:
                    pool.idle_since = self.loop.time()
        finally:
            self.borrowers -= 1
            if not self.borrowers:
                self.idle_since = self.loop.time()
                await self.close_if_idle()

    async def close_idle_pools(self, cutoff: float) -> None:
        # A steady trickle may only use the first pool after a burst. Remove
        # idle siblings before awaiting close so no new borrower sees them.
        stale = [p for p in self.pools if not p.users and p.idle_since <= cutoff]
        if stale:
            self.pools = [p for p in self.pools if p not in stale]
            await asyncio.gather(*(p.client.aclose() for p in stale))

    async def close_if_idle(self) -> None:
        if self.retired and not self.borrowers:
            await self.close_idle_pools(float("inf"))


_SESSION: ContextVar[_Session | None] = ContextVar("timbal_platform_http_session", default=None)


@asynccontextmanager
async def platform_http_session(*, share_trace_pool: bool = False):
    """Reuse connections within one runner invocation, creating clients lazily.

    Nested scopes reuse their live parent. Retiring a scope does not wait for
    detached work: requests in progress retain ownership until their own cleanup.
    HTTP jobs can delegate traces to the server's pool, closed by its shutdown
    flush. An explicit enclosing scope always keeps its own policy.
    """
    inherited = _SESSION.get()
    if inherited is not None and inherited.usable():
        yield
        return
    session = _Session(share_trace_pool=share_trace_pool)
    token = _SESSION.set(session)
    try:
        yield
    finally:
        _SESSION.reset(token)
        session.retired = True
        await session.close_if_idle()


@asynccontextmanager
async def request_client(timeout: httpx.Timeout):
    session = _SESSION.get()
    if session is None or not session.usable():
        async with httpx.AsyncClient(timeout=timeout) as client:
            yield client
        return
    if isinstance(session, _ServerTraceSession):
        async with session.borrow(timeout) as client:
            yield client
        return
    # No await between eligibility, construction and borrowing. Sibling tasks
    # on this event loop cannot retire the session between those operations.
    if session.client is None:
        session.client = httpx.AsyncClient(
            timeout=timeout,
            cookies=CookieJar(policy=_NoResponseCookies()),
        )
    session.borrowers += 1
    try:
        yield session.client
    finally:
        session.borrowers -= 1
        await session.close_if_idle()
