"""Per-pool request scheduling shared by provider streams and platform traces."""

import asyncio
import time

import httpx


class HTTPPool:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http
        self.users = 0
        self.idle_since = time.monotonic()
        self.start = asyncio.Lock()

    async def wait_to_start(self, loop: asyncio.AbstractEventLoop) -> None:
        # Give httpcore two loop turns to claim a socket before the next
        # request starts on this pool. Other pools start independently.
        await self.start.acquire()
        loop.call_soon(loop.call_soon, self.start.release)
