"""Coalesce concurrent HTTPX trust-store reads without importing a provider or MCP."""

import asyncio
import os
import ssl
import weakref

import httpx

# Loading a CA bundle blocks the loop, and parsing it simultaneously in many
# threads is slower still. Share only overlapping loads with the same trust
# settings. No client credentials, cookies or HTTP connections are shared.
_TRUST_LOADS: weakref.WeakValueDictionary[tuple, asyncio.Future[ssl.SSLContext]] = weakref.WeakValueDictionary()


async def load_trust() -> ssl.SSLContext:
    loop = asyncio.get_running_loop()
    key = (weakref.ref(loop), os.getenv("SSL_CERT_FILE"), os.getenv("SSL_CERT_DIR"))
    pending = _TRUST_LOADS.get(key)
    if pending is None or pending.done():
        pending = loop.run_in_executor(None, httpx.create_ssl_context)
        _TRUST_LOADS[key] = pending
        pending.add_done_callback(_consume_error)  # all openers may leave before a load fails
    return await asyncio.shield(pending)


def _consume_error(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()
