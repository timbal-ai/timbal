"""Waiting for another task without losing a cancellation of the task that waits."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import suppress
from typing import Any


async def reap(*awaitables: Awaitable[Any]) -> None:
    """Wait for children to stop. Propagate child errors and cancellation of the caller.

    With return_exceptions, gather treats a cancelled child as a result. Cancelling
    the caller still cancels the group and raises, including a request made before
    the first await. A caller already unwinding in a finally can still finish cleanup.
    """
    children = [asyncio.ensure_future(awaitable) for awaitable in awaitables]
    if any(not child.done() for child in children):
        await asyncio.gather(*children, return_exceptions=True)
    for child in children:
        if not child.cancelled():
            child.result()


async def cancel_and_reap(*tasks: asyncio.Future[Any] | None) -> None:
    """Stop sibling workers together so cancellation during the first wait cannot strand another."""
    pending = [task for task in tasks if task is not None and not task.done()]
    for task in pending:
        task.cancel()
    await reap(*pending)


async def close_ws_receiver(ws: Any, receiver: asyncio.Task[None] | None, *, drain: bool) -> None:
    """Close the socket and finish its reader, even if a flush or the close handshake was cancelled."""
    closed = False
    try:
        if ws is not None:
            with suppress(Exception):
                await ws.close()
                closed = True
    finally:
        if receiver is not None and not receiver.done():
            # Only a graceful shutdown can rely on the socket ending iteration.
            if not (closed and drain):
                receiver.cancel()
            with suppress(Exception):
                await reap(receiver)


async def close_audio_source(source: AsyncIterator[bytes], pending: asyncio.Future[bytes] | None) -> None:
    """Stop the outstanding read before closing the upstream audio iterator."""
    try:
        with suppress(StopAsyncIteration):
            await cancel_and_reap(pending)
    finally:
        close = getattr(source, "aclose", None)
        if close is not None:
            with suppress(Exception):
                await close()
