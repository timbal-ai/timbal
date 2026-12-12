"""Waiting for another task without losing a cancellation of the task that waits."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import suppress
from typing import Any


def cancel_requests() -> int:
    """How many cancellations of the running task are pending (``Task.cancelling()``); 0 outside a task."""
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


async def reap(awaitable: Awaitable[Any]) -> None:
    """Wait for ``awaitable`` (most often a task just cancelled, still unwinding) to end. Its result and its own
    cancellation end here; its errors propagate.

    A cancellation of the task that waits is not swallowed with it. ``Task.cancel()`` on a task waiting for another
    passes the request on, so the waiter sees the other task's ``CancelledError``: when cancellations were requested
    of the waiter meanwhile (``Task.cancelling()`` went up), that one is the waiter's and is raised, also when the
    task waited for absorbed it and returned. Swallowed, it leaves a loop told to stop running, and whoever waits for
    the loop (``VoiceSession.run()`` gathering its tasks) waiting for good. A cancellation pending already when the
    wait started is not one of those: a ``finally`` tearing a cancelled task down still waits its tasks out.
    """
    before = cancel_requests()
    try:
        await awaitable
    except asyncio.CancelledError:
        if cancel_requests() > before:
            raise
        return
    if cancel_requests() > before:
        raise asyncio.CancelledError


async def cancel_and_reap(*tasks: asyncio.Future[Any] | None) -> None:
    """Stop sibling workers together so cancellation during the first wait cannot strand another."""
    pending = [task for task in tasks if task is not None and not task.done()]
    for task in pending:
        task.cancel()
    if len(pending) > 1:
        # Wait for all workers even if one fails. Re-raise worker errors below.
        await asyncio.gather(*pending, return_exceptions=True)
    for task in pending:
        await reap(task)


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
