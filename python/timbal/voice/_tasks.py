"""Waiting for another task without losing a cancellation of the task that waits."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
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
