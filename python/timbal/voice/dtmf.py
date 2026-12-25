"""Keypad digits (DTMF) the caller presses, collected into one caller turn.

A phone menu ("press 1 for sales") or a caller typing a reference number on the
keypad sends one DTMF event per key. The agent hears none of it as audio, so the
session turns the keys into text: digits are collected until the caller pauses
(``timeout_secs`` with no new key) or presses ``#``, then the whole entry is one
caller turn, ``"Keypad: 4521#"``, as if they had said it.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

logger = structlog.get_logger("timbal.voice.dtmf")

#: RFC 4733 events a telephone keypad sends.
DTMF_DIGITS = frozenset("0123456789*#ABCD")
#: Seconds without a new key before the entry is handed on.
DEFAULT_DTMF_TIMEOUT_SECS = 1.5
#: Longest entry kept; the turn starts at once when it is reached.
MAX_KEYPAD_DIGITS = 32


#: What an entry starts with. The log filter knows it too (``timbal.logs``).
KEYPAD_PREFIX = "Keypad: "
KEYPAD_ENTRY = re.compile(rf"(?<!\S){re.escape(KEYPAD_PREFIX)}[{re.escape(''.join(sorted(DTMF_DIGITS)))}]+(?!\S)")


def keypad_text(digits: str) -> str:
    """How a keypad entry reads in the conversation."""
    return f"{KEYPAD_PREFIX}{digits}"


class KeypadBuffer:
    """Collects keypad digits and hands each completed entry on once.

    ``on_entry`` receives the entry's text (:func:`keypad_text`). Call
    :meth:`feed` on the session's event loop.
    """

    def __init__(self, timeout_secs: float, on_entry: Callable[[str], Awaitable[Any]]) -> None:
        self.timeout_secs = timeout_secs
        self._on_entry = on_entry
        self._digits = ""
        self._timer: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def pending(self) -> str:
        """Digits pressed and not yet handed on."""
        return self._digits

    @property
    def active(self) -> bool:
        """The caller is in the middle of an entry, or it is on its way to the agent."""
        return bool(self._digits or self._tasks)

    def feed(self, digit: str) -> bool:
        """Add one key. Returns whether it was taken."""
        key = (digit or "").strip().upper()
        if self._closed or len(key) != 1 or key not in DTMF_DIGITS:
            return False
        self._digits += key
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if key == "#" or len(self._digits) >= MAX_KEYPAD_DIGITS:
            self._flush()
        else:
            self._timer = asyncio.get_running_loop().call_later(self.timeout_secs, self._flush)
        return True

    def _flush(self) -> None:
        self._timer = None
        digits, self._digits = self._digits, ""
        if not digits or self._closed:
            return
        logger.info("voice_keypad_entry", digits=len(digits))
        task = asyncio.get_running_loop().create_task(self._deliver(keypad_text(digits)), name="voice-keypad-entry")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _deliver(self, text: str) -> None:
        try:
            await self._on_entry(text)
        except Exception as e:  # noqa: BLE001 - a key press must never end the call
            logger.warning("voice_keypad_entry_failed", error=str(e))

    async def aclose(self) -> None:
        """Drop digits not yet handed on and stop entries in flight."""
        self._closed = True
        self._digits = ""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        for task in list(self._tasks):
            task.cancel()
        for task in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
