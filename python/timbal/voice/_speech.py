"""Serial speech for one call. A greeting can outlive a turn and still precede its reply."""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import structlog

from ._tasks import reap

if TYPE_CHECKING:
    from .providers import TTSStream

logger = structlog.get_logger("timbal.voice.session")


# Strip markdown formatting before TTS so bold/headers/lists don't get read aloud.
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
# Preserve longer numbers at the start of spoken confirmations, including order IDs and phone numbers.
_MD_NUMBERED_LIST = re.compile(r"^\d{1,3}\.\s+", re.MULTILINE)
_MD_BULLET = re.compile(r"^[-*]\s+", re.MULTILINE)
# A link is said as its words; a bare URL as its domain ("h t t p s colon slash
# slash…" is never what the caller wants, and dropping it whole leaves "The source
# is."). ``[warm]``-style delivery tags have no ``(…)`` after them and are left alone.
_MD_LINK = re.compile(r"\[([^\[\]\n]+)\]\([^)\s]+\)")
# Trailing punctuation belongs to the sentence, not the URL.
_BARE_URL = re.compile(r"\(?\bhttps?://[^\s)]*[^\s).,;:!?…]\)?")
_MD_INLINE_CODE = re.compile(r"`([^`\n]+)`")


def _url_domain(match: re.Match[str]) -> str:
    try:
        host = urlsplit(match.group(0).strip("()")).hostname or ""
    except ValueError:
        return ""
    return host.removeprefix("www.")


# Internal IDs sometimes leak immediately after a sentence/clause terminator.
# Do not match +/hyphens (phone numbers), whitespace-separated IDs, or decimals.
_LEAKED_DIGITS = re.compile(r"(?<!\d)([.!?…;:])\d{12,}")


# Every substitution above needs a digit, a Markdown marker or a URL. Most spoken segments have none.
_SPEECH_MARKER = re.compile(r"[#*`\[\d-]|://")


def _strip_markdown(text: str, *, previous_text: str = "") -> str:
    if not _SPEECH_MARKER.search(text):
        return text
    # A punctuation-only segment may already have been sent to TTS when the
    # number arrives. Carry enough raw context to recognize that boundary.
    prefix = previous_text[-2:]
    text = _LEAKED_DIGITS.sub(r"\1", prefix + text)[len(prefix) :]
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_HEADER.sub("", text)
    text = _MD_NUMBERED_LIST.sub("", text)
    text = _MD_BULLET.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _BARE_URL.sub(_url_domain, text)
    text = _MD_INLINE_CODE.sub(r"\1", text)
    return text


@dataclass(slots=True)
class SpeechQueue:
    """The tail orders speech. Only interruptible tasks belong to the cancellation set."""

    tail: asyncio.Task[None] | None = None
    tasks: set[asyncio.Task[None]] = field(default_factory=set)
    scheduled: str = ""
    boundary: int = 0
    # Until confirmation, keep (text, preceding context) and tool boundaries (None) in speech order.
    deferred: list[tuple[str, str] | None] = field(default_factory=list)
    stream: TTSStream | None = None
    pump: asyncio.Task[None] | None = None
    record: list | None = None

    def start(self, work: Coroutine[Any, Any, None], *, interruptible: bool = True) -> asyncio.Task[None]:
        """Install the next tail. Work that follows speech waits on the previous tail captured at submission."""
        task = asyncio.get_running_loop().create_task(work)
        self.tail = task
        if interruptible:
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        return task

    def reset_text(self) -> None:
        self.scheduled = ""
        self.boundary = 0

    def start_turn(self) -> None:
        # Keep any pending greeting ahead of the new reply.
        self.reset_text()
        self.stream = None
        self.pump = None
        self.record = None

    def take_boundary(self) -> bool:
        """Return whether a new tool boundary should run now, after any scheduled speech."""
        if len(self.scheduled) <= self.boundary or not self.scheduled.strip():
            return False
        self.boundary = len(self.scheduled)
        if self.deferred:
            self.deferred.append(None)
            return False
        return True

    async def cancel_tasks(self, *, shield: bool = False) -> None:
        """Cancel the current batch. Turn cleanup must reach the pump even if cancelled a second time."""
        if not self.tasks:
            return
        pending = tuple(self.tasks)
        for task in pending:
            task.cancel()
        stopped = asyncio.gather(*pending, return_exceptions=True)
        if shield:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(stopped)
        else:
            await stopped
        self.tasks.difference_update(pending)

    async def stop(self) -> bool:
        """Stop speech and report whether a producer could have queued audio while we waited."""
        if not self.tasks and self.stream is None and self.pump is None:
            self.tail = None
            return False
        await self.cancel_tasks()
        self.tail = None
        await self.abort_stream()
        return True

    async def close_turn(self, *, drained: bool) -> None:
        self.tail = None
        if not drained:
            await self.cancel_tasks(shield=True)
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(self.abort_stream())
        self.tasks.clear()

    @staticmethod
    async def wait_for(prev: asyncio.Task | None) -> None:
        if prev is None:
            return
        try:
            # A cancelled predecessor must not kill its successor; cancelling
            # this task must still propagate, including simultaneous cancellation.
            await asyncio.shield(prev)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() or not prev.cancelled():
                raise
        except Exception as e:  # noqa: BLE001 - a failed predecessor must not cancel later speech
            logger.debug("tts_predecessor_failed", error=str(e))

    async def finish_stream(self) -> None:
        """Drain owned resources; cancellation leaves them reachable for abort."""
        stream = self.stream
        pump = self.pump
        if stream is not None:
            try:
                await stream.end()
            except Exception as e:
                logger.debug("tts_stream_end_failed", error=str(e))
                if self.stream is stream and self.pump is pump:
                    await self.abort_stream()
                return
        if pump is not None:
            try:
                await asyncio.wait_for(asyncio.shield(pump), timeout=30.0)
            except TimeoutError:
                logger.warning("tts_stream_drain_timeout")
                if self.stream is stream and self.pump is pump:
                    await self.abort_stream()
                return
            except Exception as e:  # noqa: BLE001 - preserve teardown for any provider failure
                logger.debug("tts_stream_drain_failed", error=str(e))
                if self.stream is stream and self.pump is pump:
                    await self.abort_stream()
                return
        # CancelledError propagates without dropping references. Teardown can
        # now abort the context and cancel its shielded pump, even at a boundary.
        if self.stream is stream:
            self.stream = None
        if self.pump is pump:
            self.pump = None

    async def abort_stream(self) -> None:
        """Barge-in / teardown: stop the streaming context and its pump task."""
        stream = self.stream
        pump = self.pump
        self.stream = None
        self.pump = None
        if stream is not None:
            try:
                await stream.abort()
            except Exception as e:
                logger.debug("tts_stream_abort_failed", error=str(e))
        if pump is not None and not pump.done():
            pump.cancel()
            with contextlib.suppress(Exception):
                await reap(pump)
