"""Streaming checks and interruption for one agent model request.

The agent reads raw events directly. Buffer only for guardrails that require a complete reply.
A steerable turn can interrupt a pending read and save the visible part of the answer.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Iterator, Sequence
from typing import TYPE_CHECKING, Any

from ..guardrails.apply import message_text, replace_message_text
from ..guardrails.runner import GuardrailRunner, StreamScrubber
from ..guardrails.types import GuardrailStage
from ..types.content import HostedImageContent, TextContent
from ..types.events import DeltaEvent, OutputEvent
from ..types.events.delta import Text, TextDelta, Thinking, ThinkingDelta
from ..types.message import Message
from .turn_memory import append_memory

if TYPE_CHECKING:
    from .agent import _AgentTurn

_READ_EVENT, _READ_END, _READ_ERROR = 0, 1, 2
_TRUNCATED_STOPS = frozenset({"max_tokens", "max_output_tokens", "length"})
_OUTPUT_STAGES = (GuardrailStage.MODEL_OUTPUT, GuardrailStage.MODEL_STEP)


class _ModelGuardrails:
    """Check visible text across block boundaries. Thinking stays separate, even when IDs coincide."""

    __slots__ = ("buffer", "check_output", "check_step", "rails", "runner", "scrubbers", "text_blocks")

    def __init__(self, runner: GuardrailRunner) -> None:
        self.runner = runner
        self.check_output = runner.has_stage(GuardrailStage.MODEL_OUTPUT)
        self.check_step = runner.has_stage(GuardrailStage.MODEL_STEP)
        buffer = (self.check_output or self.check_step) and runner.needs_buffering(*_OUTPUT_STAGES)
        self.buffer: list[DeltaEvent] | None = [] if buffer else None
        self.rails = runner.scrub_rails(*_OUTPUT_STAGES)
        # One visible stream (None) and one stream per thinking ID, in first-seen order.
        self.scrubbers: dict[str | None, tuple[StreamScrubber, DeltaEvent]] | None = {} if self.rails else None
        self.text_blocks: deque[DeltaEvent] | None = None

    @staticmethod
    def _delta(last: DeltaEvent, kind: str, text: str) -> DeltaEvent:
        return DeltaEvent(
            run_id=last.run_id,
            parent_run_id=last.parent_run_id,
            path=last.path,
            call_id=last.call_id,
            parent_call_id=last.parent_call_id,
            item={"type": kind, "id": last.item.id, kind: text},
        )

    def _release_text(self, text: str, boundaries: list[int], ready: list[DeltaEvent]) -> str:
        """Queue held text on its original blocks and return the part belonging to the current one."""
        assert self.text_blocks is not None
        start = 0
        for end in boundaries:
            previous = self.text_blocks.popleft()
            if end > start:
                ready.append(self._delta(previous, "text_delta", text[start:end]))
            start = end
        if not self.text_blocks:
            return text[start:]
        if start < len(text):
            ready.append(self._delta(self.text_blocks[0], "text_delta", text[start:]))
        return ""

    def accept(self, event: DeltaEvent) -> Sequence[DeltaEvent]:
        """Hold text for a verdict, scrub it as it arrives, or pass it through."""
        if self.buffer is not None:
            self.buffer.append(event)
            return ()
        if self.scrubbers is None:
            return (event,)
        item = event.item
        if isinstance(item, (TextDelta, Text)):
            kind, block = "text_delta", None
        elif isinstance(item, (ThinkingDelta, Thinking)):
            kind, block = "thinking_delta", item.id
        else:
            return (event,)
        previous = self.scrubbers.get(block)
        if previous is None:
            scrubber = StreamScrubber(self.rails)
        else:
            scrubber, last = previous
            if block is None and last.item.id != item.id:
                if self.text_blocks is None:
                    self.text_blocks = deque()
                self.text_blocks.append(last)
                scrubber.mark_boundary()
        self.scrubbers[block] = (scrubber, event)
        stable = scrubber.feed(getattr(item, item.type) or "")
        if not stable and item.type == kind and not scrubber.boundaries:
            return ()
        if block is None and self.text_blocks:
            ready = []
            stable = self._release_text(stable, scrubber.boundaries, ready)
            if stable or item.type != kind:
                setattr(item, item.type, stable)
                ready.append(event)
            return ready
        # A provider may supply the first fragment on the start. Keep the start even if held back.
        setattr(item, item.type, stable)
        return (event,)

    def prepare_replay(self, replacement: str | None) -> None:
        """Replay checked text, keeping unrelated events and clean blocks in their original order."""
        if not self.buffer or (replacement is None and self.scrubbers is None):
            return
        blocks = defaultdict(list)
        for event in self.buffer:
            item = event.item
            if isinstance(item, TextDelta | Text):
                # The output verdict covers all text blocks together, including matches across blocks.
                blocks[("text", None)].append(item)
            elif isinstance(item, ThinkingDelta | Thinking) and self.scrubbers is not None:
                blocks[("thinking", item.id)].append(item)
        for (kind, _), items in blocks.items():
            raw = "".join(getattr(item, item.type) or "" for item in items)
            if kind == "text" and replacement is not None:
                safe = replacement
            else:
                safe = self.runner.scrub_text(raw, *_OUTPUT_STAGES)
            if safe != raw:
                # Offsets no longer correspond after a rewrite. Send the replacement once, on the first piece.
                for item in items:
                    setattr(item, item.type, safe)
                    safe = ""

    def flush(self) -> Iterator[DeltaEvent]:
        """Release each block's tail under the same event identity as its last delta."""
        if self.scrubbers is None:
            return
        for block, (scrubber, last) in self.scrubbers.items():
            tail = scrubber.flush()
            if block is None and self.text_blocks:
                ready = []
                tail = self._release_text(tail, scrubber.boundaries, ready)
                yield from ready
            if tail:
                yield self._delta(last, "text_delta" if block is None else "thinking_delta", tail)
        self.scrubbers.clear()


class _CuttableModelEvents:
    """The model's events, read so that a 'now' cut does not wait for the next one.

    ``async for event in stream`` can only look at the cut when an event arrives, and a provider that has
    stalled (or is slow with its next token) sends none: the message that cut the answer would wait for the
    provider's own timeout. Here the stream is read by a task of its own, and the agent waits for that read
    and for the cut at once. When the cut comes first, the reading task is cancelled where it waits, which
    is inside the stream: the model call ends as interrupted and keeps what it had produced on its span, as
    it does when the turn itself is cancelled there.

    One task for the whole stream, asked for one event at a time:

    - one task, not one per event, so the stream keeps its context variables and its task from one event to
      the next (a deadline taken with ``asyncio.timeout`` belongs to the task that took it);
    - one event at a time, so the stream never runs ahead of the agent: closed between two events, it stops
      at the event the agent stopped at, as when the agent iterated it itself.

    A cancellation of the turn while it reads (an interrupt, a close) is passed on to the stream, which is
    where it landed when the agent awaited the stream directly.
    """

    __slots__ = ("_asked", "_cut", "_cut_waiter", "_done", "_reader", "_slot", "_stream", "call_id", "was_cut")

    def __init__(self, stream: AsyncGenerator, cut: asyncio.Event) -> None:
        self._stream = stream
        self._asked = asyncio.Event()
        self._slot: asyncio.Future | None = None
        self._done = False
        self._cut = cut
        self.was_cut = False
        self.call_id: str | None = None
        self._cut_waiter = asyncio.ensure_future(cut.wait())
        self._reader = asyncio.create_task(self._read())
        # However the reader ends (cancelled before its first step included), a pending read is answered.
        self._reader.add_done_callback(lambda _task: self._answer(_READ_END, None))

    def _answer(self, kind: int, value: Any) -> None:
        slot = self._slot
        if slot is not None and not slot.done():
            slot.set_result((kind, value))

    async def _read(self) -> None:
        stream = self._stream
        try:
            while True:
                await self._asked.wait()  # cancelled here: between two events, the stream is closed below
                self._asked.clear()
                try:
                    event = await stream.__anext__()  # cancelled here: the stream takes it, and says how it ended
                except StopAsyncIteration:
                    return
                self._answer(_READ_EVENT, event)
        except asyncio.CancelledError:
            return  # the agent is done with the stream, or the stream let a cancellation through
        except BaseException as error:  # the stream's own failure: raised where the agent reads it
            self._answer(_READ_ERROR, error)
        finally:
            await stream.aclose()

    def __aiter__(self) -> _CuttableModelEvents:
        return self

    def _taken(self, kind: int, value: Any) -> Any:
        if kind == _READ_EVENT:
            if self.call_id is None and getattr(value, "type", None) == "START":
                self.call_id = value.call_id
            # A completed output wins a simultaneous cut. Other events stay on the model span only.
            if not self._cut.is_set() or isinstance(value, OutputEvent):
                return value
            self.was_cut = True
        self._done = True
        if kind == _READ_ERROR:
            raise value
        raise StopAsyncIteration

    async def __anext__(self) -> Any:
        if self._done or self._reader.done():
            self._done = True
            raise StopAsyncIteration
        slot = self._slot = asyncio.get_running_loop().create_future()
        self._asked.set()
        try:
            await asyncio.wait({slot, self._cut_waiter}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            if slot.done():
                # The read had already ended: its event was on its way to the agent (a task of its own reads
                # the stream, so an event arrives a moment after it was produced). The cancellation never
                # reached the stream. It is the agent's, as it is when it lands on any other of its awaits:
                # handing the event over instead would take the cancellation away, and a turn its user
                # stopped would go on to run the tools the model had just asked for.
                self._done = True
                raise
            # The turn is cancelled while the model is read. Passed on to the stream: it ends the call as
            # interrupted and says so with its last event, which the agent then handles as it always did.
            self._reader.cancel()
            kind, value = await slot
            if kind == _READ_END:
                self._done = True
                raise  # the stream let the cancellation through: so does this
            return self._taken(kind, value)
        if slot.done():
            return self._taken(*slot.result())
        # The cut came first, and the stream has nothing for the agent: the call ends where it is.
        self.was_cut = True
        self._reader.cancel()
        kind, value = await slot
        self._done = True
        if kind == _READ_ERROR:
            raise value
        if self.call_id is None and value is not None:
            self.call_id = value.call_id
        raise StopAsyncIteration

    async def aclose(self) -> None:
        """Stop reading and close the stream (after its reader has let go of it)."""
        self._done = True
        self._cut_waiter.cancel()
        if not self._reader.done():
            self._reader.cancel()
        await asyncio.gather(self._reader, self._cut_waiter, return_exceptions=True)


def _cut_answer(message: Any) -> Message | None:
    """Keep visible text and completed pictures when a 'now' message interrupts the answer."""
    if not isinstance(message, Message):
        return None
    visible = [
        c if isinstance(c, HostedImageContent) else TextContent(text=c.text)
        for c in message.content
        if isinstance(c, HostedImageContent) or (isinstance(c, TextContent) and c.text.strip())
    ]
    if not visible:
        return None
    return Message(role="assistant", content=visible, stop_reason="interrupted", metadata={"interrupted": "steer_now"})


async def _record_cut_answer(
    turn: _AgentTurn, call_id: str | None, checks: _ModelGuardrails | None
) -> dict[str, Any] | None:
    """Record a cut after the stream closes. Return the record only if a partial reply joined memory."""
    turn.needs_salvage = False
    span = turn.run_context._trace.get(call_id) if call_id else None
    partial = _cut_answer(span.output if span is not None else None)
    kept = False
    if partial is not None and (checks is None or checks.buffer is None):
        if checks is not None and checks.scrubbers is not None:
            replace_message_text(partial, checks.runner.scrub_text(message_text(partial), *_OUTPUT_STAGES))
        kept = await append_memory(turn.span, partial)
    record = {"cut": "answer", "kept_chars": len(message_text(partial)) if kept else 0}
    turn.span.metadata.setdefault("steer_now", []).append(record)
    # A picture can be kept even when the character count is zero.
    return record if kept else None


def _empty_at_limit(message: Any) -> bool:
    """A final answer the output limit cut off before any visible text or generated picture."""
    return (
        isinstance(message, Message)
        and message.stop_reason in _TRUNCATED_STOPS
        and not message_text(message).strip()
        and not any(isinstance(c, HostedImageContent) for c in message.content)
    )
