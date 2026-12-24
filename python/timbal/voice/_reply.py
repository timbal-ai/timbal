"""One agent reply, across streamed deltas, tool calls and an optional empty-answer retry.

The generating task owns this state. A later turn can replace the session's active run
while this one is still closing. Keep playback, heard memory and all I/O on VoiceSession.
"""

from __future__ import annotations

import unicodedata
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.session_scheduler import Followup
    from ..types.events import Event
    from ..types.message import Message


@dataclass(slots=True)
class Reply:
    """Only the outer model speaks. Its final message covers just the current step."""

    user_text: str
    followup: Followup | None
    speculative: bool
    llm_path: str | None
    stream: AsyncGenerator[Event, None] | None = None
    phase: str = "init"
    speculative_run_id: str | None = None
    interrupted: bool = False
    completed: bool = False
    returned_calls: set[str] = field(default_factory=set)

    text: str = ""
    prefix: str = ""  # Everything before this model step, including the separator.
    buffer: str = ""
    streamed_tools: dict[str, set[str]] = field(default_factory=dict)
    steps: int = 0
    first_memory: list[Message] | None = None
    empty: bool = False
    retry_blocked: bool = False

    def start_step(self, memory: list[Message] | None) -> None:
        self.steps += 1
        self.streamed_tools.clear()
        if self.steps == 1 and isinstance(memory, list):
            # The root memory grows in place as the agent runs.
            self.first_memory = list(memory)

    def can_retry(self) -> bool:
        return (
            self.empty
            and not self.retry_blocked
            and self.steps == 1
            and bool(self.first_memory)
            and not self.text.strip()
            and not self.buffer.strip()
        )

    def count_streamed_tool(self, target: str, item_id: str) -> bool:
        """Arm each streamed item once, under the tool that will actually run."""
        ids = self.streamed_tools.get(target)
        if ids is None:
            self.streamed_tools[target] = {item_id}
        elif item_id in ids:
            return False
        else:
            ids.add(item_id)
        return True

    def consume_streamed_tool(self, target: str) -> bool:
        # Item IDs and final call IDs can differ. Each final call covers one
        # announcement for the same target, regardless of which IDs overlap.
        ids = self.streamed_tools.get(target)
        if not ids:
            return False
        ids.pop()
        return True

    def append(self, chunk: str) -> str:
        # Join model steps the same way for streamed and final-only answers.
        if len(self.text) == len(self.prefix) and self.text and not self.text[-1].isspace() and not chunk[0].isspace():
            self.prefix += " "
            chunk = " " + chunk
        self.text += chunk
        return chunk

    def reconcile(self, final: str) -> str | None:
        """Return just the missing UI delta. A provider can even omit a leading block."""
        if len(self.text) == len(self.prefix):
            return self.append(final) if final else None
        streamed = self.text[len(self.prefix) :]
        merged, delta = _reconcile_final_assistant_text(streamed, final)
        if delta is not None:
            self.text = self.prefix + merged
        return delta

    def pending_speech(self, scheduled: str, final: str) -> str:
        """Prefer the provider's final spelling, then the stream, including Unicode variants."""
        if final.strip():
            canonical = self.prefix + final
            tail = _pending_tts_after_scheduled(scheduled, canonical)
            if tail.strip() or canonical == self.text:
                return tail
        return _pending_tts_after_scheduled(scheduled, self.text) if self.text.strip() else ""


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _nfc_aligned_prefix_end(final_assistant: str, scheduled: str) -> int | None:
    """Character index in ``final_assistant`` after a prefix whose NFC equals NFC(``scheduled``)."""
    sn = _nfc(scheduled)
    if not sn:
        return 0
    acc = ""
    for i, ch in enumerate(final_assistant):
        acc += ch
        na = _nfc(acc)
        if na == sn:
            return i + 1
        if not sn.startswith(na):
            return None
    return None


def _pending_tts_after_scheduled(scheduled: str, final_assistant: str) -> str:
    """Substring of ``final_assistant`` not yet passed to TTS this turn.

    We concatenate every ``_schedule_tts`` argument into ``scheduled``; if streaming
    flush rules skip a tail (or a delta is dropped), this catches it at LLM OUTPUT.

    Uses NFC-aligned prefix matching because the streamed deltas and the terminal
    ``Message`` text can differ in Unicode normalization (Gemini / OpenAI-compatible).
    """
    if not final_assistant:
        return ""
    if not scheduled:
        return final_assistant
    if final_assistant.startswith(scheduled):
        return final_assistant[len(scheduled) :]
    end = _nfc_aligned_prefix_end(final_assistant, scheduled)
    if end is not None:
        return final_assistant[end:]
    return ""


def _reconcile_final_assistant_text(streamed: str, final_text: str) -> tuple[str, str | None]:
    """If the model's final ``Message`` extends streamed deltas, return (canonical, suffix).

    Some providers stream only a prefix then put the full reply on the terminal
    ``OutputEvent``; without this, the UI and TTS stop at the streamed prefix.

    If a leading ``Text`` block was skipped and only tail deltas were processed,
    ``streamed`` can equal ``final_text``'s suffix — recover the missing prefix.
    """
    if not final_text or final_text == streamed:
        return streamed, None
    if not streamed:
        return final_text, final_text
    if final_text.startswith(streamed) and len(final_text) > len(streamed):
        return final_text, final_text[len(streamed) :]
    end = _nfc_aligned_prefix_end(final_text, streamed)
    if end is not None and end < len(final_text):
        return final_text, final_text[end:]
    # Tail-only stream (e.g. missed first ``Text`` item): require non-trivial overlap.
    if len(final_text) > len(streamed) >= 12 and final_text.endswith(streamed):
        prefix = final_text[: -len(streamed)]
        if prefix.strip():
            return final_text, prefix
    return streamed, None
