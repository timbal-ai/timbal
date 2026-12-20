"""Keep the conversation at the last word played, preserving the model spans as generated."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog

from ..types.content import TextContent
from ..types.message import Message
from ._speech import _strip_markdown
from .playback import map_played_bytes_to_text

if TYPE_CHECKING:
    from ..state.context import RunContext
    from ..state.tracing.span import Span

logger = structlog.get_logger("timbal.voice.session")


@dataclass(slots=True)
class _SavedReply:
    """The original messages for a possible replay and the slice we last wrote in their place."""

    ctx: RunContext
    start: int
    originals: list[Message]
    output: Any
    completed: list[tuple[Message, str]]
    iteration_prefix: str
    assistant_text: str
    written: list[Message]


@dataclass(slots=True)
class UnheardTail:
    """Only a finished reply can be continued. A cancelled fragment is never a script."""

    text: str
    resumable: bool
    heard_before: str = ""
    estimated_bytes: int = 0
    saved: _SavedReply | None = None

    @classmethod
    def split(cls, segments: list[tuple[str, int]], played: int, *, finished: bool) -> tuple[str, UnheardTail]:
        """Split the reply and measure its remaining speech on the same playback timeline."""
        heard = map_played_bytes_to_text(segments, played)
        parts = []
        silent = False
        total = 0
        for text, size in segments:
            if text:
                parts.append(text)
                total += size
                if not size:
                    silent = True
            elif total < played:
                # Count only the part of a greeting, backchannel or filler already played. The rest won't replay.
                total = min(played, total + size)
        spoken = "".join(parts).strip()
        suffix = spoken[len(heard) :].lstrip() if spoken.startswith(heard) else ""
        resumable = finished and bool(suffix)
        remaining_bytes = max(0, total - played)
        if silent and resumable:
            # A silent result still takes time to say on replay. Use the rate of the original speech, excluding fillers.
            voiced_bytes = voiced_chars = 0
            for text, size in segments:
                if text and size:
                    voiced_bytes += size
                    voiced_chars += len(text)
            remaining_bytes = voiced_bytes * len(suffix) // voiced_chars if voiced_chars else 0
        return heard, cls(suffix, resumable, heard_before=spoken.removesuffix(suffix), estimated_bytes=remaining_bytes)

    def replayed_prefix(self, played: int, *, emitted: int, complete: bool) -> str:
        """Use the measured duration once replay finishes. Until then a drained buffer can still be mid-sentence."""
        total = emitted
        if not complete:
            if self.estimated_bytes <= 0:
                return ""
            total = max(self.estimated_bytes, emitted + 1)
        return map_played_bytes_to_text([(self.text, total)], played)

    def cut_memory(
        self,
        ctx: RunContext | None,
        heard: str,
        *,
        start: int,
        completed: list[tuple[Message, str]],
        iteration_prefix: str,
        assistant_text: str,
    ) -> bool:
        """Trim the root. Only keep originals when the caller can still hear the rest."""
        if ctx is None:
            return False
        root = ctx.root_span()
        if root is None or not isinstance(root.memory, list) or not root.memory:
            return False
        start = min(max(0, start), len(root.memory))
        originals = root.memory[start:] if self.resumable else None
        output = root.output
        rewritten = _rewrite_reply_to_heard(
            root,
            heard,
            start=start,
            completed_replies=completed,
            iteration_prefix=iteration_prefix,
            assistant_text=assistant_text,
        )
        if originals is not None:
            self.saved = _SavedReply(
                ctx=ctx,
                start=start,
                originals=originals,
                output=output,
                completed=completed.copy(),
                iteration_prefix=iteration_prefix,
                assistant_text=assistant_text,
                written=root.memory[start:],
            )
        return rewritten

    def restore(self, ctx: RunContext | None, heard: str) -> RunContext | None:
        """Restore the original reply, cutting it again if playback of the tail was interrupted."""
        saved = self.saved
        if saved is None or ctx is not saved.ctx:
            return None
        root = ctx.root_span()
        if root is None or not isinstance(root.memory, list):
            return None
        written = root.memory[saved.start :]
        # A newer turn or compaction owns any replacement, even one with identical text.
        if len(written) != len(saved.written) or any(a is not b for a, b in zip(written, saved.written, strict=True)):
            logger.info("unheard_tail_memory_moved_on", chars=len(self.text))
            return None
        root.memory[saved.start :] = saved.originals
        root.output = saved.output
        heard = heard.strip()
        if heard != self.text:
            _rewrite_reply_to_heard(
                root,
                f"{self.heard_before}{heard}".strip(),
                start=saved.start,
                completed_replies=saved.completed,
                iteration_prefix=saved.iteration_prefix,
                assistant_text=saved.assistant_text,
            )
            saved.written = root.memory[saved.start :]
        else:
            saved.written = saved.originals
        return ctx


def _rewrite_reply_to_heard(
    root: Span,
    heard_text: str,
    *,
    start: int,
    completed_replies: list[tuple[Message, str]],
    iteration_prefix: str,
    assistant_text: str,
) -> bool:
    """Rewrite a turn's assistant messages in ``root.memory`` (from ``start``) and its output to ``heard_text``.

    ``completed_replies`` pairs each finished model message with the reply text before it, ``iteration_prefix``
    is the text before the last iteration, ``assistant_text`` the whole reply. Returns whether anything
    was rewritten.
    """
    # Completed iterations may contain tool_use blocks and must stay in
    # memory, but only their heard text may survive. ``_append_memory`` runs
    # ``without_empty_text_blocks()``, which returns a new ``Message`` copy
    # whenever empty ``TextContent`` blocks were stripped, so match by
    # identity first and fall back to a reverse text+role cursor over this
    # turn's slice of ``root.memory``. The last iteration can also be
    # salvaged by Agent during cancellation before its OutputEvent.
    completed = {id(message): prefix for message, prefix in completed_replies}
    remaining_completed = completed_replies.copy()
    rewritten = False
    last_index = len(root.memory) - 1
    for index in range(last_index, start - 1, -1):
        message = root.memory[index]
        if getattr(message, "role", None) != "assistant":
            continue
        text = message.collect_text()
        if not text:
            continue
        if id(message) in completed:
            prefix = completed[id(message)]
            for comp_idx in range(len(remaining_completed) - 1, -1, -1):
                if remaining_completed[comp_idx][0] is message:
                    remaining_completed.pop(comp_idx)
                    break
        elif index == last_index and (not remaining_completed or remaining_completed[-1][1] != iteration_prefix):
            prefix = iteration_prefix
            iteration_text = assistant_text[len(prefix) :]
            if not iteration_text or not (text.startswith(iteration_text) or iteration_text.startswith(text)):
                continue
        else:
            matched_prefix = None
            for comp_idx in range(len(remaining_completed) - 1, -1, -1):
                comp_msg, comp_prefix = remaining_completed[comp_idx]
                if comp_msg.collect_text() == text:
                    matched_prefix = comp_prefix
                    remaining_completed.pop(comp_idx)
                    break
            if matched_prefix is None:
                continue
            prefix = matched_prefix
        spoken_prefix = _strip_markdown(prefix).strip() if prefix else ""
        spoken_text = _strip_markdown(text).strip()
        remaining = heard_text
        if spoken_prefix:
            remaining = heard_text[len(spoken_prefix) :].lstrip() if heard_text.startswith(spoken_prefix) else ""
        heard_iteration = remaining[: len(spoken_text)].rstrip()
        non_text = [c for c in message.content if not isinstance(c, TextContent)]
        content = [TextContent(text=heard_iteration), *non_text] if heard_iteration else non_text
        heard_reply = Message(
            role="assistant",
            content=content,
            stop_reason=message.stop_reason,
            metadata={**message.metadata, "interrupted": True},
        )
        # Leave the LLM span's original Message intact for observability.
        if content:
            root.memory[index] = heard_reply
        else:
            root.memory.pop(index)
        output = root.output
        if isinstance(output, Message) and (
            output is message or (index == last_index and output.collect_text() == text)
        ):
            root.output = heard_reply
        rewritten = True
    return rewritten
