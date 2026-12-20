"""Slash commands run a tool directly and return its reply without a model step.

Store a marked call before dispatch so a paused command can reopen from the user message.
If the command no longer resolves to its original tool, the agent restores the call and
subjects it to ordinary pending-call checks. Chat recovery reads the same marker.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from uuid_extensions import uuid7

from ..types.content import TextContent, ToolResultContent, ToolUseContent
from ..types.events import BaseEvent, OutputEvent
from ..types.message import Message
from . import tool_calls
from .delivery import deliver_command
from .tool import Tool
from .tool_calls import StepProviders
from .turn_memory import pop_memory

if TYPE_CHECKING:
    from ..state.context import RunContext
    from ..state.tracing.span import Span
    from .agent import Agent
    from .tool_catalog import StepTools

COMMAND_CALL = "command"
_COMMAND_MARK_CHARS = 2_000


def join_command_text(values: list, items: list, chunks: bool) -> list:
    """The content of a slash command's list result with its text items as one text (``delivery="tool"``).

    A list is several values, a line each: glued, [12, 34] reads 1234. An item that ends its own line
    (a table's rows, lines kept with their ends) gets no second break. ``chunks``: a generator yielded
    the values, and strings that follow one another are then pieces of one stream of text, joined as
    they are; any other value still gets its line. ``items`` holds one content item per value
    (``content_factory``). The files follow the text.
    """
    if len(values) != len(items):
        values = [None] * len(items)
    parts: list[str] = []
    files: list = []
    streaming = False  # the text item before this one is a piece of a stream
    for value, item in zip(values, items, strict=True):
        if not isinstance(item, TextContent):
            files.append(item)
            continue
        piece = chunks and isinstance(value, str)
        if parts and not (piece and streaming) and not parts[-1].endswith("\n"):
            parts.append("\n")
        parts.append(item.text)
        streaming = piece
    return [TextContent(text="".join(parts)), *files] if parts else files


@dataclass(slots=True)
class CommandRun:
    """One slash command, including the call to restore if it pauses and the reply before offload."""

    tool: Tool
    call_id: str
    inputs: dict[str, str]
    stored_call: dict
    memory_at: int
    resumed: bool
    delivering: bool
    chunks: bool = False
    answer: list | None = None  # Screened text and files.
    told: str | None = None  # Empty for an answer with no text, None when no result arrived.
    output: OutputEvent | None = None

    async def open(self, path: str, run_context: RunContext) -> AsyncGenerator[BaseEvent, None]:
        tool = self.tool
        if run_context._before_tool_dispatch is not None:
            await run_context._before_tool_dispatch(path, [(self.call_id, tool.name, self.inputs)], command=True)
        # Only tool delivery joins a generator's chunks. An orchestrator supplies its own final answer.
        self.chunks = self.delivering and bool(
            (getattr(tool, "_is_gen", False) or getattr(tool, "_is_async_gen", False))
            and not getattr(tool, "_is_orchestrator", False)
        )
        return tool._stream(**self.inputs)

    def bind(self, event: BaseEvent, run_context: RunContext, policy: StepTools, providers: Mapping[int, str]) -> None:
        """Attach the selected tool's result policy and approval identity before exposing its start."""
        if event.path != self.tool._path:
            return
        span = run_context._trace.get(event.call_id)
        if span is not None:
            tool_calls.record_result_policy(span, policy.runners.get(self.tool.name))
            if (binding := tool_calls.span_binding(self.tool, providers)) is not None:
                span._binding = binding
            if isinstance(providers, StepProviders):
                span._reapproval = providers.reapproval.get(self.call_id)

    def pending_calls(self) -> list[ToolUseContent]:
        """Every nested card belongs to the single command the caller can resume."""
        return [ToolUseContent(id=self.call_id, name=self.tool.name, input=self.inputs)]

    def keep_result(self, current_span: Span, tool_result: Message, output: Any) -> None:
        """Record the screened reply before publishing it.

        Files need the call and result in history. Keep that pair for silent or failed
        commands too. Text is recorded as an assistant reply by delivery. Mark a delivered
        result with a bounded prefix so compaction preserves it without copying a long reply.
        An empty mark denotes a file-only delivery.
        """
        told = None
        files = False
        if self.answer is not None:
            told = ""
            if output is not None:
                told = "".join(item.text for item in self.answer if isinstance(item, TextContent)).strip()
            files = any(not isinstance(item, TextContent) for item in self.answer)
        self.told = told
        if files or not told:
            # (The command's call is the last thing stored: the result follows it.)
            current_span.memory.extend([Message.validate(current_span._memory_dump[-1]), tool_result])
        if not told and not files:
            return  # nothing was delivered
        for c in tool_result.content:
            if isinstance(c, ToolResultContent):
                c.delivered = told[:_COMMAND_MARK_CHARS]

    def reply_or_stop(self, agent: Agent, span: Span, run_id: str, event: OutputEvent) -> bool:
        """Return True for a stop. The caller must forward it before cancelling or draining siblings."""
        if event.output is None:
            return False
        if event.status.code == "cancelled" and event.status.reason in tool_calls.BATCH_STOPS:
            return True
        # Text commands keep nested replies. Tool delivery only publishes the command's screened result.
        if not self.delivering:
            span.memory.append(Message(role="assistant", content=[TextContent(text=str(event.output))]))
        elif self.told is not None and event.path == self.tool._path and event.run_id == run_id:
            self.output = deliver_command(agent, span, self.told, self.answer)
        return False

    def restore(self, span: Span) -> None:
        """A waiting command has no result. Replace any partial text with the stored call for every provider."""
        if span._memory_dump[-1] is self.stored_call:
            span.memory[self.memory_at :] = [Message.validate(self.stored_call)]


def reopen_command(current_span: Span) -> tuple[Message, Any] | None:
    """Remove only a marked call, keeping both forms for restoration if dispatch falls back.

    Replaying the stored call as a model request would change the question ID and ask the
    model for another answer. Legacy unmarked calls still use the pending-call path.
    """
    memory = current_span.memory
    if len(memory) < 2 or memory[-1].metadata.get("kind") != COMMAND_CALL:
        return None
    return pop_memory(current_span)


def _can_resume_command(
    paused: dict[str, Any] | None, call: ToolUseContent, tool: Tool, providers: Mapping[int, str]
) -> bool:
    """A renamed or reassigned command goes back into history for the pending-call checks."""
    if tool.name != call.name:
        return False
    bindings = tool_calls.resume_bindings(paused) if paused is not None else None
    return bindings is None or (
        call.id in bindings
        and tool_calls.matches_binding(tool_calls.tool_binding(tool, providers), paused, call.id, providers)
    )


# One unquoted or wholly quoted word followed by shell whitespace or end of input.
_WORD = re.compile(r"""([^ \t\r\n'"\\]+|'[^']*'|"[^"\\]*")(?:[ \t\r\n]+|\Z)""")


def _command_words(text: str) -> list[str]:
    """Fast path for separate words. Leave escapes, joined quotes and syntax errors to shlex."""
    words = []
    pos = 0
    while pos < len(text):
        match = _WORD.match(text, pos)
        if match is None:
            return shlex.split(text)
        word = match[1]
        words.append(word[1:-1] if word[0] in "'\"" else word)
        pos = match.end()
    return words


def start_command(
    current_span: Span,
    commands: dict[str, Tool],
    providers: Mapping[int, str],
    paused: dict[str, Any] | None,
    reopened: tuple[Message, Any] | None,
    delivering: bool,
) -> CommandRun | None:
    """Resolve a slash command and store the synthetic call a later resume will reopen."""
    memory = current_span.memory
    if not memory or memory[-1].role != "user" or len(memory[-1].content) != 1:
        return None
    content = memory[-1].content[0]
    if not isinstance(content, TextContent) or not content.text.startswith("/"):
        return None

    name, *args = _command_words(content.text)
    tool = commands.get(name.strip("/"))
    if tool is None:
        return None
    if reopened is not None and not _can_resume_command(paused, reopened[0].content[0], tool, providers):
        return None
    # The parameter model handles missing arguments. Extra arguments have always been ignored.
    inputs = dict(zip(tool.params_model.model_fields, args, strict=False))
    call_id = uuid7(as_type="hex")
    if reopened is not None and isinstance(providers, StepProviders):
        old_id = reopened[0].content[0].id
        if old_id in providers.reapproval:
            providers.reapproval[call_id] = providers.reapproval[old_id]
    stored_call = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": call_id, "name": tool.name, "input": inputs}],
        "metadata": {"kind": COMMAND_CALL},
    }
    current_span._memory_dump.append(stored_call)
    return CommandRun(tool, call_id, inputs, stored_call, len(memory), reopened is not None, delivering)
