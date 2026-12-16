"""Recognize pending calls in stored traces before redaction or replay."""

from typing import Any

from ..errors import RunCancelled
from ..types.content import ToolResultContent, ToolUseContent
from ..types.message import Message
from .tool_calls import PAUSE_REASONS, IndexedCall, index_repeated


def last_assistant(memory: list[Message]) -> int | None:
    """Locate the start of the batch to protect during compaction or check on resume."""
    for i in range(len(memory) - 1, -1, -1):
        if memory[i].role == "assistant":
            return i
    return None


def pending_calls(memory: list[Message] | None, split: int | None = None) -> list[ToolUseContent]:
    """Match only the last assistant's client calls to results that follow, preserving request order."""
    if not memory:
        return []
    if split is None:
        if len(memory) == 1 and memory[0].role != "assistant":
            return []
        # A single tool finishing a step is the common case. Verify both blocks and their actual IDs.
        last = memory[-1]
        if last.role == "tool" and len(last.content) == 1:
            request = memory[-2]
            if request.role == "assistant" and len(request.content) == 1:
                call, answer = request.content[0], last.content[0]
                if isinstance(call, ToolUseContent) and not call.is_server_tool_use:
                    if not isinstance(answer, ToolResultContent) or answer.id != call.id:
                        return [call]
                return []
        split = last_assistant(memory)
        if split is None:
            return []
    request = memory[split]
    calls: dict[str, ToolUseContent] = {}
    for call in request.content:
        if isinstance(call, ToolUseContent) and not call.is_server_tool_use:
            if call.id in calls:
                return _repeated_calls(request, memory[split + 1 :])
            calls[call.id] = call
    if not calls:
        return []
    for reply in memory[split + 1 :]:
        for result in reply.content:
            if isinstance(result, ToolResultContent):
                calls.pop(result.id, None)
    return list(calls.values())


def _repeated_calls(request: Message, replies: list[Message]) -> list[ToolUseContent]:
    """Use original positions only for shared IDs. Completion order cannot identify the waiting sibling."""
    calls = [c for c in request.content if isinstance(c, ToolUseContent) and not c.is_server_tool_use]
    indexed = index_repeated(calls)
    if not replies:
        return indexed
    results: dict[str, list[Any]] = {}
    for message in replies:
        for result in message.content:
            if isinstance(result, ToolResultContent):
                results.setdefault(result.id, []).append(message.metadata.get("tool_call_index"))
    positions: dict[str, set[int]] = {}
    for call in indexed:
        if type(call) is IndexedCall:
            positions.setdefault(call.id, set()).add(call.position)
    for call_id, waiting in positions.items():
        completed = results.get(call_id, [])
        if len(completed) == len(waiting) and all(index is None for index in completed):
            # A fully answered legacy batch needs no position data.
            waiting.clear()
            continue
        for index in completed:
            if type(index) is not int or index not in waiting:
                raise RunCancelled("Cannot safely identify the waiting call for a repeated tool ID.")
            waiting.remove(index)
    return [
        call
        for call in indexed
        if (call.position in positions[call.id] if type(call) is IndexedCall else call.id not in results)
    ]


def is_pause(status: Any) -> bool:
    """Whether a turn ended paused for approval or input, so the next one resumes it."""
    if isinstance(status, dict):
        code, reason = status.get("code"), status.get("reason")
    elif status is not None:
        code, reason = status.code, status.reason
    else:
        return False
    return code == "cancelled" and reason in PAUSE_REASONS
