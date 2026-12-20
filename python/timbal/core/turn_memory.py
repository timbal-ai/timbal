"""Keep an agent's current history and its serialized trace in sync.

Repair interrupted calls before adding a new prompt. A paused turn instead resumes its pending
calls in core.resume. Compaction may replace either history list. Read both from the current span.
"""

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

import structlog

from ..types.content import CustomContent, TextContent, ToolResultContent, ToolUseContent, _tool_result_content
from ..types.message import Message
from ..utils.serialization import dump_trace, refresh_message_dumps
from .context_usage import usage_unit

if TYPE_CHECKING:
    from ..state.tracing.span import Span


logger = structlog.get_logger("timbal.core.agent")

# For a call of an interrupted batch that has no result at all: nobody saw how it ended.
INTERRUPTED_TOOL_RESULT = (
    "[Interrupted] The turn was cut before this call's result was recorded. It may have run: "
    "check before running it again."
)
"""Tool result for a call a 'now' message cut (``ChatSession.send(mode="now")``)."""


async def snapshot_memory(current_span: "Span", can_reuse_dump: bool) -> None:
    """Serialize history after background completions and prompt updates have joined the turn."""
    prev_dump = getattr(current_span, "_prev_memory_dump", None)
    if prev_dump is not None and can_reuse_dump and "compaction" not in current_span.metadata:
        # Reuse the already-serialized previous messages; only dump new ones
        # (prompt + any synthetic tool results added by repair_history,
        # plus background completion notices injected above, which go after the earlier turns).
        # If compaction ran it rewrites memory, invalidating the cached dump.
        new_messages = current_span.memory[len(prev_dump) :]
        current_span._memory_dump = prev_dump + await dump_trace(new_messages)
    elif not can_reuse_dump and current_span.memory is not None:
        current_span._memory_dump = await refresh_message_dumps(current_span.memory, prev_dump or ())
    else:
        current_span._memory_dump = await dump_trace(current_span.memory)


async def append_memory(current_span: "Span", message: Message) -> bool:
    """Append a nonempty message to both views of the current history. Compaction may replace either list."""
    message = message.without_empty_text_blocks()
    if message is None:
        return False
    current_span.memory.append(message)
    current_span._memory_dump.append(await dump_trace(message))
    return True


def pop_memory(current_span: "Span") -> tuple[Message, Any]:
    """Take back a stored message and its matching dump, preserving both for command replay."""
    return current_span.memory.pop(), current_span._memory_dump.pop()


def tool_result_message(result: ToolResultContent, position: int | None) -> Message:
    """Live and repaired tool replies carry the same position for a repeated call ID."""
    metadata = {"tool_call_index": position} if position is not None else None
    return Message(role="tool", content=[result], metadata=metadata)


def _interrupted_result(call_id: str, text: str, position: int | None = None) -> Message:
    result = _tool_result_content(call_id, text, interrupted=True, pinned=False)
    return tool_result_message(result, position)


def _first_unpaired(messages: list[Message], start: int = 0) -> int:
    """Index of the first batch or stray result needing repair, or the end of a valid history."""
    pending: dict[str, int] = {}
    batch = start
    for index in range(start, len(messages)):
        message = messages[index]
        if message.role == "assistant":
            if pending and message.without_empty_text_blocks() is not None:
                return batch
            if not pending:
                batch = index
            for c in message.content:
                if isinstance(c, ToolUseContent) and not c.is_server_tool_use:
                    pending[c.id] = pending.get(c.id, 0) + 1
            continue
        # Empty text is stripped before replay. Chat Completions sends only the first result of a
        # message, so a result alongside any other surviving block must be split out.
        if len(message.content) > 1:
            message = message.without_empty_text_blocks()
            if message is None:
                continue
        for c in message.content:
            if isinstance(c, ToolResultContent):
                count = pending.get(c.id, 0)
                if not count or len(message.content) > 1:
                    return batch if pending else index
                if count == 1:
                    del pending[c.id]
                else:
                    pending[c.id] = count - 1
            elif pending and not (isinstance(c, TextContent) and c.text == ""):
                return batch
    return batch if pending else len(messages)


def _missing_positions(
    batch: list[str], recorded: list[tuple[int | None, Message]], missing: list[str]
) -> dict[str, list[int]]:
    """Find the unrecorded positions of shared IDs. A result's order says nothing about which call finished."""
    done: dict[str, set[int]] = defaultdict(set)
    for _, message in recorded:
        position = message.metadata.get("tool_call_index")
        if type(position) is int:
            done[message.content[0].id].add(position)
    if not done:
        return {}
    # Count client calls only, as in resume.pending_calls. Pop in request order.
    remaining: dict[str, list[int]] = defaultdict(list)
    for i in reversed(range(len(batch))):
        key = batch[i]
        if key in done and i not in done[key]:
            remaining[key].append(i)
    # A legacy, mixed or invalid set of receipts cannot establish which sibling is missing.
    return {key: remaining[key] for key, n in Counter(missing).items() if len(remaining[key]) == n}


def _answer_turn(
    assistants: list[Message], replies: list[Message], report: dict[str, list[str]], *, first_result_only: bool
) -> list[tuple[int | None, Message]]:
    """Pair results with their calls. Keep the source position within the turn for each piece that was sent."""
    batches = [
        [c.id for c in message.content if isinstance(c, ToolUseContent) and not c.is_server_tool_use]
        for message in assistants
    ]
    remaining = Counter(call_id for batch in batches for call_id in batch)
    # Keep each receipt's position: parallel calls can finish in any order, including calls sharing an ID.
    receipts: dict[str, list[tuple[int, int | None, Message, bool]]] = defaultdict(list)
    rest: list[tuple[int | None, Message]] = []
    position = 0
    after_content = False
    for source, message in enumerate(replies, start=len(assistants)):
        other = []
        saw_result = False
        # A mixed message's metadata belongs to the text/files we keep in the conversation.
        result_metadata = message.metadata or None
        if result_metadata and any(not isinstance(c, ToolResultContent) for c in message.content):
            result_metadata = None
        for c in message.content:
            if not isinstance(c, ToolResultContent):
                other.append(c)
                after_content = True
                continue
            # Chat Completions serializes only the first result in a mixed message, even if repair drops it.
            origin = None if first_result_only and saw_result else source
            saw_result = True
            if remaining[c.id] == 0:
                report["dropped"].append(c.id)
                continue
            remaining[c.id] -= 1
            single = len(message.content) == 1
            receipt = message if single else Message(role="tool", content=[c], metadata=result_metadata)
            moved = after_content or not single
            receipts[c.id].append((position, origin, receipt, moved))
            position += 1
        if len(other) == len(message.content):
            rest.append((source, message))
        elif other:
            # Once its results are split off, the remaining text/files form a user message on both APIs.
            remainder = Message(
                role="user" if message.role == "tool" else message.role,
                content=other,
                stop_reason=message.stop_reason,
                metadata=message.metadata or None,
            )
            rest.append((None if first_result_only else source, remainder))
    answers: list[list[tuple[int | None, Message]]] = [[] for _ in batches]
    # If adjacent assistant messages reuse an ID and only one result follows, keep it with the closest
    # call. Consume from the end so that when both have results their recorded order is preserved.
    for index in reversed(range(len(batches))):
        recorded = []
        missing = []
        for call_id in batches[index]:
            if receipts[call_id]:
                recorded.append(receipts[call_id].pop())
            else:
                missing.append(call_id)
        for _, origin, receipt, moved in sorted(recorded, key=lambda item: item[0]):
            if moved or index < len(batches) - 1:
                report["moved"].append(receipt.content[0].id)
            answers[index].append((origin, receipt))
        report["answered"].extend(missing)
        if missing:
            batch = batches[index]
            positions = (
                _missing_positions(batch, answers[index], missing) if recorded and len(set(batch)) < len(batch) else {}
            )
            for call_id in missing:
                slot = positions[call_id].pop() if call_id in positions else None
                answers[index].append((None, _interrupted_result(call_id, INTERRUPTED_TOOL_RESULT, slot)))

    rebuilt = []
    for source, (assistant, results) in enumerate(zip(assistants, answers, strict=True)):
        rebuilt.append((source, assistant))
        rebuilt.extend(results)
    return rebuilt + rest


def _answer_every_call(memory: list[Message], measurement: dict | None = None) -> dict[str, list[str]] | None:
    """Repair loaded history in place, keeping valid histories and their messages intact.

    Anthropic merges adjacent assistant messages and adjacent user/tool messages. Chat Completions
    requires a separate result immediately after the assistant message that issued each batch of calls.
    Within each batch keep recorded results in their original order, then fill missing occurrences.
    Move the measurement boundary with those results, stopping at the first piece the model never saw.
    """
    first = _first_unpaired(memory)
    if first == len(memory):
        return None
    # Group by what providers see, but apply each repair to the stored messages. resolve_memory
    # needs their original positions for token measurements and their identities for compaction.
    visible: list[Message] = []
    positions: list[int] = []
    originals: dict[int, Message] = {}
    for position in range(first, len(memory)):
        message = memory[position]
        cleaned = message.without_empty_text_blocks()
        if cleaned is not None:
            visible.append(cleaned)
            positions.append(position)
            if cleaned is not message:
                originals[id(cleaned)] = message
    report: dict[str, list[str]] = {"answered": [], "moved": [], "dropped": []}
    # Only the repaired suffix needs provenance. Positions distinguish repeated uses of the same Message.
    rebuilt: list[tuple[int | None, Message]] = []
    copied = first
    first_result_only = measurement is not None and _first_result_only(measurement)
    start = 0
    while start < len(visible):
        split = start
        while split < len(visible) and visible[split].role == "assistant":
            split += 1
        end = split
        if split == start:
            end += 1  # With no pending batch, only this message's stray results need dropping.
        else:
            while end < len(visible) and visible[end].role != "assistant":
                end += 1
        repaired = _answer_turn(visible[start:split], visible[split:end], report, first_result_only=first_result_only)
        # Leave the common suffix in the original list, including any invisible messages in its gaps.
        last = end - 1
        while last > start and repaired and repaired[-1][0] == last - start and repaired[-1][1] is visible[last]:
            repaired.pop()
            last -= 1
        rebuilt.extend(enumerate(memory[copied : positions[start]], start=copied))
        rebuilt.extend(
            (positions[start + source] if source is not None else None, originals.get(id(message), message))
            for source, message in repaired
        )
        copied = positions[last] + 1
        start = _first_unpaired(visible, end)
    memory[first:copied] = [message for _, message in rebuilt]
    if measurement is not None and first < measurement["messages"]:
        measured = measurement["messages"]
        # The suffix from `copied` onward stayed in place after the repaired region.
        unchanged_covered = max(0, measured - copied)
        measurement["messages"] = next(
            (i for i, (source, _) in enumerate(rebuilt, start=first) if source is None or source >= measured),
            first + len(rebuilt) + unchanged_covered,
        )
    return report


def _first_result_only(measurement: dict) -> bool:
    """Whether a measured request could have omitted siblings of its first tool result."""
    if "model_api" in measurement:
        return measurement["model_api"] not in {"messages", "responses", "in_process"}
    # Older measurements lack the request API. Native Anthropic uses input_tokens/output_tokens;
    # Chat Completions (including timbal/auto routed to Claude) uses input_text_tokens/output_text_tokens.
    usage = measurement["usage"]
    return not any(
        key.startswith("test/model:")
        or (key.startswith("anthropic/") and usage_unit(key) in {"input_tokens", "output_tokens"})
        for key in usage
    )


def repair_history(memory: list[Message], measurement: dict | None, *, model: Any, path: str) -> None:
    """Repair a non-paused history before a fresh prompt, preserving the measured prefix.

    For a trailing request keep the original failure text for local calls and put errors for
    Anthropic server tools inline. Then pair results throughout the history, filling gaps
    with interruption notices. Never use these placeholders to answer a pending approval.
    """
    if not memory:
        # A voice CONTINUE merge can pop every entry of a one-turn memory
        # (fragment user + interrupted assistant) — nothing to fulfill.
        return
    model_provider = None
    # Iterate in reverse: if any non-tool_use content follows a server_tool_use,
    # the LLM already continued past it — no synthetic result needed.
    has_followup_after_server_tool_use = False
    last = len(memory) - 1
    assistant = memory[last]
    inline_errors = []
    for content in reversed(assistant.content):
        if content.type != "tool_use":
            has_followup_after_server_tool_use = True
            continue
        if content.is_server_tool_use:
            if has_followup_after_server_tool_use:
                continue
            if model_provider is None:
                model_provider = str(model).split("/", 1)[0]
            if model_provider == "anthropic":
                kind = (
                    "tool_search_tool_result"
                    if content.name.startswith("tool_search_tool")
                    else "web_search_tool_result"
                )
                inline_errors.append(
                    CustomContent(
                        value={
                            "type": kind,
                            "tool_use_id": content.id,
                            "content": {"type": f"{kind}_error", "error_code": "unavailable"},
                        },
                    )
                )
            else:
                logger.warning(
                    "Interrupted server tool use on unsupported provider; skipping synthetic error result.",
                    provider=model_provider,
                    tool_use_id=content.id,
                )
        else:
            memory.append(_interrupted_result(content.id, "ERROR: There was an unexpected error executing the tool."))
    if inline_errors:
        # The loaded message may also be held by the parent trace or a background handoff.
        memory[last] = Message(
            role=assistant.role,
            content=[*assistant.content, *inline_errors],
            stop_reason=assistant.stop_reason,
            metadata=assistant.metadata,
        )
        if measurement is not None:
            measurement["messages"] = min(measurement["messages"], last)
    # Unanswered calls in earlier batches would otherwise be eligible to run again after the new prompt.
    repaired = _answer_every_call(memory, measurement)
    if repaired is not None:
        logger.warning("Answered tool calls the history left without a result.", path=path, **repaired)
