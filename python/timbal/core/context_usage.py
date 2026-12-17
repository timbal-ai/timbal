"""Account for the portion of a model's context window occupied by the current history.

Keep the last measured call separate from a run's cumulative usage. Its token counts cover a
prefix of the history. Estimate the suffix the model has yet to see, including pending tool
results and any new prompt. Compaction may move that boundary toward the start of the list.
"""

from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any

from ..types.content import TextContent, ToolResultContent, ToolUseContent
from ..types.events import OutputEvent
from ..types.message import Message
from .models import base_usage_metric


def _content_chars(c: TextContent | ToolUseContent | ToolResultContent) -> int:
    if isinstance(c, TextContent):
        return len(c.text)
    if isinstance(c, ToolUseContent):
        return len(c.name) + len(str(c.input))
    if isinstance(c, ToolResultContent):
        return sum(len(item.text) for item in c.content if isinstance(item, TextContent))
    return 0


def _estimate_tokens_from_memory(memory: list[Message]) -> int:
    """Rough token estimate from message content. 1 token ≈ 4 chars (standard approximation)."""
    return max(1, sum(_content_chars(c) for msg in memory for c in msg.content) // 4)


# Anthropic cache buckets that sit in the context window but do not start with "input".
_CONTEXT_CACHE_UNITS = frozenset(
    {
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "ephemeral_5m_input_tokens",
        "ephemeral_1h_input_tokens",
    }
)


def usage_unit(key: str) -> str:
    """Strip the provider, any routing profile and the pricing tiers from a usage key."""
    unit = key.rpartition(":")[2]
    return unit if unit.endswith("_tokens") else base_usage_metric(unit)


def _is_context_unit(key: str) -> bool:
    unit = usage_unit(key)
    return (unit.startswith(("input", "output")) and "token" in unit) or unit in _CONTEXT_CACHE_UNITS


def has_context_token_usage(usage: dict | None) -> bool:
    return any(value and _is_context_unit(key) for key, value in (usage or {}).items())


def record_measurement(current_span: Any, event: OutputEvent, messages: int) -> None:
    """Keep the usage of an LLM call that measured context tokens with the messages it covered."""
    if has_context_token_usage(event.usage):
        measurement = {"usage": dict(event.usage), "messages": messages}
        if model_api := event.metadata.get("model_api"):
            measurement["model_api"] = model_api
        current_span.metadata["context_measurement"] = measurement


def context_utilization(context_window: int | None, messages: list[Message], measurement: dict | None) -> float | None:
    """Estimate the fraction of the window in use. An unknown window leaves the decision to the agent."""
    if context_window is None:
        return None
    if not measurement:
        return _estimate_tokens_from_memory(messages) / context_window
    # Anthropic reports cache reads and writes separately from input. Writes appear either
    # as a single bucket or split by TTL. Count each bucket once alongside input and output.
    measured = sum(value for key, value in measurement["usage"].items() if _is_context_unit(key))
    unsent = _estimate_tokens_from_memory(messages[measurement["messages"] :])
    return (measured + unsent) / context_window


def _measured_after_compaction(before: list[Message], measured: int, compacted: list[Message]) -> int:
    """Where a context measurement ends once a compactor turned ``before`` into ``compacted``: how many leading
    messages of ``compacted`` its usage still covers, as an upper bound (``Agent._context_utilization`` estimates
    the rest). The measurement covered ``before[:measured]``. Whatever ``compacted`` holds of ``before[measured:]``
    (the prompt, the calls and results no measured call saw) must be at or after the returned index, or the estimate
    leaves it out and the context window can overflow; measured content put after it is only counted twice.

    Assumes the compactor keeps, in order, the messages it keeps. The unmeasured messages are taken to end the
    history, as many as before, unless one of them is found ahead of that, which moves the boundary to it:

    - kept as the same object;
    - or copied, found by its blocks (``_context_block_keys``: text by role and text, tool calls and results by
      call id). A key the measured messages hold too (text said twice, an id reused across turns) is settled by
      counting: blocks that are measured objects use up measured occurrences, and of the copies left, in history
      order, the earliest stand for measured occurrences and the rest for unmeasured ones, as many as there were.

    If a counted tail block is missing, it may have been rewritten (for example a truncated prompt) anywhere
    before the last note. In that case, include only history we can trace to the measured side of the boundary.

    Blocks without a key (thinking, files, custom content) are estimated at nothing, so they cannot move the
    boundary. A summary or note the compactor put ahead of the boundary stands for measured messages it took out;
    one put after it is estimated.
    """
    unmeasured = before[measured:]
    end = max(0, len(compacted) - len(unmeasured))
    if not unmeasured or not end or before == compacted:  # Message has no __eq__: the same objects, in order
        return end
    waiting = {id(message) for message in unmeasured}
    end = next((i for i in range(end) if id(compacted[i]) in waiting), end)
    tail_blocks = [pair for message in unmeasured for pair in _context_block_keys(message)]
    if not tail_blocks or not end:
        return end

    # Match surviving blocks by identity first. For rebuilt blocks, text can repeat and tool IDs can be reused
    # across turns. Keep a count on both sides so a copy added after the prompt cannot advance the measurement.
    # ``*_objs`` hold ``id(block)``, the block object's identity (all blocks stay alive for the call), never the
    # tool-call id ``block.id``, which is part of the key.
    tail_left = Counter(key for key, _ in tail_blocks)
    tail_objs = {block_ref for _, block_ref in tail_blocks}
    measured_left = Counter()
    measured_objs = set()
    for message in before[:measured]:
        for key, block_ref in _context_block_keys(message):
            if key in tail_left:
                measured_left[key] += 1
                measured_objs.add(block_ref)
    rebuilt = defaultdict(list)
    for i, message in enumerate(compacted):
        for key, block_ref in _context_block_keys(message):
            if key not in tail_left:
                continue
            if key not in measured_left or (block_ref in tail_objs and block_ref not in measured_objs):
                tail_left[key] -= 1
                end = min(end, i)
            elif block_ref in measured_objs and block_ref not in tail_objs and measured_left[key] > 0:
                measured_left[key] -= 1
            else:
                rebuilt[key].append(i)

    for key, indices in rebuilt.items():
        # In history order, only the earliest copies can use the remaining measured occurrences. Reserve enough
        # copies for the original unmeasured occurrences, even if compaction removed some earlier messages.
        covered = max(0, min(measured_left[key], len(indices) - tail_left[key]))
        if covered < len(indices):
            end = min(end, indices[covered])
            tail_left[key] -= len(indices) - covered
    if any(count > 0 for count in tail_left.values()):
        return _retained_measured_prefix(before[:measured], compacted, end)
    return end


def _retained_measured_prefix(measured: list[Message], compacted: list[Message], end: int) -> int:
    """Find the measured prefix when a tail block was dropped or rewritten and its new position is unknown."""
    # A retained measured message anchors the boundary even when a summary precedes it. Use its first occurrence
    # so an appended duplicate cannot pull an intervening rewrite into the measurement.
    positions = {id(compacted[i]): i for i in reversed(range(end))}
    covered = 0
    for original in measured:
        if covered == end:
            break
        position = positions.get(id(original))
        if position is not None and position >= covered:
            covered = position + 1
        else:
            # A strategy may rebuild the measured messages too. Credit exact copies in order, without skipping
            # over unknown output to reach a copy: that output could be the rewritten prompt.
            candidate = compacted[covered]
            if candidate.role == original.role and candidate.content == original.content:
                covered += 1
    return covered


def _context_block_keys(message: Message) -> Iterator[tuple[tuple[str, ...], int]]:
    """The blocks of ``message`` the context estimate counts (``_content_chars``), each as ``(key, id(block))``: a key
    a copy of the block shares (text by role and text, a tool call or result by type and call id), and the identity
    of the block object itself."""
    for block in message.content:
        if isinstance(block, TextContent):
            yield (block.type, message.role, block.text), id(block)
        elif isinstance(block, (ToolUseContent, ToolResultContent)):
            yield (block.type, block.id), id(block)
