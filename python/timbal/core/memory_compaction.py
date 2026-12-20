"""Memory compaction strategies for reducing context window usage.

Apply compaction to conversation memory before sending to the LLM to avoid
exceeding context limits. Strategies can be composed (applied in order).
"""

import asyncio
import inspect
import json
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import structlog
from uuid_extensions import uuid7

from ..types.content import CustomContent, TextContent, ToolResultContent, ToolUseContent
from ..types.message import RUNTIME_SOURCE, Message
from .background_compaction import _on_worker_thread
from .tool_result_offload import read_offloaded_call

logger = structlog.get_logger("timbal.core.memory_compaction")

MemoryCompactor = Callable[[list[Message]], list[Message]] | Callable[[list[Message]], Awaitable[list[Message]]]
"""A compactor receives a list of messages and returns a (possibly modified) list.
Can be sync or async."""

__all__ = [
    "MemoryCompactor",
    "compact_tool_results",
    "keep_last_n_messages",
    "keep_last_n_turns",
    "summarize",
]

_SUMMARY_MARKER = "[Conversation Summary]"
_VERBATIM_MARKER = "[Verbatim User Messages]"
_TRANSCRIPT_MARKER = "[Compacted Transcripts]"
_NOTE_MARKER = "[Note]"
_REHYDRATED_MARKER = "[Rehydrated Context]"
# Opening note for a windowed transcript that would otherwise start on assistant/tool.
# ``summarize`` gets the same guarantee by injecting its summary as a user message.
# Tagged runtime so it is not a turn boundary and not "the user's own words".
_EARLIER_CONVERSATION_NOTE = "(earlier conversation)"
_COMPACTION_NOTE_KIND = "compaction_note"
_SECTION_MARKERS = (_SUMMARY_MARKER, _VERBATIM_MARKER, _TRANSCRIPT_MARKER, _NOTE_MARKER, _REHYDRATED_MARKER)
_VERBATIM_SEPARATOR = "\n----8<----\n"
_VERBATIM_HEADER = "The user's own messages from the compacted region, verbatim, oldest first:"
_VERBATIM_TRIMMED_NOTE = (
    "[Earlier user messages were dropped from this section; they are covered by the summary above.]"
)
_MAX_TRANSCRIPT_HANDLES = 5

# The continuation guidance is deliberately conservative: post-compaction "continue without
# asking" instructions are the most reported failure mode of lossy compaction (the model acts
# on a mischaracterized summary). The user's verbatim words always outrank the summary.
_CONTINUATION_NOTE = (
    "The earlier conversation was compacted into the summary above. Treat the user's explicit "
    "instructions (see the Verbatim User Messages section when present) as ground truth over "
    "the summary. Do not assume a next step the user has not explicitly requested; when "
    "uncertain about intent, ask the user before acting."
)


async def run_compactors(
    strategies: MemoryCompactor | list[MemoryCompactor],
    memory: list[Message],
    model: str,
    offload_store: Any,
    *,
    workers: list | None = None,
) -> tuple[list[Message], list[dict]]:
    """Apply strategies in order. Only a background pass tracks sync calls on worker threads."""
    steps = []
    compactors = strategies if isinstance(strategies, list) else (strategies,)
    for compactor in compactors:
        state = getattr(compactor, "_state", None)
        binding = getattr(compactor, "_summary_binding", None) if state is not None else None
        before = len(memory)
        if isinstance(binding, ContextVar):
            # A shared summarize() must never keep another agent's model or transcript store.
            token = binding.set((model, offload_store))
            try:
                memory = await compactor(memory)
            finally:
                binding.reset(token)
        else:
            # Custom strategies using the original state dictionary still receive their defaults.
            if state is not None:
                state["agent_model"] = model
                if "store" in state and state["store"] is None:
                    state["store"] = offload_store
            if asyncio.iscoroutinefunction(compactor):
                memory = await compactor(memory)
            elif workers is not None:
                memory = await _on_worker_thread(compactor, memory, workers)
            else:
                memory = compactor(memory)
        try:
            name = compactor.__name__
        except AttributeError:
            name = repr(compactor)
        steps.append({"compactor": name, "before": before, "after": len(memory)})
    return memory, steps


def record_compaction(current_span: Any, utilization: float | None, steps: list[dict], **extra: Any) -> None:
    prior = current_span.metadata.get("compaction")
    passes = (prior.get("passes", 1) + 1) if isinstance(prior, dict) else 1
    current_span.metadata["compaction"] = {
        "triggered": True,
        "utilization": round(utilization, 4) if utilization is not None else None,
        "steps": steps,
        # Number of times compaction fired on this span (turn start + each mid-loop pass).
        "passes": passes,
        **extra,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _collect_ids(messages: list[Message], role: str, content_type: type) -> set[str]:
    """Collect all content ids of a given type from messages with the given role."""
    return {c.id for msg in messages if msg.role == role for c in msg.content if isinstance(c, content_type)}


def _pinned_protected_indices(memory: list[Message]) -> set[int]:
    """Protect whole messages on both sides of each pinned tool call."""
    pinned = {
        c.id for m in memory if m.role == "tool" for c in m.content if isinstance(c, ToolResultContent) and c.pinned
    }
    if not pinned:
        return set()
    roles = {"assistant": ToolUseContent, "tool": ToolResultContent}
    return {
        i
        for i, msg in enumerate(memory)
        if msg.role in roles and any(isinstance(c, roles[msg.role]) and c.id in pinned for c in msg.content)
    }


def _ensure_opens_with_user(memory: list[Message]) -> list[Message]:
    """Return ``memory`` with a leading user message when the conversation does not open on one.

    ``summarize`` always opens the non-system region with a user message (the summary).
    Positional compactors can drop that opening user turn and still retain pinned tool
    pairs from before it, so the transcript starts on an assistant ``tool_use``. Providers
    that expect a leading user turn then treat the request differently (one production
    path dropped ``cache_control`` and billed the prefix uncached). Insert a short user
    note ahead of those pairs. Do not move them to after the first kept user message:
    that would change their order relative to the question.

    Leading system messages stay in front, matching ``summarize``. A transcript that
    already opens on a user message (including after that system prefix) is unchanged.

    The note is role ``user`` — that is what providers see — and ``source="runtime"``
    so turn windows, verbatim user sections, and transcripts do not treat it as a
    human utterance. Metadata is not sent on the wire.
    """
    if not memory or memory[0].role == "user":
        return memory
    insert_at = 0
    while insert_at < len(memory) and memory[insert_at].role == "system":
        insert_at += 1
    if insert_at == len(memory) or memory[insert_at].role == "user":
        return memory
    note = _runtime_message(_COMPACTION_NOTE_KIND, _EARLIER_CONVERSATION_NOTE)
    return [*memory[:insert_at], note, *memory[insert_at:]]


def _runtime_message(kind: str, text: str) -> Message:
    return Message.validate({"role": "user", "content": text, "metadata": {"source": RUNTIME_SOURCE, "kind": kind}})


def _filtered_history(
    memory: list[Message], ids: set[str], *, repair: bool = False, replace: Callable | None = None
) -> list[Message]:
    """Preserve the order and metadata of surviving parts.

    Window repair keeps server calls and removes unpaired results. Explicit removal only drops server
    results whose call was removed here. Replacing a result in place leaves the assistant message intact.
    """
    result = []
    for msg in memory:
        if msg.role == "tool":
            kept = []
            for part in msg.content:
                if isinstance(part, ToolResultContent):
                    if part.id in ids:
                        kept.append(part)
                    elif replace is not None:
                        kept.append(replace(part))
                elif not repair:
                    kept.append(part)
        elif msg.role == "assistant" and replace is None:
            server_ids = {c.id for c in msg.content if isinstance(c, ToolUseContent) and c.is_server_tool_use}
            dropped = server_ids - ids
            kept = []
            for part in msg.content:
                if isinstance(part, ToolUseContent):
                    if part.id not in ids and not (repair and part.is_server_tool_use):
                        continue
                elif isinstance(part, CustomContent) and isinstance(part.value, dict) and "tool_use_id" in part.value:
                    key = part.value["tool_use_id"]
                    if repair and key not in server_ids:
                        continue
                    if not repair and dropped and key in dropped:
                        continue
                kept.append(part)
        else:
            result.append(msg)
            continue
        if kept:
            result.append(
                Message(role=msg.role, content=kept, stop_reason=msg.stop_reason, metadata=msg.metadata or None)
            )
    return result


def _remove_orphaned_tool_parts(memory: list[Message]) -> list[Message]:
    calls = _collect_ids(memory, "assistant", ToolUseContent)
    return _filtered_history(memory, calls & _collect_ids(memory, "tool", ToolResultContent), repair=True)


def _window(memory: list[Message], start: int) -> list[Message]:
    """Keep earlier pinned pairs in their original positions relative to the window."""
    if start > 0:
        pinned = _pinned_protected_indices(memory)
        memory = [msg for i, msg in enumerate(memory) if i >= start or i in pinned]
    return _ensure_opens_with_user(_remove_orphaned_tool_parts(memory))


def _format_message_for_summary(msg: Message, *, transcript: bool = False) -> str | None:
    """Only the model prompt clips text. A stored transcript includes the full text and offload handles."""
    parts = []
    for c in msg.content:
        if isinstance(c, TextContent):
            parts.append(c.text)
        elif isinstance(c, ToolUseContent):
            args = json.dumps(c.input) if c.input else "{}"
            parts.append(f"[Called tool '{c.name}' with: {args if transcript else args[:200]}]")
        elif isinstance(c, ToolResultContent):
            text = "".join(item.text for item in c.content if isinstance(item, TextContent))
            handle = ""
            if transcript and c.offload_handle:
                handle = f" (offloaded; full content: {read_offloaded_call(c.offload_handle)})"
            elif not transcript and len(text) > 500:
                text = text[:500] + "..."
            parts.append(f"[Tool result for '{c.id}'{handle}: {text}]")
    return f"[{msg.role}]: " + " ".join(parts) if parts else None


def _extract_section(text: str, marker: str) -> str | None:
    """Return the content of a section: from after ``marker`` to the next section marker."""
    start = text.find(marker)
    if start == -1:
        return None
    start += len(marker)
    end = len(text)
    for other in _SECTION_MARKERS:
        if other == marker:
            continue
        pos = text.find(other, start)
        if pos != -1 and pos < end:
            end = pos
    return text[start:end].strip()


def _parse_summary_message(full_text: str) -> tuple[str, list[str], list[str]]:
    """Split a previous summary message into (summary, verbatim_entries, transcript_handles).

    The verbatim and transcript sections are mechanical (never produced by the LLM), so they
    are carried forward structurally rather than re-fed through the summarizer. The note and
    rehydrated sections are regenerated on every pass and ignored here.
    """
    summary = _extract_section(full_text, _SUMMARY_MARKER) or ""
    verbatim_section = _extract_section(full_text, _VERBATIM_MARKER) or ""
    # Drop the boilerplate header/trim-note lines, then split into entries.
    verbatim_section = "\n".join(
        line for line in verbatim_section.splitlines() if line not in (_VERBATIM_HEADER, _VERBATIM_TRIMMED_NOTE)
    )
    verbatim_entries = [e.strip() for e in verbatim_section.split(_VERBATIM_SEPARATOR) if e.strip()]
    transcript_section = _extract_section(full_text, _TRANSCRIPT_MARKER) or ""
    handles = [line[2:].strip() for line in transcript_section.splitlines() if line.startswith("- ")]
    return summary, verbatim_entries, handles


def _build_summary_message_text(
    summary: str,
    verbatim_entries: list[str],
    handles: list[str],
    rehydrated: str | None,
    max_verbatim_chars: int,
) -> str:
    parts = [f"{_SUMMARY_MARKER}\n{summary}"]

    if verbatim_entries:
        entries = list(verbatim_entries)
        trimmed = False
        while len(entries) > 1 and sum(len(e) for e in entries) > max_verbatim_chars:
            entries.pop(0)  # drop oldest first — the newest instructions matter most
            trimmed = True
        if entries and len(entries[0]) > max_verbatim_chars:
            # A single oversized message: clamp head+tail rather than dropping it entirely.
            half = max_verbatim_chars // 2
            entries[0] = entries[0][:half] + "\n[... middle elided ...]\n" + entries[0][-half:]
            trimmed = True
        lines = [_VERBATIM_HEADER]
        if trimmed:
            lines.append(_VERBATIM_TRIMMED_NOTE)
        parts.append(f"{_VERBATIM_MARKER}\n" + "\n".join(lines) + "\n" + _VERBATIM_SEPARATOR.join(entries))

    if handles:
        kept_handles = handles[-_MAX_TRANSCRIPT_HANDLES:]
        parts.append(
            f"{_TRANSCRIPT_MARKER}\n"
            "Full transcripts of the compacted messages were saved. Read them with "
            f"{read_offloaded_call('...')}:\n" + "\n".join(f"- {h}" for h in kept_handles)
        )

    parts.append(f"{_NOTE_MARKER}\n{_CONTINUATION_NOTE}")

    if rehydrated:
        parts.append(f"{_REHYDRATED_MARKER}\n{rehydrated}")

    return "\n\n".join(parts)


_SUMMARY_RULES = """\
Rules:
- Write the summary in the same language the user writes in.
- Only mention tools that actually appear in the messages.
- Never state or imply an instruction, request, or decision the user did not explicitly make.
- If the user's latest instruction is conditional (e.g. "review first, then implement"), \
preserve the condition exactly — never collapse it into an unconditional next step."""


_INITIAL_SUMMARY_PROMPT = f"""\
Summarize the following conversation, preserving:
1. All specific values, identifiers, names, URLs, dates, and numbers mentioned
2. The outcome of every tool call (what tool was called, what it returned)
3. User preferences, decisions, and explicit instructions
4. Any constraints or requirements established

{_SUMMARY_RULES}

Conversation:
{{messages}}

Provide a structured summary using this format:

## Key Facts & Decisions
- [bullet points of decisions, preferences, established facts]

## Tool Outcomes
- [tool_name]: [what it returned / key result]

## Flow
- [brief chronological narrative of the conversation progression]"""

_INCREMENTAL_SUMMARY_PROMPT = f"""\
Update this conversation summary with new messages.

Current summary:
{{previous_summary}}

New messages since last summary:
{{new_messages}}

Update the summary to incorporate the new messages. You must:
1. Preserve all specific values, identifiers, names, URLs, dates, and numbers
2. Record the outcome of every tool call (what tool was called, what it returned)
3. Capture user preferences, decisions, and explicit instructions
4. Drop information that has been superseded by newer messages
5. Keep the summary concise but complete

{_SUMMARY_RULES}

Use this format:

## Key Facts & Decisions
- [bullet points]

## Tool Outcomes
- [tool_name]: [result]

## Flow
- [chronological narrative]"""


# ---------------------------------------------------------------------------
# Summarizer LLM call
# ---------------------------------------------------------------------------


async def _call_summarizer(model: Any, prompt: str, max_summary_tokens: int) -> str | None:
    """Call _llm_router directly for summarization. No Tool/Agent overhead.

    Returns the summary text, or None if the LLM call produced no usable output.
    Callers must treat None as a signal to leave memory unchanged.
    """
    import time

    from ..collectors import get_collector_registry
    from .llm import _llm_router

    prompt_message = Message.validate({"role": "user", "content": prompt})
    chunks = _llm_router(
        model=model,
        messages=[prompt_message],
        system_prompt="You are a conversation summarizer. Produce structured, factual summaries. Never invent facts.",
        max_tokens=max_summary_tokens,
        # No temperature: newer models reject it (Claude Haiku 5.5: "`temperature` is deprecated for this model").
    )

    # Get first chunk to determine collector type
    start = time.perf_counter()
    first_chunk = await chunks.__anext__()
    collector_type = get_collector_registry().get_collector_type(first_chunk)
    if collector_type is None:
        return None

    collector = collector_type(async_gen=chunks, start=start)
    collector.process(first_chunk)
    result_message = await collector.collect()

    if isinstance(result_message, Message):
        return result_message.collect_text() or None
    return None


# ---------------------------------------------------------------------------
# Compactors
# ---------------------------------------------------------------------------


def compact_tool_results(
    keep_last_n: int | None = None,
    threshold: int = 0,
    replacement: str | Callable[[str, str, str], str] | None = None,
    keep_offloaded: bool = True,
) -> Callable[[list[Message]], list[Message]]:
    """Compact tool use and tool result messages to reduce token usage.

    Unified strategy that can drop, replace, or custom-transform tool results.
    The assistant's final text response typically summarizes the key information,
    so compacting tool details from history significantly reduces tokens with
    minimal context loss.

    Behavior depends on ``replacement``:

    - ``None`` (default): drop tool results and tool_use content entirely.
      Removes role="tool" messages and strips ToolUseContent from assistant
      messages. Assistant messages that become empty are dropped.
    - ``str``: replace each tool result's content with the template string.
      Supports placeholders: ``{tool_name}``, ``{call_id}``, ``{result_length}``.
      Tool_use content in assistant messages is preserved.
    - ``callable(tool_name, call_id, result_text) -> str``: call the function
      for each tool result and use the return value as the replacement text.
      Tool_use content in assistant messages is preserved.

    Args:
        keep_last_n: If set, keep the last N tool use/result pairs intact
            and only compact earlier ones. Use None (default) to compact all.
        threshold: Only apply when len(memory) > threshold. Use 0 (default)
            to always apply.
        replacement: Controls what happens to compacted tool results. See above.
            String templates additionally support ``{handle}`` — the offload handle
            when the result was offloaded (empty otherwise).
        keep_offloaded: If True (default), results already offloaded at production
            time (see ``timbal.core.tool_result_offload``) are kept intact: they are
            small placeholders whose handle keeps the full payload reachable. Set
            False to compact them like any other result.

    Messages an agent sent the user with ``delivery="tool"`` (results marked
    ``ToolResultContent.delivered``) are always kept, call and result: they are the
    conversation, not tool output.

    Returns:
        A compactor function.
    """

    def _compact(memory: list[Message]) -> list[Message]:
        if len(memory) <= threshold:
            return memory

        # Count parallel calls as one batch. Keep both halves of a pinned or delivered result,
        # including a file-only delivery (empty string). A stored handle also keeps the pair by default.
        names = {}
        kept = set()
        batches = deque(maxlen=min(len(memory), max(0, keep_last_n or 0)))
        for msg in memory:
            if msg.role == "assistant":
                calls = {c.id: c.name for c in msg.content if isinstance(c, ToolUseContent)}
                if calls:
                    if replacement is not None:
                        names.update(calls)
                    batches.append(calls)
            elif msg.role == "tool":
                for c in msg.content:
                    if isinstance(c, ToolResultContent):
                        if c.pinned or c.delivered is not None or (keep_offloaded and c.offload_handle):
                            kept.add(c.id)
        for batch in batches:
            kept.update(batch)
        if replacement is None:
            return _filtered_history(memory, kept)

        def replace(c: ToolResultContent) -> ToolResultContent:
            name = names.get(c.id, "unknown")
            text = "".join(item.text for item in c.content if isinstance(item, TextContent))
            if callable(replacement):
                placeholder = replacement(name, c.id, text)
            else:
                fields = defaultdict(
                    str, tool_name=name, call_id=c.id, result_length=str(len(text)), handle=c.offload_handle or ""
                )
                placeholder = replacement.format_map(fields)
            return ToolResultContent(
                id=c.id,
                content=[TextContent(text=placeholder)],
                interrupted=c.interrupted,
                offload_handle=c.offload_handle,
            )

        return _filtered_history(memory, kept, replace=replace)

    return _compact


def keep_last_n_messages(n: int) -> Callable[[list[Message]], list[Message]]:
    """Keep only the last N messages (most recent context).

    Structure-aware: never leaves orphaned tool_use or tool_result. If truncation
    would cut a tool call sequence, removes the orphaned part (tool_result without
    tool_use, or tool_use without tool_result).

    Pinned tool results (and their paired tool_use) outside the window are kept in
    original order. If the conversation would then open on a non-user message, a
    short user note ``"(earlier conversation)"`` is inserted there — the same opening
    guarantee ``summarize`` gets from its user-role summary. The note is a runtime
    message, so it is not counted as a turn and is not treated as the user's words.
    Leading system messages stay in front of the note. The pinned pairs are not moved
    to after the first kept user message. Messages that already fit in ``n`` are not
    dropped; only a missing user opening is repaired.

    Args:
        n: Maximum number of messages to retain.

    Returns:
        A compactor function.
    """

    def _compact(memory: list[Message]) -> list[Message]:
        return _window(memory, len(memory) - n)

    return _compact


def keep_last_n_turns(n: int) -> Callable[[list[Message]], list[Message]]:
    """Keep only the last N turns (user + assistant pairs).

    A turn starts with a user message and includes all messages until the next
    user message (assistant, tool calls, etc.). Structure-aware.

    Pinned tool results (and their paired tool_use) from earlier turns are kept in
    original order. If the conversation would then open on a non-user message, a
    short user note ``"(earlier conversation)"`` is inserted there — the same opening
    guarantee ``summarize`` gets from its user-role summary. The note is a runtime
    message, so it is not counted as a turn and is not treated as the user's words.
    Leading system messages stay in front of the note. The pinned pairs are not moved
    to after the first kept user message. Turns that already fit in ``n`` are not
    dropped; only a missing user opening is repaired.

    Args:
        n: Maximum number of turns to retain.

    Returns:
        A compactor function.
    """

    def _compact(memory: list[Message]) -> list[Message]:
        if not memory:
            return memory
        # Runtime control messages (e.g. background completion notices) are role=user
        # for the LLM wire but must not count as turn boundaries.
        user_indices = [i for i, m in enumerate(memory) if m.role == "user" and not m.is_runtime()]
        start = user_indices[-n] if len(user_indices) > n else 0
        while start > 0 and memory[start - 1].is_runtime():
            start -= 1
        return _window(memory, start)

    return _compact


def summarize(
    threshold: int,
    model: Any | None = None,
    keep_last_n: int = 4,
    max_summary_tokens: int = 500,
    preserve_user_messages: bool = True,
    max_verbatim_chars: int = 10_000,
    store: Any | None = None,
    canonical_record: bool = True,
    rehydrate: Callable[[], Any] | None = None,
) -> Callable[[list[Message]], Awaitable[list[Message]]]:
    """Summarize old messages using incremental/rolling summarization.

    When len(memory) > threshold, older messages are summarized into a single
    message prefixed with a marker. On subsequent runs, the previous summary
    is detected and updated incrementally (only new overflow messages are
    sent to the summarizer), making this cheaper and more stable than
    full re-summarization.

    The summary message is structured in sections. Beyond the LLM summary itself,
    all sections are mechanical (never paraphrased by the LLM):

    - Verbatim User Messages: the user's own words from the summarized region are
      carried forward verbatim (``preserve_user_messages``). Summaries that drop or
      mischaracterize user instructions are the most damaging compaction failure —
      the user's words are ground truth, so they are never trusted to the summarizer.
    - Compacted Transcripts: when a store is available (``store=``, or shared from the
      agent's ``tool_result_limit`` offload store), the full text of every summarized
      region is persisted and its handle listed, readable via ``read_offloaded``
      (``canonical_record``). Summarization thus becomes recoverable, not destructive.
    - Note: conservative continuation guidance — the model is told to verify intent
      against the user's words instead of barreling ahead on the summary.
    - Rehydrated Context: output of the ``rehydrate`` callable, regenerated on every
      compaction pass (e.g. re-read the files being worked on, re-inject a plan).

    Calls _llm_router directly (not a full Agent) to avoid context
    save/restore overhead.

    System messages are always preserved and never included in summarization.

    Args:
        threshold: Trigger summarization when message count exceeds this.
        model: Model for summarization. Defaults to None, which uses the
            agent's own model. Override with a cheaper model like
            'anthropic/claude-haiku-5-5' to reduce cost.
        keep_last_n: Number of recent messages to keep unsummarized.
        max_summary_tokens: Maximum tokens for the summary response.
        preserve_user_messages: Carry the user's messages from the summarized region
            verbatim in the summary message (default True). Runtime control messages
            (``Message.is_runtime()``) are excluded — they are not human utterances.
        max_verbatim_chars: Budget for the verbatim section; oldest entries are
            dropped first when exceeded.
        store: OffloadStore for the canonical record. Defaults to None, which uses
            the agent's offload store when one exists (see Agent.tool_result_limit).
        canonical_record: Persist the full text of summarized messages to the store
            (default True; skipped silently when no store is available).
        rehydrate: Optional parameterless callable (sync or async) returning str,
            list[str], or None — extra context re-injected after every summarization.

    Returns:
        An async compactor function. Agent defaults apply only for the duration of a call.
    """
    _state = {"agent_model": None, "store": store}
    binding: ContextVar[tuple[str, Any] | None] = ContextVar("summary_binding", default=None)

    async def _compact(memory: list[Message]) -> list[Message]:
        # Resolve both values before the first await. Direct callers may still supply _state.
        bound = binding.get()
        resolved_model = model or (bound[0] if bound is not None else _state["agent_model"])
        resolved_store = store if store is not None else _state.get("store")
        if resolved_store is None and bound is not None:
            resolved_store = bound[1]
        if resolved_model is None or len(memory) <= threshold:
            return memory
        non_system = [m for m in memory if m.role != "system"]
        if len(non_system) <= threshold:
            return memory

        # Detect previous summary
        first = non_system[0].collect_text() if non_system else ""
        if first.startswith(_SUMMARY_MARKER):
            previous_summary, verbatim_entries, transcript_handles = _parse_summary_message(first)
            start = 1
        else:
            previous_summary, verbatim_entries, transcript_handles = None, [], []
            start = 0

        pinned = _pinned_protected_indices(non_system)
        boundary = len(non_system) - keep_last_n
        to_keep, to_summarize = [], []
        for i in range(start, len(non_system)):
            group = to_keep if i >= boundary or i in pinned else to_summarize
            group.append(non_system[i])
        lines = [text for msg in to_summarize if (text := _format_message_for_summary(msg))]
        if not lines:
            return memory
        system_messages = [m for m in memory if m.role == "system"]
        to_keep = _remove_orphaned_tool_parts(to_keep)
        new_messages_text = "\n".join(lines)
        if previous_summary:
            prompt = _INCREMENTAL_SUMMARY_PROMPT.format(
                previous_summary=previous_summary, new_messages=new_messages_text
            )
        else:
            prompt = _INITIAL_SUMMARY_PROMPT.format(messages=new_messages_text)

        summary_text = await _call_summarizer(resolved_model, prompt, max_summary_tokens)
        if summary_text is None:
            logger.warning("Summarizer returned no output; leaving memory unchanged.", model=resolved_model)
            return memory

        # Mechanical sections — assembled by us, never trusted to the summarizer.
        if preserve_user_messages:
            for msg in to_summarize:
                if msg.role != "user" or msg.is_runtime():
                    continue
                text = msg.collect_text().strip()
                if text and not text.startswith(_SUMMARY_MARKER):
                    verbatim_entries.append(text)

        if canonical_record and resolved_store is not None:
            transcript = "\n".join(
                text for msg in to_summarize if (text := _format_message_for_summary(msg, transcript=True))
            )
            try:
                from ..state import get_run_context

                run_context = get_run_context()
                run_id = run_context.id if run_context is not None else uuid7(as_type="hex")
                key = f"{run_id}/compaction-{uuid7(as_type='hex')}"
                transcript_handles.append(await resolved_store.write(key, transcript.encode()))
            except Exception:
                logger.exception("Failed to persist canonical record of summarized messages; continuing.")

        rehydrated = None
        if rehydrate is not None:
            try:
                rehydrated_value = rehydrate()
                if inspect.isawaitable(rehydrated_value):
                    rehydrated_value = await rehydrated_value
                if isinstance(rehydrated_value, str):
                    rehydrated = rehydrated_value or None
                elif isinstance(rehydrated_value, list):
                    rehydrated = "\n\n".join(str(v) for v in rehydrated_value if v) or None
                elif rehydrated_value is not None:
                    rehydrated = str(rehydrated_value)
            except Exception:
                logger.exception("Rehydrate callable failed; continuing without rehydrated context.")

        # Inject summary as first message with marker
        text = _build_summary_message_text(
            summary_text, verbatim_entries, transcript_handles, rehydrated, max_verbatim_chars
        )
        injected = [_runtime_message("compaction_summary", text)]
        if to_keep and to_keep[0].role == "user":
            injected.append(Message.validate({"role": "assistant", "content": "Understood."}))

        return system_messages + injected + to_keep

    _compact._state = _state
    _compact._summary_binding = binding
    return _compact
