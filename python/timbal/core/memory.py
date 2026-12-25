"""Load and compact an agent's history without losing interrupted prompts or pending tool calls."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import structlog

from ..errors import PauseRequired, Suspend
from ..types.content import FileContent
from ..types.message import Message
from ..utils.serialization import _same_dump, invalidate_message_dump_caches
from . import background_compaction, resume
from .attachment_limit import track_history_file
from .background_compaction import _live_fields
from .context_usage import _estimate_tokens_from_memory, _measured_after_compaction, has_context_token_usage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..state.context import RunContext
    from ..state.tracing.span import Span
    from ..state.tracing.trace import Trace
    from .agent import Agent
    from .background_compaction import _Prepared

logger = structlog.get_logger("timbal.core.agent")
# Limit additional trace reads. Keep the oldest interrupted prompt even when its parent is beyond the limit.
_MAX_TURNS_WITHOUT_MEMORY = 8


def turn_prompt(span_input: dict[str, Any]) -> Message:
    """The user message a turn was called with."""
    prompt = Message.validate(span_input.get("prompt", ""))
    if prompt.role != "user":
        prompt = Message(role="user", content=prompt.content)
    return prompt


def turn_messages(span_input: Any) -> list[Message] | None:
    """The ``messages`` a turn was called with in place of its history, or None."""
    raw = span_input.get("messages") if isinstance(span_input, dict) else None
    if not raw:
        return None
    return [cleaned for item in raw if (cleaned := Message.validate(item).without_empty_text_blocks()) is not None]


def stored_memory(span: Span, measure: bool) -> tuple[list[Message], Span, dict | None]:
    """Take a fresh list and token boundary so repairs never change a sibling's starting point."""
    memory = [m if isinstance(m, Message) else Message.validate(m, from_history=True) for m in span.memory]
    measurement = None
    if measure:
        stored = (span.metadata or {}).get("context_measurement")
        if stored is not None:
            measurement = {**stored, "messages": min(len(memory), stored["messages"])}
    return memory, span, measurement


async def rebuild_memory(
    agent: Agent, run_context: RunContext, trace: Trace, span: Span
) -> tuple[list[Message], Span | None, dict | None]:
    """Walk back to stored memory or explicit input, then replay the interrupted prompts in order.

    The span returned with the history owns the last usable token measurement. Explicit messages
    replace all earlier history, even if cleaning removes every message in the override.
    """
    memory = []
    skipped = []
    source = measurement = status = None
    while True:
        override = agent._turn_messages(span.input)
        if override is not None:
            memory = override
            status = span.status
            break
        skipped.append(span)
        if not trace.parent_id:
            break
        if len(skipped) > _MAX_TURNS_WITHOUT_MEMORY:
            logger.warning(
                "Too many consecutive turns stored no memory; continuing from their prompts only.",
                path=agent._path,
                run_id=run_context.id,
                turns=len(skipped),
            )
            break
        parent_id = trace.parent_id
        trace = await run_context._get_parent_trace(parent_id)
        if trace is None:
            logger.error(
                "Earlier turn not found. Continuing from the interrupted turns' prompts only...",
                parent_id=parent_id,
                run_id=run_context.id,
            )
            run_context.update_usage("memory:parent_missing", 1)
            break
        parent = agent._own_span(trace)
        if parent is None:
            break
        if isinstance(parent.memory, list):
            memory, source, measurement = stored_memory(parent, agent.memory_compaction is not None)
            status = parent.status
            break
        span = parent

    if source and resume.is_pause(skipped[0].status) and resume.is_pause(source.status):
        resume.read_of(source, False)
    for turn in reversed(skipped):
        # A resume continues the paused request. It contributes no placeholder prompt.
        if not resume.is_pause(status):
            agent._synthesize_missing_tool_results(memory, measurement)
            if isinstance(turn.input, dict):
                memory.append(agent._turn_prompt(turn.input))
        status = turn.status
    logger.info(
        "Previous turn stored no memory; rebuilt it from the turn before.",
        path=agent._path,
        run_id=run_context.id,
        turns_rebuilt=len(skipped) + int(override is not None),
        found_stored_memory=source is not None,
    )
    return memory, source, measurement


def _resume_history(span: Span, parent: Span, memory: list[Message], peers: bool) -> tuple:
    """A paused turn keeps its original prompt, delivery state and peer send IDs."""
    read = resume.read_of(parent, peers)
    paused = parent.metadata or {}
    sent = paused.get("sent_before_pause", 0) + len(paused.get("messages_sent") or ())
    if sent:
        span.metadata["sent_before_pause"] = sent
    if paused.get("end_turn"):
        span.metadata["end_turn"] = True
        if paused.get("silent"):
            span.metadata["silent"] = True
    # Keep these even if a resolver override suspends before the handler rechecks the calls.
    resume.carry_peer_ids(span, read, memory)
    return read


async def assemble_history(
    agent: Agent, ctx: RunContext, span: Span, trace: Trace, parent: Span, dump: Callable[..., Awaitable[list]]
) -> tuple:
    """Assemble a continuation without rereading its parent or consuming a waiting call."""
    memory, source, measurement = await agent._previous_memory(ctx, trace, parent)
    resuming = resume.is_pause(parent.status)
    compact = agent.memory_compaction is not None
    prepared = None
    tail = []
    if resuming:
        read = _resume_history(span, parent, memory, ctx._peer is not None)
    else:
        read = resume.NOTHING_PAUSED
        tail = [agent._turn_prompt(span.input)]
        if compact and source is parent and agent.memory_compaction_prepare_ratio is not None:
            memory, prepared = await agent._take_prepared(ctx, source, memory, agent._span_model(span), tail)
        agent._synthesize_missing_tool_results(memory, measurement)

    # Repair moved the boundary. Drop empty messages from its measured side as we clean,
    # including when the same message occurs on both sides. Never count the new prompt.
    covered = slice(measurement["messages"]).indices(len(memory))[1] if measurement is not None else 0
    deferred = background_compaction.deferred(ctx, agent._path)
    editable = hasattr(source, "_memory_dump") and not agent._default_resolver(agent.resolve_memory)
    merged = []
    for msg in memory + tail:
        cleaned = msg.without_empty_text_blocks()
        if cleaned is not None:
            if editable:
                cleaned = background_compaction.isolated_history(cleaned)
            if deferred is not None:
                deferred.track(msg, cleaned)
            # Only the parent can supply historical files. A new prompt can even reuse the same URL.
            for part in cleaned.content:
                if isinstance(part, FileContent) and (not tail or msg is not tail[0]):
                    track_history_file(ctx, cleaned, part.file)
            merged.append(cleaned)
        elif len(merged) < covered:
            covered -= 1

    span.memory = merged
    original = None
    try:
        # A resolver override may edit the history after this snapshot.
        span._prev_memory_dump = await dump(merged[:-1])
        if not compact:
            return read
        if prepared is not None:
            # The measurement predates the summary.
            measurement = None
            background_compaction.record_prepared(agent, span, ctx, prepared)
        elif measurement is not None:
            measurement["messages"] = covered
        elif (
            source is not None
            and "context_measurement" not in (source.metadata or {})
            and has_context_token_usage(source.usage)
        ):
            # Legacy traces report totals but no request boundary. Estimate the entire history too.
            measurement = {"usage": dict(source.usage), "messages": 0}

        original = merged.copy()
        # A question from a compactor resumes the original decision, even if the last batch is complete.
        pending = (parent.metadata or {}).get("pending_compaction") if resuming else None
        if pending:
            decision = agent._span_model(span), pending["utilization"]
            if pending["protected"]:
                await compact_protected(agent, span, measurement=measurement, decision=decision)
            else:
                await _apply_inline(agent, span, *decision, protected=False)
        elif resuming:
            await agent._compact_preserving_last_assistant(span, measurement=measurement, resuming=True)
        else:
            await agent._maybe_compact_memory(span, measurement=measurement)
    except BaseException as error:
        # An override can handle a failed dump or strategy and keep going. Keep the parent read,
        # restore in-place list edits and let a suspended resolver distinguish a replacement history.
        span._parent_read = read
        if original is not None:
            span.memory = original
            if isinstance(error, (Suspend, PauseRequired)):
                error._memory_unassembled = (original, tuple(original))
        raise
    if measurement is not None:
        covered = _measured_after_compaction(original, measurement["messages"], span.memory)
        span.metadata["context_measurement"] = {**measurement, "messages": covered}
    return read


async def compact_protected(
    agent: Agent,
    current_span: Span,
    *,
    measurement: dict | None,
    resuming: bool = False,
    decision: tuple[str, float | None] | None = None,
) -> None:
    """Keep the last request and any following results outside the strategy's input.

    On resume, only a batch with waiting calls needs compaction. Between steps the next
    model request still needs every result of the last batch, even when it is complete.
    """
    memory = current_span.memory
    split = resume.last_assistant(memory)
    if split == 0 or (resuming and (split is None or not resume.pending_calls(memory, split))):
        return
    if split is None:
        split = len(memory)
    head, tail = memory[:split], memory[split:]
    current_span.memory = head
    try:
        if decision is None:
            await agent._maybe_compact_memory(current_span, measurement=measurement, tail=tail)
        else:
            await _apply_inline(agent, current_span, *decision)
        compacted = current_span.memory
    finally:
        # A failed, cancelled or suspended strategy must leave the entire batch available.
        current_span.memory = memory
    # A strategy may have trimmed or replaced items in the same list. Reuse the
    # original history only if the detached prefix still has the same messages.
    if compacted is head and len(head) == split and head == memory[:split]:
        return
    current_span.memory = background_compaction._join(compacted, tail)


def _refresh_retained(messages: list[Message], span: Span) -> bool:
    """Check only the messages a strategy kept. Edits inside a block can leave its cached dump intact."""
    changed = False
    for message in messages:
        cached = message._cached_dump
        if cached is None:
            # Assignment to the message itself drops its cache, but not the span's copy.
            if getattr(span, "_memory_dump", None) is not None or getattr(span, "_prev_memory_dump", None) is not None:
                changed = True
            continue
        live = _live_fields(message)
        if live is not cached and not _same_dump(cached, live):
            invalidate_message_dump_caches(message)
            changed = True
    return changed


async def compact_if_needed(
    agent: Agent, current_span: Span, *, measurement: dict | None, tail: list[Message] | None = None
) -> None:
    """Measure the full request, then compact only the unprotected part if it reaches the limit."""
    if agent.memory_compaction is None:
        return

    model = agent._span_model(current_span)
    memory = current_span.memory
    messages = [*memory, *tail] if tail and agent.memory_compaction_ratio > 0.0 else memory
    utilization = _utilization(agent, model, messages, measurement)
    if utilization is None or utilization >= agent.memory_compaction_ratio:
        await _apply_inline(agent, current_span, model, utilization, protected=bool(tail))


def _utilization(agent: Agent, model: str, messages: list[Message], measurement: dict | None) -> float | None:
    if agent.memory_compaction_ratio <= 0.0:
        return None
    utilization = agent._context_utilization(model, messages, measurement)
    if utilization is None:
        logger.warning(
            "Context window unknown for model; token usage estimated from message content "
            "(1 token ≈ 4 chars). Compacting as safe fallback.",
            model=model,
            estimated_tokens=_estimate_tokens_from_memory(messages),
        )
    elif not measurement:
        logger.warning(
            "No token usage data from previous run; estimating utilization from message content (1 token ≈ 4 chars).",
            model=model,
            estimated_tokens=_estimate_tokens_from_memory(messages),
            estimated_utilization=round(utilization, 4),
        )
    return utilization


async def _apply_inline(
    agent: Agent, current_span: Span, model: str, utilization: float | None, *, protected: bool = True
) -> None:
    memory = current_span.memory
    # A configured strategy may never run. Copy inherited blocks only once it actually fires.
    work = memory
    if hasattr(current_span, "_prev_memory_dump"):
        work = [background_compaction.isolated_history(m) for m in memory]
    try:
        compacted, steps = await agent._run_compactors(work, model)
    except (Suspend, PauseRequired):
        current_span.metadata["pending_compaction"] = {"protected": protected, "utilization": utilization}
        raise
    edited = _refresh_retained(compacted, current_span)
    if work is not memory and not edited and not background_compaction._compaction_changed(memory, compacted):
        compacted = memory
    # Callers use list identity to skip trace and prompt refreshes for unchanged histories.
    current_span.memory = list(compacted) if edited and compacted is memory else compacted
    agent._record_compaction(current_span, utilization, steps)


def _refresh_after_miss(span: Span) -> None:
    """A rejected summary can mean that the live history changed under the worker."""
    previous = getattr(span, "_memory_dump", None)
    if previous is None:
        return
    memory = span.memory
    if (
        _refresh_retained(memory, span)
        or len(previous) != len(memory)
        or any(m._cached_dump is not item for m, item in zip(memory, previous, strict=True))
    ):
        # The step refreshes the trace and prompt sections when the history changes identity.
        span.memory = list(memory)


async def compact_at_boundary(
    agent: Agent, span: Span, run_context: RunContext, prepared: _Prepared | None
) -> _Prepared | None:
    """Choose one action for this request. A wait can invalidate the estimate or the summary."""
    if prepared is not None and not prepared.futile:
        if not prepared.task.done():
            utilization = agent._context_utilization(
                agent._span_model(span), span.memory, span.metadata.get("context_measurement")
            )
            if utilization is not None and utilization < agent.memory_compaction_ratio:
                return prepared
            # A cancelled worker isn't a cancellation of this turn. Cancelling the wait leaves it alone.
            await asyncio.wait([prepared.task])
        if agent._swap_prepared(span, prepared, run_context):
            return None
        if not prepared.futile:
            _refresh_after_miss(span)
            prepared = None

    if background_compaction.deferred(run_context, agent._path) is not None:
        if await agent._take_predecessors(span, run_context, span.metadata.get("context_measurement")):
            return None
        # Below the hard limit a usable deferred summary still owns this session's worker.
        if background_compaction._predecessors_handoff(run_context, agent._path) is not None:
            return prepared
        _refresh_after_miss(span)

    # A worker may have finished after the history or its measured prefix changed.
    measurement = span.metadata.get("context_measurement")
    threshold = agent.memory_compaction_prepare_ratio
    if threshold is None:
        before = span.memory
        await agent._compact_preserving_last_assistant(span, measurement=measurement)
        return prepared if span.memory is before else None

    model = agent._span_model(span)
    memory = span.memory
    utilization = _utilization(agent, model, memory, measurement)
    if utilization is None or utilization >= agent.memory_compaction_ratio:
        await compact_protected(agent, span, measurement=measurement, decision=(model, utilization))
        return prepared if span.memory is memory else None
    if utilization < threshold:
        return prepared
    if background_compaction._predecessors_handoff(run_context, agent._path) is not None:
        return prepared
    split = resume.last_assistant(span.memory)
    if not split or (prepared is not None and split <= len(prepared.prefix) and prepared.intact(span.memory)):
        return prepared
    return agent._prepare_compaction(span, span.memory[:split], utilization)
