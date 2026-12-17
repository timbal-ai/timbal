"""Run the tool calls selected for one agent step, including approved and resumed calls.

The agent runs the hook and unwraps dispatchers before handing over the batch. Resolve the
actual tool at execution time. All children finish cleanup before the batch stream closes.
"""

from __future__ import annotations

import asyncio
import contextvars
import difflib
import traceback
from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any

import structlog

from ..errors import InterruptError
from ..state import get_run_context
from ..types.content import ToolUseContent
from ..types.events import OutputEvent
from ..types.run_status import RunStatus
from .tool_calls import IndexedCall, ReplayApproval, StepProviders, call_key, record_result_policy, span_binding
from .tool_results import DEFAULT_STEERED_TOOL_RESULT

if TYPE_CHECKING:
    from .agent import Agent
    from .tool import Tool
    from .tool_catalog import StepTools

logger = structlog.get_logger("timbal.core.agent")


def _unknown_tool_event(agent: Agent, tool_call: ToolUseContent, tools: Mapping[str, Tool]) -> OutputEvent:
    """Suggest available tools and let the model correct the call on the next step."""
    available = sorted(tools)
    suggestions = difflib.get_close_matches(tool_call.name, available, n=3, cutoff=0.5)
    if suggestions:
        hint = f" Did you mean: {', '.join(suggestions)}?"
    else:
        hint = ""
    available_str = ", ".join(available) if available else "<none>"
    message = (
        f"Tool '{tool_call.name}' not found.{hint} Available tools: {available_str}. "
        "If you intended to use a skill, call `read_skill` first to load it."
    )
    return agent._synthetic_event(
        tool_call.name,
        RunStatus(code="error", reason="tool_not_found", message=message),
        input=tool_call.input,
        error=message,
        metadata={"tool_not_found": True, "requested_tool": tool_call.name},
    )


def _dispatch_error(agent: Agent, tool_call: ToolUseContent, e: Exception) -> OutputEvent:
    """Build the synthetic OutputEvent fed back to the LLM when tool dispatch itself fails."""
    logger.exception(
        "Unexpected error dispatching tool; feeding error back to LLM.",
        agent_path=agent._path,
        tool=tool_call.name,
    )
    return agent._synthetic_event(
        tool_call.name,
        RunStatus(code="error", reason="dispatch_failed", message=str(e)),
        input=tool_call.input,
        error={"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()},
        metadata={"dispatch_failed": True, "requested_tool": tool_call.name},
    )


def _bind_start(
    span: Any,
    call: ToolUseContent,
    step: StepTools,
    index: int | None,
    binding: str | None,
    replay: ReplayApproval | None,
) -> None:
    """Bind the first local start before its approval gate. Nested runnables keep their own bindings."""
    record_result_policy(span, step.runners.get(call.name))
    if index is not None:
        span.metadata["tool_call_index"] = index
    if type(call) is IndexedCall:
        # Keep the original occurrence even when the resumed batch got smaller.
        binding = f"{call.key}|{binding or 'tool'}"
    if binding is not None:
        span._binding = binding
    if replay is not None:
        span._reapproval = replay


def _interruptible(tool: Any) -> bool:
    """Whether a 'now' message may cancel ``tool`` mid-run (``Tool.interruptible``, else ``read_only``)."""
    interruptible = getattr(tool, "interruptible", None)
    return bool(getattr(tool, "read_only", False) if interruptible is None else interruptible)


def _steered_event(agent: Agent, tool_call: ToolUseContent, span_ids: tuple[str, str | None] | None) -> OutputEvent:
    """The result of a tool a 'now' message cut, on the tool's own span so clients close its card."""
    event = agent._synthetic_event(
        tool_call.name,
        RunStatus(code="cancelled", reason="steered", message=DEFAULT_STEERED_TOOL_RESULT),
        input=tool_call.input,
    )
    if span_ids is not None:
        event.call_id, event.parent_call_id = span_ids
    return event


async def stream_tool(
    agent: Agent,
    step: StepTools,
    call: ToolUseContent,
    providers: Mapping[int, str],
    *,
    index: int | None = None,
    queued: bool = False,
) -> AsyncGenerator[tuple[ToolUseContent, Any], None]:
    """Run one child in the current task. A queued child reports failures only after cleanup."""
    tool = agent._resolve_tool_for_call(step.by_name, call)
    if tool is None:
        yield call, _unknown_tool_event(agent, call, step.by_name)
        return
    task = asyncio.current_task()
    binding = span_binding(tool, providers)
    replay = providers.reapproval.get(call_key(call)) if isinstance(providers, StepProviders) else None
    ids = None
    stream = tool._stream(**call.input)
    try:
        async for event in stream:
            # A child can swallow cancellation while recording its interrupted span.
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            if event.type == "START":
                span = get_run_context()._trace.get(event.call_id)
                if span is not None:
                    span.metadata["tool_call_id"] = call.id
                    if ids is None:
                        _bind_start(span, call, step, index, binding, replay)
                        ids = span.call_id, span.parent_call_id
                elif ids is not None:
                    event.call_id, event.parent_call_id = ids
            elif ids is not None and event.call_id != ids[0] and event.call_id not in get_run_context()._trace:
                # A foreign event with no local span belongs to this tool.
                event.call_id, event.parent_call_id = ids
            yield call, event
    except (asyncio.CancelledError, GeneratorExit, InterruptError):
        raise
    except Exception as error:
        if queued:
            raise
        yield call, _dispatch_error(agent, call, error)
    finally:
        await stream.aclose()
    if not queued and task is not None and task.cancelling():
        raise asyncio.CancelledError


async def _consume_tool(
    agent: Agent,
    step: StepTools,
    call: ToolUseContent,
    providers: Mapping[int, str],
    queue: asyncio.Queue,
    index: int,
    repeated: bool,
) -> None:
    """Always signal completion after the stream has closed, including failed dispatches."""
    try:
        events = stream_tool(agent, step, call, providers, index=index if repeated else None, queued=True)
        async for _, event in events:
            queue.put_nowait((index, event))
    except (asyncio.CancelledError, GeneratorExit, InterruptError):
        raise
    except Exception as error:
        queue.put_nowait((index, _dispatch_error(agent, call, error)))
    finally:
        queue.put_nowait((index, None))


async def _next_or_cut(queue: asyncio.Queue, cut: asyncio.Event) -> tuple[int, Any] | None:
    """If the cut and an event arrive together, keep the event. Join both waiters on every exit."""
    getter = asyncio.ensure_future(queue.get())
    waiter = asyncio.ensure_future(cut.wait())
    try:
        await asyncio.wait({getter, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
        if not getter.done():
            getter.cancel()
        await asyncio.gather(getter, waiter, return_exceptions=True)
    return None if getter.cancelled() else getter.result()


async def stream_batch(
    agent: Agent,
    step: StepTools,
    tool_calls: list[ToolUseContent],
    providers: Mapping[int, str],
    cut: asyncio.Event | None,
) -> AsyncGenerator[tuple[ToolUseContent, Any], None]:
    """Merge parallel calls or run a single cuttable call. Drain acting siblings after a cut."""
    queue = asyncio.Queue()
    tasks = []
    try:
        # A provider can reuse an ID within a parallel batch. Keep its dispatch position
        # on the span as well as in the session record, even if only this child is saved.
        repeated_ids = len({call.id for call in tool_calls}) < len(tool_calls)
        for index, tc in enumerate(tool_calls):
            task = asyncio.create_task(
                _consume_tool(agent, step, tc, providers, queue, index, repeated_ids),
                context=contextvars.copy_context(),
            )
            tasks.append(task)

        remaining = len(tool_calls)
        if cut is None:
            while remaining > 0:
                index, event = await queue.get()
                if event is None:
                    remaining -= 1
                else:
                    yield tool_calls[index], event
            return
        # A provider ID can repeat. A cut must close only the span at this position, even
        # when a sibling with the same ID keeps running or its START is still queued.
        spans: dict[int, tuple[str, str | None]] = {}
        finished: set[int] = set()
        dropped: set[int] = set()
        # Wait for a queued START so the steered result can close the correct card.
        awaiting: set[int] = set()
        while remaining > 0:
            if cut is not None and not cut.is_set():
                item = await _next_or_cut(queue, cut)
            else:
                item = await queue.get()
            if item is not None:
                index, event = item
                tool_call = tool_calls[index]
                if event is None:
                    remaining -= 1
                    if index in awaiting:
                        # Its task is over. On its span if it had got as far as a START, else on none.
                        awaiting.discard(index)
                        yield tool_call, _steered_event(agent, tool_call, spans.get(index))
                elif index not in dropped:
                    if event.type == "START" and index not in spans:
                        spans[index] = (event.call_id, event.parent_call_id)
                    elif isinstance(event, OutputEvent) and spans.get(index, (None,))[0] == event.call_id:
                        # Its own result wins if the tool finished before cancellation landed.
                        awaiting.discard(index)
                        finished.add(index)
                    elif index in awaiting:
                        # After a cut, show only the queued START and the tool's own result.
                        continue
                    yield tool_call, event
            if cut is not None and cut.is_set():
                for index, task in enumerate(tasks):
                    if task.done() or index in finished:
                        continue
                    tc = tool_calls[index]
                    if _interruptible(agent._resolve_tool_for_call(step.by_name, tc)):
                        task.cancel()
                        if index in spans:
                            dropped.add(index)
                            yield tc, _steered_event(agent, tc, spans[index])
                        else:
                            awaiting.add(index)
                cut = None  # one cut per batch; the rest runs to the end
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
