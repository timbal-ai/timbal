"""Reuse completed steps of a paused root workflow without replaying their handlers."""

import copy
import math
from typing import Any

from uuid_extensions import uuid7

from ..errors import RunCancelled, _stop_reason
from ..state import RunContext
from ..state.tracing.span import Span
from ..state.tracing.trace import Trace
from ..types.message import Message
from ..types.run_status import RunStatus
from ..utils.serialization import _dump_sync, _NeedsAsync
from .workflow import StepState, StepStatus, Workflow


def _same_json(value: Any, stored: Any) -> bool:
    """Only reuse values whose type and contents survive both dumping and JSON storage."""
    kind = type(value)
    if kind is not type(stored):
        return False
    if kind is dict:
        return value.keys() == stored.keys() and all(
            type(k) is str and _same_json(v, stored[k]) for k, v in value.items()
        )
    if kind is list:
        return len(value) == len(stored) and all(_same_json(a, b) for a, b in zip(value, stored, strict=True))
    if kind is float:
        return math.isfinite(value) and value == stored
    return (kind in (str, bool, int) or value is None) and value == stored


def _plain_json(value: Any) -> bool:
    """A mutable tree must survive the trace serializer without coercion."""
    kind = type(value)
    if kind is dict:
        return all(type(k) is str and _plain_json(v) for k, v in value.items())
    if kind is list:
        return all(_plain_json(v) for v in value)
    if kind is float:
        return math.isfinite(value) and _dump_sync(value) == value
    return kind in (str, bool, int) or value is None


def _reusable(value: Any, snapshot: Any) -> bool:
    # Downstream steps can edit a list or dict shared with an earlier span. Its trace snapshot
    # still records the original value. Never use this relaxed check across a redaction boundary.
    if type(value) in (dict, list) and type(value) is type(snapshot):
        return _plain_json(value) and _plain_json(snapshot)
    return _same_json(value, snapshot)


def _graph(steps: dict) -> list:
    return [[name, type(step).__name__, sorted(step.previous_steps)] for name, step in steps.items()]


def record_progress(context: RunContext, workflow: Workflow, statuses: dict[str, StepStatus], *, closing: bool) -> None:
    """Only save reusable progress for a root that is still waiting after its children have stopped."""
    root = context.root_span()
    if root is None or root.runnable is not workflow:
        return
    steps = workflow._steps
    by_path = {s.path: s for s in context._trace.values() if s.parent_call_id == root.call_id}
    if closing:
        # The queue can still hold a lost claim or cancellation. The settled child spans are authoritative.
        # Only direct workflow steps decide the outcome. An agent may handle a descendant's cancellation.
        for step in steps.values():
            child = by_path.get(step._path)
            if child is not None and (reason := _stop_reason(child.status)):
                root.status = child.status
                root.output = root._output_dump = {"status": reason, "reason": child.status.message}
                return
        if getattr(root.status, "reason", None) not in ("approval_required", "input_required"):
            return
    completed = [name for name, status in statuses.items() if status.state == StepState.COMPLETED]
    if not completed:
        return
    calls = {}
    messages = []
    # A missing or lossy result makes the whole checkpoint unsafe.
    root.metadata["workflow_progress"] = None
    if not _reusable(root.input, root._input_dump):
        return
    for name in completed:
        if not statuses[name].reusable:
            return
        span = by_path.get(steps[name]._path)
        # An audit-only span omits the result a dependent step would need.
        if span is None or span.status.code != "success" or span._trace_view is not None:
            return
        # Tag actual Message outputs. A tool can also return an ordinary dict with role and content.
        output = span.output
        if type(output) is Message:
            messages.append(name)
            try:
                # Read live blocks without using the cached dump or persisting files.
                if not _same_json(_dump_sync(Message.serialize(output)), span._output_dump):
                    return
            except (_NeedsAsync, TypeError, ValueError):
                return
        elif not _reusable(output, span._output_dump):
            return
        if not _reusable(span.input, span._input_dump):
            return
        calls[name] = span.call_id
    progress = {"graph": _graph(steps), "completed": calls}
    if messages:
        progress["messages"] = messages
    root.metadata["workflow_progress"] = progress


def check_redaction(trace: Trace, redacted: Trace) -> None:
    """Invalidate the stored checkpoint if a redactor changed any value a continuation would use."""
    root = trace[trace._root_call_id]
    saved = redacted[trace._root_call_id]
    progress = root.metadata["workflow_progress"]
    if (
        isinstance(progress, dict)
        and _same_json(progress, saved.metadata.get("workflow_progress"))
        and _same_json(root._input_dump, saved.input)
        and all(
            _same_json(trace[key]._input_dump, redacted[key].input)
            and _same_json(trace[key]._output_dump, redacted[key].output)
            for key in progress["completed"].values()
        )
    ):
        return
    saved.metadata["workflow_progress"] = None


def _unavailable() -> RunCancelled:
    return RunCancelled(
        "Cannot safely restore the completed steps of this workflow. No remaining steps were started.",
        reason="workflow_resume_unavailable",
    )


async def restore_completed(context: RunContext, steps: dict) -> list[str]:
    """Validate before dispatch. Recreate step_span() results under the new root without replaying usage."""
    root = context.current_span()
    # The session read already looked up the parent. Only retry a missing or
    # failed read: rerunning even an ungated predecessor could repeat an effect.
    known = context.__dict__.get("_question_origins")
    if known is None or known[0] != context.parent_id:
        provider = context._tracing_provider
        trace = await provider.get_strict(context) if provider is not None else None
        # A parent-only call can re-ask a card. Starting from scratch could repeat an effect.
        if trace is None or trace._root_call_id is None:
            raise _unavailable()
        context._remember_pauses(trace, trace[trace._root_call_id])

    if context._resume_values:
        # A late answer may still name a card seen before the workflow stopped.
        stopped = context.__dict__.get("_stopped_parent")
        if stopped and stopped[:2] == (context.parent_id, root.path):
            raise RunCancelled("This workflow run already stopped.", reason=stopped[2])

    saved = context.__dict__.pop("_workflow_parent", None)
    if saved is None or saved[0] != context.parent_id:
        return []
    parent = saved[1]
    old = parent[parent._root_call_id]
    if old.path != root.path:
        if context._resume_values:
            raise _unavailable()
        return []
    progress = old.metadata.get("workflow_progress")
    if (
        not isinstance(progress, dict)
        or old.metadata.get("trace_truncated")
        or progress.get("graph") != _graph(steps)
        or not _same_json(root.input, getattr(old, "_input_dump", old.input))
    ):
        raise _unavailable()
    calls = progress.get("completed")
    if not isinstance(calls, dict) or not calls:
        raise _unavailable()
    messages = progress.get("messages", [])
    if not isinstance(messages, list) or any(not isinstance(name, str) or name not in calls for name in messages):
        raise _unavailable()

    # A provider may project the parent to just its root and agent spans.
    if any(key not in parent for key in calls.values()):
        parent = await context._tracing_provider.get_strict(context)
        if parent is None or parent._root_call_id != old.call_id:
            raise _unavailable()
        full = parent[old.call_id]
        if full.metadata.get("trace_truncated") or full.metadata.get("workflow_progress") != progress:
            raise _unavailable()

    restored = []
    for name, key in calls.items():
        span = parent.get(key)
        step = steps.get(name)
        if step is None or span is None or span.path != step._path or span.parent_call_id != old.call_id:
            raise _unavailable()
        code = span.status.get("code") if isinstance(span.status, dict) else span.status.code
        if code != "success":
            raise _unavailable()
        # The in-memory store shares objects with its reader. A join can mutate its input.
        stored_output = getattr(span, "_output_dump", span.output)
        output = copy.deepcopy(stored_output)
        if name in messages:
            try:
                output = Message.validate(output)
                if not _same_json(_dump_sync(output), stored_output):
                    raise _unavailable()
            except (TypeError, ValueError, _NeedsAsync):
                raise _unavailable() from None
        result = Span(
            path=span.path,
            call_id=uuid7(as_type="hex"),
            parent_call_id=root.call_id,
            t0=root.t0,
            t1=root.t0,
            input=copy.deepcopy(getattr(span, "_input_dump", span.input)),
            output=output,
            status=RunStatus(code="success"),
            metadata={"reused_from": context.parent_id},
            runnable=step,
        )
        result._input_dump = copy.deepcopy(result.input)
        result._output_dump = copy.deepcopy(stored_output)
        restored.append(result)
    for result in restored:
        context._trace[result.call_id] = result
    return list(calls)
