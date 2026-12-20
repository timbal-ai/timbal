"""Reuse completed steps of a paused root workflow without replaying their handlers."""

import copy
import math
from typing import Any

from uuid_extensions import uuid7

from ..errors import RunCancelled, _stop_reason
from ..state import RunContext
from ..state.pending import waiting_metadata
from ..state.tracing.span import Span
from ..state.tracing.trace import Trace
from ..types.message import Message
from ..types.run_status import RunStatus
from ..utils.serialization import _dump_sync, _NeedsAsync
from .tool_calls import PAUSE_REASONS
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
    """Check that the frozen snapshot survives a JSON round trip without changing types."""
    kind = type(value)
    if kind is dict:
        return all(type(k) is str and _plain_json(v) for k, v in value.items())
    if kind is list:
        return all(_plain_json(v) for v in value)
    if kind is float:
        return math.isfinite(value)
    return kind in (str, bool, int) or value is None


def _reusable(span: Span) -> bool:
    # Mutable values were compared with their snapshots at capture. Never traverse the live
    # containers here: a handler can empty a shared list or even introduce a cycle.
    if getattr(span, "_workflow_lossy", False) or not _plain_json(span._input_dump):
        return False
    output = span.output
    if type(output) in (dict, list):
        return type(output) is type(span._output_dump) and _plain_json(span._output_dump)
    if type(output) is Message:
        try:
            # Read live blocks without using the cached dump or persisting files.
            output = _dump_sync(Message.serialize(output))
        except (_NeedsAsync, TypeError, ValueError):
            return False
    return _same_json(output, span._output_dump)


def _graph(steps: dict) -> list:
    return [[name, type(step).__name__, sorted(step.previous_steps)] for name, step in steps.items()]


def record_progress(context: RunContext, workflow: Workflow, statuses: dict[str, StepStatus], *, closing: bool) -> None:
    """Only save reusable progress for a root that is still waiting after its children have stopped."""
    root = context.root_span()
    if root is None or not isinstance(root.runnable, Workflow):
        return
    completed = []
    skipped = []
    for name, status in statuses.items():
        if status.state is StepState.COMPLETED:
            completed.append(name)
        elif status.state is StepState.SKIPPED and isinstance(workflow._steps[name], Workflow):
            skipped.append(name)
    if root.runnable is not workflow:
        # Only the root can restore steps. Tell checkpoint-aware readers about work it cannot reuse.
        if completed:
            root.metadata["workflow_progress"] = None
        return
    steps = workflow._steps
    if completed or closing:
        by_path = {s.path: s for s in context._trace.data.values() if s.parent_call_id == root.call_id}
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
    if root.metadata.get("workflow_progress", ...) is None:  # A nested pause invalidated this checkpoint.
        return
    if not completed:
        # Distinguish a known empty pause from an older writer that never recorded progress.
        # A separate key lets checkpoint-aware readers from before this change resume as usual.
        root.metadata["workflow_empty"] = root.call_id
        return
    calls = {}
    messages = []
    # A missing or lossy result makes the whole checkpoint unsafe.
    root.metadata["workflow_progress"] = None
    if getattr(root, "_workflow_lossy", False) or not _plain_json(root._input_dump):
        return
    for name in completed:
        span = by_path.get(steps[name]._path)
        # An audit-only span omits the result a dependent step would need.
        if span is None or span.status.code != "success" or span._trace_view is not None:
            return
        if not _reusable(span):
            return
        # A tool can also return an ordinary dict with role and content.
        if type(span.output) is Message:
            messages.append(name)
        calls[name] = span.call_id
    progress = {"graph": _graph(steps), "completed": calls}
    # A skipped nested workflow has no span. Distinguish it from a missing branch on a partial read.
    if skipped:
        progress["skipped"] = skipped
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


def _owns_pause(span: Span) -> bool:
    """A parent can report its child's pause while retaining a resolved approval of its own."""
    output = span.output
    if not isinstance(output, dict):
        return False
    if gate := waiting_metadata(span, "approval_required", "approval"):
        return "resolution" not in gate and output.get("approval_id") == gate["id"]
    if question := waiting_metadata(span, "input_required", "suspension"):
        return output.get("suspension_id") == question["id"]
    return False


def _is_paused(span: Span) -> bool:
    status = span.status
    code = status.get("code") if isinstance(status, dict) else getattr(status, "code", None)
    reason = status.get("reason") if isinstance(status, dict) else getattr(status, "reason", None)
    return code == "cancelled" and reason in PAUSE_REASONS


def _only_pauses(spans: list[Span]) -> bool:
    """Every leaf must own a pending card. An enclosing workflow only propagates that pause."""
    parents = {s.parent_call_id for s in spans}
    return all(_is_paused(s) if s.call_id in parents else _owns_pause(s) for s in spans)


def _check_legacy_pause(call_id: str, full: Trace | None, *, reasking: bool) -> None:
    """Without a checkpoint, accept only an intact first pause."""
    if full is None or full._root_call_id != call_id:
        raise _unavailable()
    root = full[call_id]
    if root.metadata.get("trace_truncated") or "workflow_progress" in root.metadata:
        raise _unavailable()
    # Only the strict read can distinguish a standalone in-flight tool from a projected workflow.
    if root.status is None and len(full) == 1 and not root.usage and root.metadata.get("type") == "Tool":
        return
    if root.t1 is None or (reasking and len(full) > 1) or not _only_pauses(full.as_records()):
        raise _unavailable()


def _check_nested(parent: Trace, steps: dict, nested: set[str], skipped: list[str]) -> None:
    """Only restart a nested workflow that was waiting at its first step or had never started."""
    # Providers return parents before their children.
    waiting = set()
    subtree = {}
    for span in parent.data.values():
        if span.parent_call_id == parent._root_call_id and _is_paused(span):
            waiting.add(span.path)
        if span.path in nested or span.parent_call_id in subtree:
            subtree[span.call_id] = span
    if not _only_pauses(list(subtree.values())):
        raise _unavailable()
    if nested.issubset(waiting):
        return

    # Steps are registered in dependency order. A waiting prerequisite blocks all its descendants.
    blocked = set()
    for name, step in steps.items():
        if step._path in waiting or not step.previous_steps.isdisjoint(blocked):
            blocked.add(name)
        elif step._path in nested and name not in skipped:
            raise _unavailable()


async def restore_completed(context: RunContext, steps: dict, *, reasking: bool = False) -> list[str]:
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

    stopped = context.__dict__.get("_stopped_parent")
    if stopped and stopped[:2] == (context.parent_id, root.path):
        if stopped[2] is not None:
            raise RunCancelled("This workflow run already stopped.", reason=stopped[2])
        if context._resume_values:
            raise _unavailable()

    saved = context.__dict__.pop("_workflow_parent", None)
    if saved is None or saved[0] != context.parent_id:
        legacy = context.__dict__.get("_uncheckpointed_pause")
        if legacy and legacy[:2] == (context.parent_id, root.path):
            full = await context._tracing_provider.get_strict(context)
            _check_legacy_pause(legacy[2], full, reasking=reasking)
        return []
    parent = saved[1]
    old = parent[parent._root_call_id]
    if old.path != root.path:
        if context._resume_values:
            raise _unavailable()
        return []
    if reasking:
        if len(parent) == 1 and _owns_pause(old) and "workflow_progress" not in old.metadata:
            return []  # Still at the workflow's own gate.
        # A gate published before the handler would replace this checkpoint with an empty root.
        raise RunCancelled(
            "Answer the workflow approval and pending step together using the original parent ID.",
            reason="workflow_resume_unavailable",
        )
    if "workflow_progress" not in old.metadata and old.metadata.get("workflow_empty") == old.call_id:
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

    # Older checkpoints only describe direct steps. Verify work below a paused nested workflow
    # from the full trace, since the session read can project away all the tool spans.
    nested = {step._path for name, step in steps.items() if name not in calls and isinstance(step, Workflow)}
    if nested or any(key not in parent for key in calls.values()):
        parent = await context._tracing_provider.get_strict(context)
        if parent is None or parent._root_call_id != old.call_id:
            raise _unavailable()
        full = parent[old.call_id]
        if full.metadata.get("trace_truncated") or full.metadata.get("workflow_progress") != progress:
            raise _unavailable()

    if nested:
        skipped = progress.get("skipped", [])
        if not isinstance(skipped, list):
            raise _unavailable()
        _check_nested(parent, steps, nested, skipped)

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
