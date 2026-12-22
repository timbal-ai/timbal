"""Context ownership and final trace publication for a runnable invocation.

A task can drive several streams. Reclaim the active call after each yield, then return
to its caller after the final save and end hooks. A completed root leaves its context
available to the next top-level call for implicit session chaining.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import weakref
from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from uuid_extensions import uuid7

from ..state import get_call_id, get_parent_call_id, get_run_context, set_call_id, set_parent_call_id, set_run_context
from ..state.context import _HOOKS_CLOSED, _LIVE_CALLS, RunContext, _left_behind, _own_copy, _running_call
from ..types.events import OutputEvent
from ..types.run_status import RunStatus
from ..utils import dump
from .tool_calls import PAUSE_REASONS
from .tool_policy import describe_tool_policy

if TYPE_CHECKING:
    from ..state.tracing.span import Span
    from .runnable import Runnable


_CURRENT_TASK = asyncio.current_task


def _inherit_tool_policy(run_context: RunContext, entry_run_context: RunContext, entry_call_id: str) -> None:
    """Give a run started inside a call (``entry_call_id`` of ``entry_run_context``) that run's tool policy.

    A callable policy also gets an origin: the outermost call it came through, on whose span the new run's
    agents note what they were offered (``Agent._record_allowed_tools``), since a session continuing the
    parked outer run rebuilds the callable from that trace alone.
    """
    policy = entry_run_context._tool_policy
    run_context.__dict__["_tool_policy"] = policy
    if callable(policy):
        origin = entry_run_context.__dict__.get("_tool_policy_origin") or (entry_run_context, entry_call_id)
        run_context.__dict__["_tool_policy_origin"] = origin


def _left_of(deadline: float | None, loop: asyncio.AbstractEventLoop | None) -> float | None:
    """Seconds left before ``deadline``, a time of ``loop``'s clock (the loop that set it: a stream closed from another
    loop ends there, and that loop's clock may have another origin); 0 once it has passed; None for no deadline."""
    return None if deadline is None or loop is None else max(0.0, deadline - loop.time())


def _fork(runnable: Runnable, source: RunContext, parent_id: str | None, caller: str | None) -> RunContext:
    """Chain a completed session, or link a fresh run to the active call that launched it."""
    root = source.root_span()
    finished = root is not None and root.t1 is not None
    ctx = RunContext(
        parent_id=(parent_id or source.id) if finished else parent_id,
        tracing_provider=runnable.tracing_provider,
        platform_config=source.platform_config,
    )
    if finished and not parent_id:
        # Continuing a session without an explicit parent is distinct from retrying a stopped workflow.
        ctx.__dict__["_inherited_parent"] = (source.id, getattr(root.status, "code", None))
    if caller is None:
        return ctx
    # A background tool can outlive its run. Its policy still applies, but a consumer
    # that merely left a stream mid-way is not an invoker.
    _inherit_tool_policy(ctx, source, caller)
    if finished:
        from ..state.background import current_background_task_id

        if current_background_task_id() is None:
            return ctx
    else:
        ctx._invoked_by = {"run_id": source.id, "call_id": caller}
        if (span := source._trace.get(caller)) is not None:
            span.metadata.setdefault("invoked_runs", []).append(ctx.id)
    ctx.__dict__["_invoker"] = (source, caller)
    return ctx


def _link_caller(ctx: RunContext, entry: RunContext | None, caller: str) -> None:
    """A handler can install another context or clear it before launching a root."""
    invoking = _running_call(caller)
    if invoking is None:
        if _left_behind(caller):
            return
        # Work started inside a handler can still be running after the handler has finished.
        if entry is not None and caller in entry._trace:
            invoking = entry
    ctx.__dict__["_invoker"] = (invoking, caller)
    if invoking is not None and ctx._tool_policy is None:
        _inherit_tool_policy(ctx, invoking, caller)


async def _cutover(event: OutputEvent, control: Any, handoff: dict[str, Any], record: Any) -> None:
    """Resolve the handoff request after the foreground snapshot, even if the task already ended."""
    if record is None or not (record.task.done() or record.task.cancelling()):
        control.complete(event.call_id, handoff)
        return
    status = record.status_code()
    event.output = {**handoff, "status": status}
    event._output_dump = await dump(event.output)
    control.fail(RuntimeError(f"Foreground-to-background handoff ended before cutover: {status}."))
    control.unregister(event.call_id)


def _warn_unused(ctx: RunContext, path: str, values: Collection[str]) -> None:
    """An inherited answer can still be consumed while another task owns it."""
    unused = [
        key
        for key in values
        if key not in ctx._used_resume_ids
        and not any(key in answers for active in ctx._resume_scopes.values() for answers in active.values())
    ]
    if unused:
        from .runnable import _get_logger

        _get_logger().warning(
            "Unrecognized resume values ignored — these IDs did not "
            "match any approval gate or suspend() during this run.",
            unused_resume_ids=unused,
            runnable_path=path,
        )


def inherit_answers(ctx: RunContext, path: str, task_id: str, task: asyncio.Task) -> None:
    """Share the read-only snapshot until this task ends, even if cancelled before its first instruction."""
    if answers := ctx._resume_values:
        scopes = ctx._resume_scopes
        scopes[task_id] = {None: answers}

        def release(_task):
            _warn_unused(ctx, path, scopes.pop(task_id)[None])

        task.add_done_callback(release)


class Invocation:
    """One foreground call, including the state to restore when its stream ends."""

    __slots__ = ("context", "caller", "parent_id", "call_id", "installed")

    def __init__(self, runnable: Runnable, parent_run_id: str | None) -> None:
        parent = get_parent_call_id()
        caller = get_call_id()
        ctx = get_run_context()
        root = ctx is None or "." not in runnable._path
        self.caller = ctx, parent, caller, root
        if ctx is None:
            ctx = RunContext(parent_id=parent_run_id, tracing_provider=runnable.tracing_provider)
        elif root and ctx._trace:
            ctx = _fork(runnable, ctx, parent_run_id, caller)
        self.context = ctx
        set_run_context(ctx)

        # A root cannot inherit stale call IDs. Repair an orphaned child to the sole
        # in-trace parent that preserves a closed trace after a manual context swap.
        parent_id = None if root else caller
        if parent_id is not None and parent_id not in ctx._trace:
            from .runnable import _get_logger

            repaired = ctx._trace._root_call_id
            _get_logger().warning(
                "Ambient parent call id not found in the current run context; reparenting the "
                "span to the context's root so the trace stays closed. This usually means call "
                "ids leaked across a manual set_run_context() swap.",
                runnable_path=runnable._path,
                orphan_parent_call_id=parent_id,
                repaired_parent_call_id=repaired,
                run_id=ctx.id,
            )
            parent_id = repaired
        self.parent_id = parent_id
        self.call_id = uuid7(as_type="hex")
        set_parent_call_id(parent_id)
        set_call_id(self.call_id)
        assert self.call_id not in ctx._trace, f"Call ID {self.call_id} already exists in trace."

    def metadata(self, runnable: Runnable) -> dict[str, Any]:
        metadata = {**runnable.metadata}
        if self.parent_id is None:
            ctx = self.context
            entry, _, caller, _ = self.caller
            if caller is not None and ctx.__dict__.get("_invoker") is None:
                _link_caller(ctx, entry, caller)
            if ctx._invoked_by is not None:
                metadata["invoked_by"] = ctx._invoked_by
            if ctx._tool_policy is not None:
                metadata["tool_policy"] = describe_tool_policy(ctx._tool_policy)
            if isinstance(ctx.trigger, dict):
                # Reviewer provenance must survive later edits to ctx.trigger.
                metadata["trigger"] = _own_copy(ctx.trigger)
        return metadata

    def attach(self, span: Span, resume: dict[str, Any], background: Any) -> Any:
        """Publish the span before installing the temporary state owned by this invocation."""
        ctx = self.context
        ctx._trace[self.call_id] = span
        if ctx._loop is None:
            # A task's context already holds the run. Only remember its identity
            # for abandoned streams, otherwise the finished task retains itself.
            driver = _CURRENT_TASK()
            ctx.__dict__.update(
                _loop=asyncio.get_running_loop(), _driver=weakref.ref(driver) if driver is not None else None
            )
        self.installed = None
        if resume or background is not None:
            task_id = ctx._install_resume_values(self.call_id, resume) if resume else None
            self.installed = resume, task_id, background, ctx.__dict__.get("_background_handoff_control")
            if background is not None:
                ctx.__dict__["_background_handoff_control"] = background
        runnable = span.runnable
        control = None
        if runnable.background_mode == "auto" and runnable._is_async_gen and not runnable._is_orchestrator:
            control = ctx.__dict__.get("_background_handoff_control")
            if control is not None:
                control.register(self.call_id, runnable.name)
        _LIVE_CALLS[self.call_id] = ctx
        return control

    async def admit(self) -> None:
        """Wait for the previous root before loading its session or resolving defaults."""
        ctx = self.context
        session_store = ctx._bg_store
        if session_store is None and ctx.parent_id is not None:
            # Chained onto a run from before its session had a store: nothing was inherited.
            from ..state.background import store_joined_from

            session_store = store_joined_from(ctx.parent_id)
        if session_store is not None and session_store._continuation is not None:
            await session_store.admit_root_turn(ctx)
            self.reclaim()

    def reclaim(self) -> None:
        """Another stream on this task may have changed either the context or the active call."""
        if get_call_id() != self.call_id or get_run_context() is not self.context:
            set_run_context(self.context)
            set_parent_call_id(self.parent_id)
            set_call_id(self.call_id)

    def _release(self, path: str) -> None:
        ctx = self.context
        resume, task_id, background, previous_background = self.installed
        if resume:
            ctx._release_resume_values(task_id, self.call_id)
            _warn_unused(ctx, path, resume)
        if background is not None:
            background.close()
            if previous_background is not None:
                ctx._background_handoff_control = previous_background
            elif getattr(ctx, "_background_handoff_control", None) is background:
                del ctx._background_handoff_control

    def _leave(self) -> None:
        entry, parent, caller, root = self.caller
        # Leave a completed outer context for session chaining. A nested root must
        # restore the caller's context, but only a real invoker gets its IDs back.
        if caller is not None:
            set_run_context(entry)
        if root and (caller is None or self.context.__dict__.get("_invoker") is None):
            parent = caller = None
        set_parent_call_id(parent)
        set_call_id(caller)

    async def finish(
        self,
        span: Span,
        deadline: float | None,
        loop: asyncio.AbstractEventLoop | None,
        control: Any,
        transfer: tuple[dict[str, Any], asyncio.Future[None], Any] | None,
    ) -> OutputEvent:
        """Save before publishing OUTPUT or waking background work. End hooks run in the finished call."""
        ctx = self.context
        _LIVE_CALLS.pop(self.call_id, None)
        detached = transfer is not None
        if detached:
            handoff, ready, record = transfer
        if control is not None and not detached:
            control.unregister(span.call_id)
        now = int(time.time() * 1000)
        metadata = span.metadata
        if not detached:
            span.t1 = now
            if self.parent_id is None and getattr(span.status, "reason", None) in PAUSE_REASONS:
                ctx._publish_pause(span)
        event = OutputEvent(
            run_id=ctx.id,
            parent_run_id=ctx.parent_id,
            path=span.path,
            call_id=span.call_id,
            parent_call_id=span.parent_call_id,
            input=span.input,
            status=RunStatus(code="success", reason=None, message=None) if detached else span.status,
            output=handoff if detached else span.output,
            error=None if detached else span.error,
            t0=span.t0,
            t1=now,
            usage=span.usage,
            metadata={**metadata, "background_handoff": True} if detached else metadata,
        )
        event._input_dump = span._input_dump
        interrupted = False
        try:
            try:
                event._output_dump = await dump(handoff) if detached else span._output_dump
                await ctx._save_trace(barrier=detached or span is ctx.root_span())
                # The save can add tracing counters. Freeze usage before the continuation starts.
                event.usage = dict(span.usage)
            finally:
                if detached:
                    # Cancellation during the snapshot also cancels the child's wait.
                    if not ready.done():
                        ready.set_result(None)
                    if control is not None:
                        await _cutover(event, control, handoff, record)
        except BaseException:
            interrupted = True
            if self.parent_id is None and ctx._foreign_turn_of is not None:
                # A session's next turn reads this write. A second interruption only cuts the wait.
                with contextlib.suppress(BaseException):
                    await asyncio.shield(ctx._save_trace(barrier=True))
            raise
        finally:
            try:
                if self.parent_id is None and ctx._foreign_turn_of is not None:
                    scheduler, ctx._foreign_turn_of = ctx._foreign_turn_of, None
                    scheduler.foreign_finished(ctx.id, span.status)
                if self.installed is not None:
                    self._release(span.path)
                # Atomic with on_end when no hooks exist. Otherwise take the list under its lock.
                if (
                    self.parent_id is None
                    and ctx.__dict__.setdefault("_end_hooks", _HOOKS_CLOSED) is not _HOOKS_CLOSED
                    and (hooks := ctx._take_end_hooks())
                ):
                    try:
                        await ctx._run_end_hooks(self.call_id, _left_of(deadline, loop), hooks)
                    except BaseException:
                        # Preserve the original interruption if hooks are cut again.
                        if not interrupted:
                            raise
            finally:
                self._leave()
        return event
