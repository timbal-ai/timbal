import asyncio
import copy
import inspect
import os
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from uuid_extensions import uuid7

from .. import state
from ..errors import _STOP_REASONS, RunCancelled, SpanNotFound, _stop_reason
from . import pending
from .background import current_background_task_id
from .config import PlatformConfig
from .tracing import uploads
from .tracing.providers import (
    TRACING_UNSET,
    InMemoryTracingProvider,
    PlatformTracingProvider,
    TracingProvider,
    _TracingProviderUnset,
)
from .tracing.providers.platform import _ParentRead
from .tracing.span import Span
from .tracing.trace import Trace


def _get_logger():
    import structlog

    return structlog.get_logger("timbal.state.context")


# What a run without resume values holds. Read-only and shared by every context: a call
# installs a new mapping (``Runnable._stream``), nothing ever writes into one in place.
_NO_RESUME_VALUES: MappingProxyType[str, Any] = MappingProxyType({})
_NO_QUESTIONS = MappingProxyType({})
_NOTHING_WAITING: Mapping[tuple[str, str | None], tuple[str, str]] = MappingProxyType({})
# Waits before reading the parent's trace again when the read failed (a locked database, a busy file).
_PARENT_READ_RETRIES_S = (0.05, 0.2)

# call id -> the run context of every call whose stream has not ended (``Runnable._stream`` keeps it). An ambient
# call id found here is a call still running, whatever run context is set by now: a run minted under it, or a
# message posted to a session under it, comes from that call's code. An id a stream abandoned mid-way left behind
# in its consumer's task is gone from here once the loop has closed it.
_LIVE_CALLS: "dict[str, RunContext]" = {}
# The same for a detached call (a background child), from the task that runs its code being made until it ends:
# its stream is over, its handler is not.
_DETACHED_CALLS: "dict[str, RunContext]" = {}


# Calls whose stream its consumer closed before its end (``GeneratorExit``: an ``async for`` left mid-way is
# closed by the loop, from another task), each with the task that was consuming its run. Such an id stays behind
# in that task, where it means nobody's code; the same id in any other task is a copy in something the call's
# code started. Bounded: an id matters until the consumer's next run in that task, which clears it.
_ABANDONED_CALLS: "dict[str, weakref.ref | None]" = {}
_ABANDONED_CALLS_MAX = 4096


def _note_abandoned_call(call_id: str, run_context: "RunContext") -> None:
    _ABANDONED_CALLS[call_id] = run_context.__dict__.get("_driver")
    if len(_ABANDONED_CALLS) > _ABANDONED_CALLS_MAX:
        del _ABANDONED_CALLS[next(iter(_ABANDONED_CALLS))]


def _left_behind(call_id: str) -> bool:
    """Whether ``call_id``, ambient here, is only what a stream left mid-way left in the task that was consuming
    it: nobody's code is running under it. False for a call that ended any other way, and for the same id seen
    from another task (one the call's code started, which goes on after the stream is cut)."""
    if call_id not in _ABANDONED_CALLS:
        return False
    driver = _ABANDONED_CALLS[call_id]
    if driver is None:
        return False  # who was consuming it is not known: not shown to be a leftover
    try:
        task = driver()
        return task is not None and task is asyncio.current_task()
    except RuntimeError:  # no running loop here (a thread): not the consumer's task
        return False


def _running_call(call_id: str | None) -> "RunContext | None":
    """The run context of the call ``call_id`` while its code is still running, else None."""
    if call_id is None:
        return None
    return _LIVE_CALLS.get(call_id) or _DETACHED_CALLS.get(call_id)


class _NoDefault:
    """INTERNAL: Sentinel to distinguish 'no default provided' from 'default is None'."""

    def __repr__(self) -> str:
        return "<no default>"


_NO_DEFAULT = _NoDefault()


def _emit_sink_unpickle() -> None:
    """Unpickle target for :class:`_EmitSink` — a sink never survives serialization."""
    return None


class _EmitSink:
    """INTERNAL: per-call delivery channel for :meth:`RunContext.emit`.

    Attached to a span (``span._emit_sink``) for the duration of one runnable
    invocation, pointing wherever that call's processed handler events go:

    - Buffered (foreground): emitted events accumulate here and the owning
      ``Runnable._stream`` drains them at yield boundaries, interleaving them
      with the handler's own events. They never pass through the collector, so
      they cannot alter the call's output.
    - Forwarding (detached background child): events go straight to the
      child's background record log, which after detach is the only copy of
      its stream.

    Thread-safe: handlers may run off-loop (``offload_blocking`` /
    ``sync_to_async_gen`` executor threads). The owning loop is captured at
    creation; off-loop puts are marshalled with ``call_soon_threadsafe``.
    Fire-and-forget: no backpressure, no await, never raises — the same
    durability contract as the background ``put_nowait`` path.
    """

    __slots__ = ("_loop", "_forward", "_buffer", "closed")

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        forward: Callable[[Any], None] | None = None,
    ) -> None:
        self._loop = loop
        self._forward = forward
        # Lazily allocated on first emit — most calls never emit.
        self._buffer: deque[Any] | None = None
        self.closed = False

    def put(self, event: Any) -> None:
        """Deliver one event. Safe to call from any thread; never raises."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            self._put_on_loop(event)
            return
        try:
            self._loop.call_soon_threadsafe(self._put_on_loop, event)
        except RuntimeError:
            # Owning loop already closed — accepted fire-and-forget loss.
            _get_logger().debug("emit() after the owning event loop closed; event dropped.")

    def _put_on_loop(self, event: Any) -> None:
        if self.closed:
            _get_logger().debug("emit() after the call's stream closed; event dropped.", path=event.path)
            return
        if self._forward is not None:
            self._forward(event)
            return
        if self._buffer is None:
            self._buffer = deque()
        self._buffer.append(event)

    def has_pending(self) -> bool:
        return bool(self._buffer)

    def drain(self) -> list[Any]:
        """Take all buffered events. Loop-thread only; atomic (no await points)."""
        buffer = self._buffer
        if not buffer:
            return []
        drained = list(buffer)
        buffer.clear()
        return drained

    def close(self) -> None:
        """Stop accepting events. Already-buffered events remain drainable."""
        self.closed = True

    # A sink lives on its span (``span._emit_sink``) and holds the event loop
    # and possibly futures. Serializing providers snapshot traces via
    # deepcopy/pickle; the copy has no live stream to deliver to, so the sink
    # collapses to None instead of dragging asyncio internals along.
    def __copy__(self) -> None:
        return None

    def __deepcopy__(self, memo: dict) -> None:
        return None

    def __reduce__(self) -> tuple:
        return (_emit_sink_unpickle, ())


class _EarlierRunLookup:
    """A RunContext as ``TracingProvider.get()`` sees it when loading a run further up the chain.

    ``get()`` loads ``run_context.parent_id``; credentials and everything else come from the
    real context.
    """

    def __init__(self, original: "RunContext", parent_id: str) -> None:
        self._original = original
        self.parent_id = parent_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def _own_copy(value: Any) -> Any:
    """A deep copy of a trigger. Where it holds what cannot be copied (a caller's lock, a client), its dicts and
    lists are still copied one by one, and only those objects are shared."""
    try:
        return copy.deepcopy(value)
    except Exception:
        if isinstance(value, dict):
            return {key: _own_copy(item) for key, item in value.items()}
        if type(value) is list:
            return [_own_copy(item) for item in value]
        if type(value) is tuple:
            return tuple(_own_copy(item) for item in value)
        return value


# Taken by ``RunContext.on_end`` and by the step that takes a run's hooks at its end (``_take_end_hooks``): threads
# of one run (a handler's workers) may register at once, and each hook accepted must be in the list that is run. One
# for the module, not one per context: a lock in a context's state would not copy or pickle. A forked child gets its
# own (one held by another thread of the parent at the fork would never be released there).
_END_HOOKS_LOCK = threading.Lock()
# A run's end-hook list once its root has ended (``_end_hooks``: absent until a hook is added, then a list): on_end
# refuses new hooks. A root that ended with none closes registration with one atomic ``setdefault`` (Runnable._stream),
# no lock: on_end creates the list with ``setdefault`` too, so whichever comes first wins and the other sees it.
_HOOKS_CLOSED: tuple = ()


def _fresh_end_hooks_lock() -> None:
    global _END_HOOKS_LOCK
    _END_HOOKS_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_fresh_end_hooks_lock)


async def _awaited(awaitable: Any) -> Any:
    """Await what an end hook returned, on the loop that ends the run. A future or task that is done is read,
    whatever its loop (its outcome is there already). A pending one of another loop is not awaited: only that loop
    can finish it, and the run's end hands no work to another loop. That is raised, and logged as the hook's
    failure."""
    if asyncio.isfuture(awaitable):
        if awaitable.done():
            return awaitable.result()
        if awaitable.get_loop() is not asyncio.get_running_loop():
            # Not the future itself: its repr can carry what it holds.
            raise RuntimeError(
                f"an end hook returned a pending {type(awaitable).__name__} of another event loop than the one "
                "ending the run, which cannot await it. Return a coroutine or a future of the run's own loop; for "
                "work on another loop, asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coroutine, that_loop))"
            )
    return await awaitable


class RunContext(BaseModel):
    """Runtime execution context shared across all components in a run.

    The RunContext provides a centralized location for:
    - Execution tracing and monitoring
    - Data sharing between steps and components
    - Usage tracking and statistics
    - Parent-child run relationships

    This context is automatically created and managed by the framework and is accessible
    through get_run_context() in runtime callables like default param callables and hooks.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="allow",
    )

    id: str = Field(
        default_factory=lambda: uuid7(as_type="hex"),  # type: ignore
        description="Unique identifier for the run.",
    )
    parent_id: str | None = Field(
        default=None,
        description="Whether this run is a direct child of another run.",
    )

    platform_config: PlatformConfig | None = Field(
        default=None,
        description="Platform configuration for the run.",
    )

    # Keep the platform's per-call credentials available to tools, out of dumps and repr.
    # Existing tools also read the original mapping directly.
    call_control: Any = Field(default=None, exclude=True, repr=False)
    # Only for this turn. The receiving agent stores the notice in its memory.
    voice_session_notice: Any = Field(default=None, exclude=True, repr=False)

    trigger: Any = Field(
        default=None,
        description=(
            "What started this run: an object is stamped as the root span's metadata.trigger when it has none "
            '(e.g. {"kind": "routine", "routine_id": ..., "fire_id": ..., "scheduled_at": ...}). Any value is '
            "kept as given, as any key of a run context was before this field existed; anything but an object "
            "is not used. An object is the context's own copy, taken when the context is made: a caller that "
            "goes on to change its dict (the next fire of a routine) changes nothing of this run."
        ),
    )

    @field_validator("trigger")
    @classmethod
    def _own_trigger(cls, value: Any) -> Any:
        return _own_copy(value) if isinstance(value, dict) else value

    tracing_provider: Any = Field(
        default=TRACING_UNSET,
        description=(
            "Tracing provider to use for this run. "
            "TRACING_UNSET (default) → auto-detect from env/config. "
            "None → disable tracing entirely. "
            "A TracingProvider subclass → use that provider."
        ),
        exclude=True,
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_platform_config(cls, data: Any) -> Any:
        """Normalize platform_config from legacy 'timbal_platform_config' key."""
        if isinstance(data, dict):
            # Only use legacy key if platform_config is not present
            if "timbal_platform_config" in data and "platform_config" not in data:
                data["platform_config"] = data.pop("timbal_platform_config")
            elif "timbal_platform_config" in data:
                del data["timbal_platform_config"]
        return data

    # NOTE — runtime state is stored as plain instance attributes assigned in
    # model_post_init, NOT pydantic PrivateAttr declarations. PrivateAttr reads
    # route through BaseModel.__getattr__ (~20x slower than __dict__ lookup) and
    # _trace/_tracing_provider are read on every runnable call:
    #   _base_path: Path | None
    #   _trace: Trace
    #   _tracing_provider: type[TracingProvider] | None
    #   _session_data: dict | None
    #   _bg_store: BackgroundTaskStore — session bag of detached children;
    #       inherited across sequential turns via parent_id (see background.py)
    #   _continuation_owner: weakref | None — the SessionScheduler whose own run
    #       this is (see core/session_scheduler.py); None for ordinary runs
    #   _foreign_turn_of: SessionScheduler | None — the scheduler that admitted this
    #       root run into a session it owns, told when the run ends (strong until
    #       then: a release it defers completes there)
    #   _steering: bool | None — the channel that started this run asks its root agent to
    #       take ``lane="next"`` session events between steps (``Agent.steering=None``),
    #       or, False, forbids it for this turn whatever the agent says (a wake)
    #   _tool_policy: "read_only" | Collection[str] | Callable | ReadOnlyWithin | None — narrows
    #       the tools every agent in this run offers its model (``Agent._tool_allowed``)
    #   _tool_policy_origin: (RunContext, call_id) | None — for a run started inside a call
    #       under a callable policy, the outermost such call: its agents note what the policy
    #       let through on that call's span too (``timbal.core.tool_policy``)
    #   _silence_token: str | None — a root agent whose final answer is exactly this
    #       marks its span ``metadata.silent`` (a turn the runtime started may stay quiet)
    #   _cut: asyncio.Event | None — set by the channel on a 'now' message: the steering
    #       root agent cuts its answer or its interruptible tools and takes the message
    #   _trace_unsaved: bool — the latest write-through save of the trace failed (cleared by the
    #       next one that lands): what the provider holds is behind the run. A chat session does
    #       not go on to the next turn while it is (the next turn reads this one from the provider)
    #   _before_steering: durable chat hook that commits a batch containing message options before delivery.
    #   _before_tool_dispatch: async (agent_path, [(tool_use_id, name, input)], *, command=False) | None — awaited
    #       by every agent of the run right before it runs tool calls (a model's, a slash
    #       command's, those a resume left pending): a durable chat session records them
    #       first, so a restart knows what may have run
    #   _resume_scopes: each task's read-only answer mappings by call ID. A nested resume
    #       temporarily overlays the outer answers. A detached task starts with a snapshot.
    #   _used_resume_ids: set — resume ids that matched a gate or ``suspend()``
    #       during this run; used to warn about unrecognized resume values.
    #   _invoked_by: dict | None — ``{"run_id", "call_id"}`` of the call whose
    #       code started this run (an Agent called inside a tool or step body);
    #       stamped on the root span. Not ``parent_id``: that chains turns.
    #   _invoker: (RunContext | None, call_id) | None — the run and the call whose code started
    #       this one: set when the run's root span is minted while a call is ambient that is
    #       still running (``_LIVE_CALLS`` / ``_DETACHED_CALLS``: an Agent called inside a tool
    #       or step body, forked or on a context the handler built and set; a background
    #       child), or that has ended (a task it left running), unless the id is only what a
    #       stream left mid-way left in its consumer's task (``_left_behind``, by ``_driver``:
    #       a weak reference to the consuming task, noted when the root starts). The run is None when it
    #       cannot be told. The
    #       way up the call chain across runs: an approval reviewer follows it to the agent the
    #       person talks to, since this run's own root agent got its prompt from that call's
    #       code. ``_invoked_by`` is the fork's link as ids, for the trace
    #   _parent_pending: (parent_id, {(approval_id, tool_call_id): (original run, original approval id)})
    #       for gates the parent left waiting, read once when a gate asks (``_left_waiting``)
    #   _live_background: int — background work (spawned tasks, handed-off
    #       continuations) running on this context; it can outlive the root run.
    #   _save_turn: None | uploads._Queues — a ``sync`` provider's saves of this run, one at a time per
    #       event loop (``uploads.write_through``): per loop, a mark while one is being written, the queue
    #       they wait in once two overlapped. Absent until the run's first such save
    # ``_invoker``, ``_parent_pending``, ``_driver`` and ``_save_turn`` are only set when they apply (read
    # them with ``__dict__.get``): a default for each would be paid by every run.
    # Do not add class-level annotations for them — pydantic would turn any
    # annotated underscore name back into a (slow) private attribute.

    def pending_approvals(self) -> list[dict[str, Any]]:
        """Return metadata for every span currently waiting on approval.

        Useful when an OutputEvent's status is cancelled/approval_required and
        the caller wants to enumerate every approval that needs a decision
        before retrying the run with ``resume={...}``. Includes
        ``expired``/``expired_at`` when the previous decision was rejected for
        TTL reasons so a UI can flag stale approvals to the operator.

        Tolerates both ``RunStatus`` instances and dicts, since traces loaded
        from JSONL/SQLite providers carry status as a dict.
        """
        if (root := self.root_span()) is not None and _stop_reason(root.status):
            return []
        entries: list[dict[str, Any]] = []
        for span in self._trace.values():
            approval = pending.waiting_metadata(span, "approval_required", "approval")
            if approval is not None:
                entry = {
                    "approval_id": approval["id"],
                    "path": span.path,
                    "call_id": span.call_id,
                    "tool_call_id": approval.get("tool_call_id"),
                    "prompt": approval.get("prompt"),
                    "description": approval.get("description"),
                    "kind": approval.get("kind"),
                    "ui": approval.get("ui"),
                    "input_schema": approval.get("input_schema"),
                    "grant_key": approval.get("grant_key", span.path),
                    "grantable": approval.get("grantable", True),
                    "metadata": approval.get("metadata", {}),
                    "input": approval.get("input"),
                }
                if approval.get("expired"):
                    entry["expired"] = True
                    entry["expired_at"] = approval.get("expired_at")
                entries.append(entry)
        return entries

    @property
    def _resume_values(self) -> Mapping[str, Any]:
        """Foreground and detached tasks share a trace but release their answers independently."""
        scopes = self.__dict__.get("_resume_scopes")
        active = scopes and scopes.get(current_background_task_id())
        if not active:
            return _NO_RESUME_VALUES
        if len(active) == 1:
            return next(iter(active.values()))
        return MappingProxyType({key: value for answers in active.values() for key, value in answers.items()})

    @property
    def _approval_targets(self) -> dict[str, str | None]:
        """One-call approvals by card ID. Missing means unreserved, a tool call ID reserves it, None means spent."""
        return self.__dict__.setdefault("_approval_targets", {})

    def _install_resume_values(self, call_id: str, answers: dict[str, Any]) -> str | None:
        task_id = current_background_task_id()
        active = self.__dict__.setdefault("_resume_scopes", {}).setdefault(task_id, {})
        active[call_id] = MappingProxyType(answers)
        return task_id

    def _release_resume_values(self, task_id: str | None, call_id: str) -> None:
        """Parallel calls may finish in either order. Release only this call's own answers."""
        active = self._resume_scopes.get(task_id)
        if active:
            del active[call_id]
            if not active:
                del self._resume_scopes[task_id]

    def _retire_answers(self, retired: set[str]) -> None:
        """Withdraw a refused call's answers everywhere, including detached and enclosing calls.

        A later call with the same path and input could otherwise spend a refused approval.
        These answers were recognized even though the tools did not run.
        """
        if not retired:
            return
        self._used_resume_ids.update(retired)
        for active in self._resume_scopes.values():
            for call_id, answers in active.items():
                if not retired.isdisjoint(answers):
                    active[call_id] = MappingProxyType({k: v for k, v in answers.items() if k not in retired})

    def pending_interactions(self) -> list[dict[str, Any]]:
        """Return metadata for every span currently suspended on input.

        Mirror of :meth:`pending_approvals` for ``suspend()``-based interactions
        (e.g. ``ask_user``, ``confirm``, or any custom interaction tool). When an
        OutputEvent's status is cancelled/input_required, enumerate every
        suspension so a UI can render each prompt and the caller can retry the
        run with ``resume={interaction_id: value, ...}``.

        Tolerates both ``RunStatus`` instances and dicts, since traces loaded
        from JSONL/SQLite providers carry status as a dict.
        """
        if (root := self.root_span()) is not None and _stop_reason(root.status):
            return []
        return [
            {
                "interaction_id": card["id"],
                "kind": card.get("kind", "suspend"),
                "path": span.path,
                "call_id": span.call_id,
                "tool_call_id": card.get("tool_call_id"),
                "payload": card.get("payload", {}),
                "response_schema": card.get("response_schema"),
            }
            for span in self._trace.values()
            if (card := pending.waiting_metadata(span, "input_required", "suspension"))
        ]

    def model_post_init(self, __context: Any) -> None:
        """Initialize the RunContext after Pydantic model creation.

        Sets up the tracing provider based on available configuration.
        Defaults to in-memory tracing if no custom provider is configured.

        If no platform_config is provided, attempts to resolve it from
        environment variables and ~/.timbal/ config files.
        """
        from .background import bind_background_store
        from .config_loader import resolve_platform_config

        # Plain instance attributes (see NOTE above), set in one go: BaseModel.__setattr__ costs ~1 µs each.
        self.__dict__.update(
            _base_path=None,
            _session_data=None,
            # Captured once per run so off-loop emit() can marshal onto it.
            # None until the first Runnable._stream on this context.
            _loop=None,
            _used_resume_ids=set(),
            _invoked_by=None,
            _live_background=0,
            _trace=Trace(),
            _continuation_owner=None,
            _foreign_turn_of=None,
            _steering=None,
            # The ChatSession this run belongs to (its id), for MCP provenance (``timbal.ai/session_id``).
            _session_id=None,
            # The run's place among agents that message each other (core/peers.py): the session's directory
            # membership (offers send_to_agent), and the deepest reply chain of the agent messages it received.
            _peer=None,
            _peer_hops=None,
            _tool_policy=None,
            _tool_policy_origin=None,
            _silence_token=None,
            _cut=None,
            _before_tool_dispatch=None,
            _before_steering=None,
            _trace_unsaved=False,
        )
        # Inherit the parent session's background-task bag (usually None) so a
        # finished parent turn can still list/peek/cancel running builders.
        # Allocates nothing unless this session actually has children.
        bind_background_store(self)

        # Explicit provider set on the runnable — skip tracing auto-detection.
        # None means tracing is disabled; a class means use that provider.
        if not isinstance(self.tracing_provider, _TracingProviderUnset):
            if self.tracing_provider is not None and (
                not isinstance(self.tracing_provider, type) or not issubclass(self.tracing_provider, TracingProvider)
            ):
                raise TypeError(
                    f"tracing_provider must be a TracingProvider subclass, None, or TRACING_UNSET — "
                    f"got {self.tracing_provider!r}. "
                    f"Pass the class itself (e.g. MyProvider), not an instance. "
                    f"Use MyProvider.configured(...) to set provider-specific options."
                )
            if self.platform_config is None and self.tracing_provider is not None:
                self.platform_config = getattr(self.tracing_provider, "platform_config", None)
            self.platform_config = resolve_platform_config(self.platform_config)
            self.__dict__["_tracing_provider"] = self.tracing_provider
            return

        # Platform credentials are also used by model proxies and tools, even
        # when traces are local or disabled.
        self.platform_config = resolve_platform_config(self.platform_config)

        if self.platform_config:
            use_platform_traces = self.platform_config.sync_traces_enabled is not False
            if use_platform_traces and self.platform_config.subject and self.platform_config.subject.app_id:
                _get_logger().info(
                    f"Platform configuration found (subject: {self.platform_config.subject}). "
                    "Using platform tracing provider.",
                    event_name="tracing_setup",
                    run_id=self.id,
                )
                self.__dict__["_tracing_provider"] = PlatformTracingProvider
                return
            if self.platform_config.sync_traces_enabled is False:
                _get_logger().info(
                    "Sync traces disabled (sync_traces_enabled=False). Using in-memory tracing provider.",
                    event_name="tracing_setup",
                    run_id=self.id,
                )
            else:
                _get_logger().warning(
                    "Platform configuration found but no valid subject. "
                    "Please set TIMBAL_ORG_ID and TIMBAL_APP_ID environment variables to enable platform tracing.",
                    event_name="tracing_setup",
                    run_id=self.id,
                )
        _get_logger().info(
            "Using in-memory tracing provider.",
            event_name="tracing_setup",
            run_id=self.id,
        )
        self.__dict__["_tracing_provider"] = InMemoryTracingProvider

    def _parent_lookup(self) -> Any:
        """Consume the startup lookup once. Admission can change the parent or provider."""
        read = self.__dict__.pop("_startup_parent", None)
        return read if read is not None and read.matches(self) else self

    async def _get_parent_trace(self, run_id: str | None = None) -> Trace | None:
        """Load the trace data for the parent run, or for ``run_id`` further up the chain.

        INTERNAL METHOD: This method is intended for internal framework use.
        Use with caution as it involves async I/O operations and direct
        interaction with the tracing provider.

        Returns:
            The run's tracing data, or None if this is a root run or the
            provider could not produce it. Provider failures are deliberately
            not fatal: unlike the in-memory provider, the platform provider
            *raises* on a missing or unreachable run, and a dangling or flaky
            ``parent_id`` must degrade to "continue without memory" — the same
            path callers already take for ``None`` — not abort a run (or end a
            voice call) that can otherwise proceed.
        """
        parent_id = run_id or self.parent_id
        if parent_id and self._tracing_provider is not None:
            lookup = self._parent_lookup() if parent_id == self.parent_id else _EarlierRunLookup(self, parent_id)
            try:
                return await self._tracing_provider.get(lookup)
            except Exception as e:
                _get_logger().error(
                    "Parent trace fetch failed. Continuing without it...",
                    parent_id=parent_id,
                    run_id=self.id,
                    error=str(e),
                )
                return None
        return None

    async def _save_trace(self, *, barrier: bool = False) -> bool:
        """Save the trace data for the run.

        INTERNAL METHOD: This method is intended for internal framework use.
        It persists the current run's trace data using the configured
        tracing provider. Manual calls to this method may interfere with
        the framework's automatic tracing lifecycle.

        A provider failure does not fail the run: the run already happened,
        and failing it loses the reply along with the trace (a platform 403
        for a parent run that was never stored, an outage past the retries).
        It is logged and counted as ``tracing:save_failed`` in usage.
        Cancellation still propagates.

        With a buffered provider, a save while the run is still going is
        scheduled instead (:mod:`timbal.state.tracing.uploads`), including
        saves while background work outlives the root run. With an end-only
        provider it is skipped: only barriers store.
        ``barrier=True`` (the end of the root run, a snapshot that must be
        stored before the caller goes on) stores it now, after any upload in
        flight.

        Returns:
            False when the provider failed to store this snapshot. A scheduled
            save returns True; its failures are counted when they happen.
        """
        # Sync session data to root span before saving. Skip when the session
        # was never populated ({} from get_session()) and never synced before —
        # avoids a dump() per span completion for the common no-session case.
        root = self.root_span()
        if root is not None and self._session_data is not None and (self._session_data or root.session is not None):
            from ..utils import dump

            root.session = self._session_data
            root._session_dump = await dump(self._session_data)
        if self._tracing_provider is None:
            return True
        mode = ""
        if not barrier and root is not None and (root.t1 is None or self._live_background > 0):
            mode = uploads.durability(self._tracing_provider)
            if mode == "end":
                uploads.count(self, "tracing:saves_coalesced")
                return True
            if mode == "buffered" and uploads.schedule(self):
                return True
        metrics = uploads.metrics_on(self._tracing_provider, mode)
        t0 = time.monotonic() if metrics else None
        try:
            wrote = await uploads.write_through(self, self._tracing_provider.put, mode)
        except Exception as e:
            _get_logger().error(
                "Trace save failed. The run continues, but this snapshot was not stored...",
                run_id=self.id,
                parent_id=self.parent_id,
                error=str(e),
            )
            self.update_usage("tracing:save_failed", 1)
            self.__dict__["_trace_unsaved"] = True
            return False
        finally:
            if t0 is not None and (wait_ms := round((time.monotonic() - t0) * 1000)):
                self.update_usage("tracing:wait_ms", wait_ms)
        # Stored either way. A save another one's write held (overlapping saves of a sync provider) is not a write.
        if metrics:
            self.update_usage("tracing:saves_coalesced" if wrote is False else "tracing:saves", 1)
        self.__dict__["_trace_unsaved"] = False
        return True

    async def _end_background_work(self) -> None:
        """INTERNAL: one piece of background work on this context finished.

        After the root run its end is a barrier: what it wrote last (a spawned
        task's real output over its placeholder) and anything buffering left
        pending are stored, and the run's upload state is released. Before
        the root's end, that barrier stores it.
        """
        self._live_background -= 1
        root = self.root_span()
        if root is not None and root.t1 is not None:
            await self._save_trace(barrier=True)

    async def _continue_from(self, run_id: str) -> None:
        """Chain this run onto ``run_id`` instead of the parent it started with.

        INTERNAL METHOD: only before the run has read its history or written
        session data (session admission). Reloads session data from the new
        parent; the root span keeps the requested parent as
        ``metadata.requested_parent_id``. The run's START event already went
        out with the requested parent.
        """
        requested = self.parent_id
        self.parent_id = run_id
        self.__dict__["_session_data"] = None
        await self.get_session()
        root = self.root_span()
        if root is not None:
            root.metadata["requested_parent_id"] = requested

    async def get_session(self) -> dict[str, Any]:
        """Get session data that persists across runs."""
        if self._session_data is None:
            self.__dict__["_session_data"] = {}
            if self.parent_id and self._tracing_provider is not None:
                lookup = self._parent_lookup()
                try:
                    if lookup is self and _ParentRead.supported(self._tracing_provider):
                        lookup = _ParentRead(self)
                    trace = await self._tracing_provider.get(lookup)
                except Exception as e:
                    # Same degrade-to-empty as a missing trace below: the
                    # platform provider raises on a dangling/unreachable run
                    # where in-memory returns None, and session data is
                    # auxiliary — a run that can proceed without it should.
                    _get_logger().error(
                        "Parent trace fetch failed. Continuing without session data...",
                        parent_id=self.parent_id,
                        run_id=self.id,
                        error=str(e),
                    )
                    trace = None
                if (trace is None or trace._root_call_id is None) and self._resume_values and self._claims_questions():
                    # A lenient store can report a failed read as missing. Verify before entering
                    # the handler because suspend() is synchronous and cannot retry the lookup.
                    trace = await self._read_parent_strict()
                    # The gate can reuse this strict read, even when it confirmed the parent is absent.
                    self.__dict__["_parent_pending"] = (self.parent_id, pending.approvals(trace, self.parent_id))
                if trace is None or trace._root_call_id is None:
                    _get_logger().error(
                        "Parent trace not found. Continuing without session data...",
                        parent_id=self.parent_id,
                        run_id=self.id,
                    )
                    return self._session_data
                root_span = trace.get(trace._root_call_id)
                assert root_span is not None, "Root span not found"
                self._remember_pauses(trace, root_span)
                if root_span.session is not None:
                    self._session_data.update(root_span.session)
                elif (
                    lookup is not self
                    and lookup.matches(self)
                    and isinstance(root_span.status, dict)
                    and root_span.status.get("code") == "success"
                    and not root_span.usage.get("suspends:required")
                ):
                    # No mutable session values or pending cards are shared with the history reader.
                    self.__dict__["_startup_parent"] = lookup
        return self._session_data

    @staticmethod
    def _is_agent_or_gated_tool(parent: Span, reason: str | None) -> bool:
        # A workflow can change its display type across deployments, even to "Agent" or "Tool".
        # Look for agent turn memory or a tool stopped at its own gate before it could run.
        if isinstance(parent.memory, list) and parent.memory:
            return True
        if parent.metadata.get("type") != "Tool" or reason not in ("approval_required", "approval_denied", "cancelled"):
            return False
        gate = pending.waiting_metadata(parent, reason, "approval")
        return (
            gate is not None
            and isinstance(parent.output, dict)
            and parent.output.get("approval_id") == gate["id"]
            and parent.output.get("status") == reason
            and (reason != "approval_required" or "resolution" not in gate)
        )

    def _parent_state_known(self) -> bool:
        """A fresh turn can follow a local success even when the previous run had tracing disabled."""
        state = self.__dict__
        known = state.get("_question_origins")
        if known is not None and known[0] == self.parent_id:
            return True
        return not self._resume_values and state.get("_inherited_parent") == (self.parent_id, "success")

    def _pause_for_root(self) -> tuple[str | None, dict | None]:
        """A session can be preloaded before the runnable is known. Bind its pause at use time."""
        saved = self.__dict__.get("_parent_pause")
        if saved:
            parent_id, path, origin, calls = saved
            if parent_id == self.parent_id and path == self.root_span().path:
                return origin, calls
        return None, None

    def _publish_pause(self, root: Span) -> None:
        """Carry the waiting batch and unfinished calls on the root that the next session read will load."""
        state = self.__dict__
        batch = state.pop("_pending_batch", None)
        if batch is not None and batch.parent_id == self.parent_id:
            batch.publish(root, self._question_origins[1])

        # Keep replay data out of the public output event and off completed turns.
        origin, previous = self._pause_for_root()
        if origin and previous is None:
            # A damaged pause must remain unreadable even if this turn paused before reaching the call.
            root.metadata = {**root.metadata, "voice_call_root_id": origin, "voice_pause": None}
            return
        calls = state.pop("_voice_pause", None)
        if previous:
            calls = {**previous, **(calls or {})}
        if calls and (progress := root.metadata.get("workflow_progress")):
            completed = progress["completed"]
            calls = {key: entry for key, entry in calls.items() if any(owner not in completed for owner in entry[0])}
        if not calls:
            if origin:
                root.metadata = {**root.metadata, "pause_origin": origin}
            return
        root.metadata = {
            **root.metadata,
            "voice_call_root_id": origin or self.id,
            "voice_pause": {"call_id": root.call_id, "calls": calls},
        }

    def _remember_pauses(self, trace: Trace, root_span: Span) -> None:
        # Re-asking a question on a partial resume must keep its original claim key.
        # A nested call can pause even when its caller handles the pause and returns successfully.
        status = root_span.status
        code = status.get("code") if isinstance(status, dict) else getattr(status, "code", None)
        parent_id = self.parent_id
        if code == "cancelled" or code is None:
            reason = status.get("reason") if isinstance(status, dict) else getattr(status, "reason", None)
            metadata = root_span.metadata
            if reason in ("input_required", "approval_required"):
                origin = metadata.get("voice_call_root_id")
                calls = {}
                if "voice_call_root_id" in metadata or "voice_pause" in metadata:
                    voice = metadata.get("voice_pause")
                    valid = origin and isinstance(voice, dict) and voice.get("call_id") == root_span.call_id
                    records = voice.get("calls") if valid and not metadata.get("trace_truncated") else None
                    calls = records if isinstance(records, dict) and records else None
                origin = origin or metadata.get("pause_origin", parent_id)
                self.__dict__["_parent_pause"] = (parent_id, root_span.path, origin, calls)
            if (
                code == "cancelled"
                and reason not in _STOP_REASONS
                and ("workflow_progress" in metadata or metadata.get("workflow_empty") == root_span.call_id)
            ):
                self.__dict__["_workflow_parent"] = (parent_id, trace)
            elif self._resume_values or not self._is_agent_or_gated_tool(root_span, reason):
                # A session projection can hide completed steps under an unfinished "Tool" root.
                if reason in ("approval_required", "input_required") or (
                    code is None and metadata.get("type") == "Tool" and not self._resume_values
                ):
                    self.__dict__["_uncheckpointed_pause"] = (parent_id, root_span.path, root_span.call_id)
                elif code is None or self._resume_values or self.__dict__.get("_inherited_parent") != (parent_id, code):
                    # An unfinished root can hide completed work. A denial ends only the original run.
                    stop = reason if reason in _STOP_REASONS else "workflow_resume_unavailable"
                    self.__dict__["_stopped_parent"] = (parent_id, root_span.path, stop)
        elif code == "success" and root_span.metadata.get("type") == "Workflow":
            self.__dict__["_stopped_parent"] = (parent_id, root_span.path, None)
        record = pending.record_of(root_span) if code == "cancelled" else None
        required = root_span.usage.get("suspends:required", 0)
        origins = _NO_QUESTIONS
        if code != "success" or required:
            # One scan. A setup pause has no child spans for the batch, only its stored claim keys.
            batch = pending.PendingBatch.from_root(root_span, parent_id, record) if record else None
            if batch:
                self.__dict__["_pending_batch"] = batch
            inherited = (record or {}).get("questions", {})
            origins = dict(inherited or {})
            gated = None
            if record and (pairs := record.get("gated_questions")):
                gated = {(key, call): question for key, call, question in pairs}
            for span in trace.data.values():
                if card := pending.waiting_metadata(span, "input_required", "suspension"):
                    required -= 1
                    gate = span.metadata.get("approval")
                elif gate := pending.waiting_metadata(span, "approval_required", "approval"):
                    if batch:
                        batch.approvals.append(pending.approval_key(gate, parent_id))
                    card = gate.get("pending_question")
                else:
                    continue
                if not card:
                    continue
                origins[card["id"]] = card.get("pending_since") or parent_id
                if isinstance(gate, dict) and gate.get("id"):
                    if gated is None:
                        gated = {}
                    gated[gate["id"], gate.get("tool_call_id")] = card["id"]
            if gated:
                self.__dict__["_gated_questions"] = gated
                if batch:
                    batch.gated_questions = gated
            # A provider without claims can return a projection that omits intact child spans.
            if inherited is None or (required > 0 and self._claims_questions()):
                origins = None
        if root_span.metadata.get("resume_question_changed") or (
            self._resume_values
            and code == "cancelled"
            and (status.get("reason") if isinstance(status, dict) else status.reason) == "resume_input_changed"
        ):
            origins = None
        self.__dict__["_question_origins"] = (parent_id, origins)

    def _claims_questions(self) -> bool:
        provider = self._tracing_provider
        return (
            provider is not None
            and provider.claim_interaction.__func__ is not TracingProvider.claim_interaction.__func__
        )

    async def _question_origin_for_pause(self, interaction_id: str) -> str | None:
        """A missing parent permits a fresh question. An unreadable one may already own its claim."""
        provider = self._tracing_provider
        known = self.__dict__.get("_question_origins")
        if (
            self.parent_id
            and provider is not None
            and not self._resume_values
            and (known is None or known[0] != self.parent_id)
            and self._claims_questions()
        ):
            # A normal session read can report a failed read as missing. Check only
            # when actually asking, never to accept an answer without its parent.
            trace = await provider.get_strict(self)
            if trace is None:
                return None
            if trace._root_call_id is not None and (root := trace.get(trace._root_call_id)) is not None:
                self._remember_pauses(trace, root)
        return self._question_origin(interaction_id)

    def _question_origin(self, interaction_id: str) -> str | None:
        """The run under which a question first waited. Never guess after a failed parent read."""
        provider = self._tracing_provider
        if not self.parent_id or provider is None:
            return None
        known = self.__dict__.get("_question_origins")
        if known is None or known[0] != self.parent_id:
            if not self._claims_questions():
                return None
            raise RuntimeError(f"Cannot verify pending questions for parent run {self.parent_id}.")
        if known[1] is None:
            raise RunCancelled(
                "The stored trace cannot verify the pending question. Start a new request.",
                reason="resume_input_changed",
            )
        return known[1].get(interaction_id)

    def _claim_question(self, interaction_id: str) -> None:
        """Reserve a pending answer before a handler or an MCP server can act on it."""
        origin = self._question_origin(interaction_id)
        if origin is not None and not self._tracing_provider.claim_interaction(origin, interaction_id, str(self.id)):
            raise RunCancelled("Another run already claimed this answer.", reason="interaction_already_claimed")

    async def _read_parent_strict(self) -> Trace | None:
        """Retry transient failures only. A definitive absence is a single strict read."""
        for pause in _PARENT_READ_RETRIES_S:
            try:
                return await self._tracing_provider.get_strict(self)
            except Exception:
                await asyncio.sleep(pause)
        return await self._tracing_provider.get_strict(self)

    async def _left_waiting(self) -> Mapping[tuple[str, str | None], tuple[str, str]]:
        """The approvals the run this one continues left waiting: this run is running those calls again, and so
        may any other run continuing the same one, with resume values or without. Empty when it left none (or
        this run continues nothing).

        Keyed by ``(approval_id, tool_call_id)``: the approval id alone is the call's path and arguments, and a
        second call with the same ones (the model reads the same status again) is another call, with a gate of
        its own. Each maps to the run and approval id it first waited under, the key for its durable claim. A gate a
        partial resume carried forward (answered one, asked again for the other) still waits in the run before
        as well, and runs continuing either must claim the same thing.

        Read from the parent's trace, once per run, when a gate first asks (never with a provider that keeps no
        claims: there is nothing to decide). Read with ``get_strict``: the built-in providers' ``get`` answers a
        failed read with None, which would read as a parent that left nothing waiting. A read that fails is
        tried again shortly; one that keeps failing raises :class:`~timbal.errors.ApprovalStateUnreadable`, and
        the gate that asked fails without running or asking again (see there).
        """
        parent_id = self.parent_id
        provider = self._tracing_provider
        if not parent_id or provider is None:
            return _NOTHING_WAITING
        if provider.claim_approval.__func__ is TracingProvider.claim_approval.__func__:
            return _NOTHING_WAITING
        known = self.__dict__.get("_parent_pending")
        if known is None or known[0] != parent_id:
            try:
                trace = await self._read_parent_strict()
            except Exception as e:
                from ..errors import ApprovalStateUnreadable

                _get_logger().error(
                    "Parent trace fetch failed. Its approvals cannot be resolved in this run.",
                    parent_id=parent_id,
                    run_id=self.id,
                    error=str(e),
                )
                raise ApprovalStateUnreadable(
                    f"The run being continued ({parent_id}) could not be read, so its approvals cannot be resolved: {e}"
                ) from e
            waiting = pending.approvals(trace, parent_id)
            known = self.__dict__["_parent_pending"] = (parent_id, waiting)
        return known[1]

    def root_span(self) -> Span | None:
        """Get the root span of the trace (the first span with no parent)."""
        if self._trace._root_call_id is None:
            return None
        return self._trace.get(self._trace._root_call_id)

    def parent_of(self, span: Span) -> Span | None:
        """Get the parent of a span. If the span has no parent, it's the root."""
        if span.parent_call_id is None:
            return None
        return self._trace.get(span.parent_call_id)

    def current_span(self) -> Span:
        """Get the span for the current call."""
        call_id = state.get_call_id()
        span = self._trace.get(call_id)
        if not span:
            raise RuntimeError(f"Could not resolve current span for call ID {call_id}")
        return span

    def call_stack(self) -> Iterator[tuple["RunContext", Span]]:
        """Yield (context, span) pairs from the current call through its local invokers."""
        context = self
        span = context.current_span()
        while True:
            yield context, span
            if span.parent_call_id is not None:
                parent = context.parent_of(span)
            elif invoker := context.__dict__.get("_invoker"):
                context, call_id = invoker
                parent = context._trace.get(call_id) if context is not None else None
            else:
                return
            if parent is None:
                raise RuntimeError("Could not resolve an ancestor of the current call.")
            span = parent

    def parent_span(self) -> Span:
        """Get the span for the parent call."""
        parent_call_id = state.get_parent_call_id()
        parent_span = self._trace.get(parent_call_id)
        if not parent_span:
            raise RuntimeError(f"Could not resolve parent span for call ID {parent_call_id}")
        return parent_span

    def step_span(self, name: str, default: Any = _NO_DEFAULT) -> Span | Any:
        """Get the span for a neighbor step by name.

        Uses get_parent_call_id() to find sibling spans. This allows workflows to
        temporarily set parent_call_id before evaluating lambdas, enabling step_span
        to find the correct siblings without requiring a span for the current call.

        Args:
            name: The name of the step to find.
            default: Value to return if span not found. If not provided, raises SpanNotFound.

        Returns:
            The span for the requested step, or the default value if provided and not found.

        Raises:
            SpanNotFound: If the step's span doesn't exist and no default is provided.
        """
        parent_call_id = state.get_parent_call_id()
        # Last-wins: looping steps (while_) produce multiple spans with the same
        # path; callers (while_ conditions, downstream lambdas) want the latest.
        # Non-looping steps still produce exactly one span, so behavior is
        # unchanged. Trace insertion order is chronological, so scanning the
        # underlying dict in reverse finds the latest match first and keeps the
        # early exit (this is a hot path for param lambdas / conditions).
        suffix = "." + name
        for span in reversed(self._trace.data.values()):
            if span.parent_call_id == parent_call_id and span.path.endswith(suffix):
                return span

        if isinstance(default, _NoDefault):
            raise SpanNotFound(name)
        return default

    def emit(self, data: Any) -> None:
        """Broadcast a custom DELTA event on the current call's event stream.

        Fire-and-forget, ambient, out-of-band: the event is interleaved with
        the current call's processed handler events — on the parent event
        stream for a foreground call, or in the background log/transcript for
        a detached background child — always ordered before that call's
        OUTPUT. It never passes through the handler's collector, so unlike a
        generator ``yield`` it cannot alter the call's output or the persisted
        span. The per-call sink is created on first emit, not on every
        invocation (the no-emit path is a slot check). Plain handlers flush
        at completion; generator handlers drain at chunk boundaries.

        Works from any handler shape (plain sync/coroutine, sync/async
        generator) and from any thread the framework runs handlers on
        (``offload_blocking``, ``sync_to_async_gen``). Never raises and never
        blocks: when the current call cannot be resolved or no live stream
        exists, the event is logged and dropped.

        Args:
            data: JSON-serializable payload. Wrapped in a
                :class:`~timbal.types.events.delta.Custom` item
                (``item.type == "custom"``) whose ``id`` is the current call id.
        """
        from ..types.events.delta import Custom, DeltaEvent

        call_id = state.get_call_id()
        span = self._trace.get(call_id) if call_id else None
        if span is None:
            _get_logger().debug("emit() outside an active call; event dropped.", run_id=self.id)
            return
        event = DeltaEvent(
            run_id=self.id,
            parent_run_id=self.parent_id,
            path=span.path,
            call_id=span.call_id,
            parent_call_id=span.parent_call_id,
            item=Custom(id=span.call_id, data=data),
        )
        # 1. This span already has a live sink — use it even if t1 is set.
        #    Background spawn finalizes the launching span, then rebinds
        #    ``_emit_sink`` to a forwarding sink; those emits must not drop.
        # 2. Still in-flight, no sink yet — create on THIS span. Do not walk
        #    parents here: a parent that already emitted would steal the
        #    child's first emit (ids would be the child's, drain would not).
        # 3. Finished, no live sink — walk parents (stale call id / hooks).
        sink = span._emit_sink
        if sink is not None and not sink.closed:
            sink.put(event)
            return
        if span.t1 is None:
            sink = self._ensure_emit_sink(span)
            if sink is not None:
                sink.put(event)
                return
        parent_id = span.parent_call_id
        while parent_id:
            parent = self._trace.get(parent_id)
            if parent is None:
                break
            sink = parent._emit_sink
            if sink is not None and not sink.closed:
                sink.put(event)
                return
            parent_id = parent.parent_call_id
        _get_logger().debug("emit() found no live event stream; event dropped.", run_id=self.id, path=event.path)

    def _ensure_emit_sink(self, span: Any) -> Any:
        """INTERNAL: attach a buffered sink to ``span`` if it does not have a live one."""
        sink = span._emit_sink
        if sink is not None and not sink.closed:
            return sink
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return None
            self._loop = loop
        sink = _EmitSink(loop)
        span._emit_sink = sink
        return sink

    def on_end(self, hook: Callable[[], Any]) -> bool:
        """Call ``hook()`` (sync, or returning an awaitable, which is awaited) once the run's root has ended, after
        its end was saved or the save failed. Background children may still be running then.

        False, and the hook is not kept, once the root has ended: it would never run. Safe from any thread of the
        run: a hook it accepts is one the run's end takes (``_take_end_hooks``, under the same lock).
        """
        with _END_HOOKS_LOCK:
            # Absent until a hook is added (see _HOOKS_CLOSED): created in one step, as the run's end closes it.
            hooks = self.__dict__.setdefault("_end_hooks", [])
            if hooks is _HOOKS_CLOSED:
                return False
            hooks.append(hook)
            return True

    def _take_end_hooks(self) -> list[Callable[[], Any]] | None:
        """The hooks to run at the root's end, registration closed in the same step (``()`` from then on: on_end
        refuses new hooks). Every finished root calls it, hooks or not: one added later would never run."""
        with _END_HOOKS_LOCK:
            hooks = self.__dict__.get("_end_hooks")
            self.__dict__["_end_hooks"] = _HOOKS_CLOSED
        return hooks or None

    async def _run_end_hooks(
        self, call_id: str | None = None, timeout: float | None = None, hooks: list[Callable[[], Any]] | None = None
    ) -> None:
        """Run the end hooks (``on_end``) in this run's own context, ``call_id`` being its root call's, whichever
        task ends it: a stream another task closes runs this in that task. That task's context is put back after.
        ``timeout``: how long the run waits for them (what is left of its root's timeout), None for no bound.
        ``hooks``: those ``_take_end_hooks`` took (taken here when not given)."""
        from . import _call_id, _parent_call_id, _run_context_var

        tokens = (_run_context_var.set(self), _call_id.set(call_id), _parent_call_id.set(None))
        try:
            await self._call_end_hooks(timeout, hooks)
        finally:
            _parent_call_id.reset(tokens[2])
            _call_id.reset(tokens[1])
            _run_context_var.reset(tokens[0])

    async def _call_end_hooks(self, timeout: float | None = None, hooks: list[Callable[[], Any]] | None = None) -> None:
        if hooks is None:
            hooks = self._take_end_hooks()
        waits = []
        for hook in hooks or ():
            try:
                result = hook()
            except (Exception, asyncio.CancelledError):
                # A sync call cannot be cut: a CancelledError here is the hook's own (a cancelled future's result).
                _get_logger().exception("run_end_hook_failed", run_id=self.id)
                continue
            if inspect.isawaitable(result):
                waits.append(result)
        if not waits:
            return
        # Every hook is called before any is waited for, and the wait never cuts them: a cut while waiting (the
        # run cancelled as it ends), or ``timeout`` passing (the run's deadline), ends the wait, never a hook's work,
        # and no hook is left uncalled. wait(), not wait_for() nor a bare await, which would cancel them.
        # Each in a task first: gather hashes what it is given, and an awaitable a hook returns need not be hashable.
        waiting = asyncio.gather(*(asyncio.ensure_future(_awaited(w)) for w in waits), return_exceptions=True)
        waiting.add_done_callback(self._log_end_hook_failures)
        await asyncio.wait({waiting}, timeout=timeout)

    def _log_end_hook_failures(self, waiting: "asyncio.Future[list[Any]]") -> None:
        if waiting.cancelled():
            return
        for result in waiting.result():
            if isinstance(result, BaseException):
                _get_logger().error("run_end_hook_failed", run_id=self.id, error=repr(result))

    def update_usage(self, key: str, value: int) -> None:
        """Update usage statistics for the current call and all parent calls.

        This method propagates usage statistics up the call stack, ensuring
        that parent components can track cumulative usage from their children.
        Commonly used for tracking token usage, API calls, or other metrics.

        Note: This method is safe under asyncio concurrency because it contains
        no await points — the entire read-modify-write is atomic with respect
        to the event loop. Do not add await points inside this method.

        Args:
            key: The usage metric key (e.g., 'tokens', 'api_calls')
            value: The value to add to the current usage for this key
        """
        ambient = call_id = state.get_call_id() or self._trace._root_call_id
        # Update usage for all parents in the call stack
        spans = self._trace.data
        while call_id:
            span = spans.get(call_id)
            if span is None:
                # Only the ambient id may be another context's (a handler that swapped this context in is still
                # inside its own call): the usage is this run's all the same, recorded from its root. Any other
                # miss is a broken trace.
                assert call_id is ambient, f"RunContext.update_usage: Call ID {call_id} not found in trace."
                ambient = None
                call_id = self._trace._root_call_id
                continue
            span.usage[key] = span.usage.get(key, 0) + value
            call_id = span.parent_call_id

    def resolve_cwd(self, path: str | None = None) -> Path:
        """Get the current working directory or resolve a path relative to it.

        This method handles:
        - Returning the base_path (CWD) when no path is provided
        - Environment variable expansion (e.g., $HOME)
        - User home directory expansion (e.g., ~)
        - Relative path resolution (relative to base_path/CWD if set)
        - Security validation (ensures path is within base_path/CWD if set)

        Args:
            path: Optional file path to resolve (can be relative or absolute).
                  If None, returns the current working directory (base_path).

        Returns:
            Resolved absolute Path object

        Raises:
            ValueError: If base_path is set and the resolved path is outside it
        """
        # If no path provided, return the CWD (base_path or current directory)
        if path is None:
            if self._base_path is not None:
                return self._base_path.resolve()
            else:
                return Path.cwd()

        # Expand environment variables and user home directory
        expanded_path = Path(os.path.expandvars(os.path.expanduser(path)))

        # Only enforce base_path restrictions if explicitly set
        if self._base_path is not None:
            base_path = self._base_path.resolve()

            # If path is relative, resolve it relative to base_path
            if not expanded_path.is_absolute():
                resolved_path = (base_path / expanded_path).resolve()
            else:
                resolved_path = expanded_path.resolve()

            # Security check: ensure resolved path is within base_path
            try:
                resolved_path.relative_to(base_path)
            except ValueError:
                raise ValueError(
                    f"Access denied: path '{path}' resolves to '{resolved_path}' "
                    f"which is outside the allowed base path '{base_path}'"
                ) from None

            return resolved_path
        else:
            # No base_path restriction - just resolve the path normally
            return expanded_path.resolve()
