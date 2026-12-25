import ast
import asyncio
import collections
import contextvars
import hashlib
import inspect
import json
import logging
import os
import threading
import time
import traceback
import unicodedata
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Coroutine
from functools import cached_property
from types import CodeType
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_validator,
    model_serializer,
)

from ..collectors import get_collector_registry
from ..errors import (
    ApprovalPolicyError,
    EarlyExit,
    GuardrailBlocked,
    InterruptError,
    PauseRequired,
    RunCancelled,
    RunTimeout,
    Suspend,
    WorkflowStepError,
)
from ..state import (
    set_call_id,
    set_parent_call_id,
)
from ..state.context import (  # noqa: F401  (_own_copy: chat_session imports it from here)
    _DETACHED_CALLS,
    _EmitSink,
    _note_abandoned_call,
    _own_copy,
)
from ..state.dependency_analyzer import RunContextDependencyAnalyzer
from ..state.tracing.providers import TRACING_UNSET
from ..state.tracing.span import Span
from ..types.approval import (
    APPROVAL_GRANTS_SESSION_KEY,
    ApprovalGrant,
    ApprovalPolicyDecision,
    Cancel,
)
from ..types.events import (
    ApprovalEvent,
    BaseEvent,
    Event,
    InteractionEvent,
    OutputEvent,
    StartEvent,
)
from ..types.events.delta import Custom, DeltaEvent, DeltaItem
from ..types.message import Message
from ..types.run_status import RunStatus
from ..utils import dump, invalidate_message_dump_caches, sync_to_async_gen
from ..utils.serialization import dump_trace, dump_workflow
from . import approval
from .approval import _approval_id_for as _approval_id_for
from .run_lifecycle import Invocation, inherit_answers
from .speculative_gate import _GATE as _SPECULATIVE_GATE
from .voice_context import recording_refused


def _get_logger():
    import structlog

    return structlog.get_logger("timbal.core.runnable")


_stdlib_events_logger = logging.getLogger("timbal.core.runnable")
# What a run event logs on a call whose caller refused to be recorded: which call, when and how much, not what was said.
_WORDLESS_EVENT_FIELDS = ("type", "run_id", "parent_run_id", "path", "call_id", "parent_call_id", "t0", "t1", "usage")


def _visited(node: Any) -> tuple[str, ...]:
    """The step dependencies one function or lambda node reads; none if it cannot be read."""
    try:
        analyzer = RunContextDependencyAnalyzer()
        analyzer.visit(node)
        return tuple(analyzer.dependencies)
    except Exception:  # noqa: BLE001 - as before: a callable whose source cannot be read reads no steps
        _get_logger().debug("Could not determine step dependencies for runtime callable.")
        return ()


# A file with no step dependencies anywhere in it.
_NO_DEPENDENCIES: tuple[dict, dict] = ({}, {})

# Whether `st_ctime_ns` is the time of the file's last change. It is on POSIX;
# on Windows it is the time the file was created.
_CTIME_IS_CHANGE_TIME = os.name != "nt"

_FileDependencies = tuple[dict[str, tuple[tuple[int, tuple[str, ...]], ...]], dict[int, tuple[str, ...]]]

# What each version of a source file reads, by path and version (`_version_of`):
# at most `_FILE_CACHE_SIZE` of them, the least recently used going first.
_FILE_DEPENDENCIES: collections.OrderedDict[tuple[str, tuple[Any, ...]], _FileDependencies] = collections.OrderedDict()
_FILE_CACHE_SIZE = 256
_FILE_CACHE_LOCK = threading.Lock()


def _version_of(stat: os.stat_result, data: bytes | None) -> tuple[Any, ...]:
    """What tells one version of a file from another: the file it is (device and
    inode, the file index on Windows: a path a release switch points at another
    file), its size and mtime, and what shows a rewrite that keeps those: on
    POSIX its change time, which moves on any rewrite; on Windows, which keeps
    no change time, a digest of its text (`data`, the bytes read)."""
    version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if _CTIME_IS_CHANGE_TIME:
        return (*version, stat.st_ctime_ns)
    return (*version, hashlib.blake2b(data or b"", digest_size=16).digest())


def _cached_file(key: tuple[str, tuple[Any, ...]]) -> _FileDependencies | None:
    with _FILE_CACHE_LOCK:
        found = _FILE_DEPENDENCIES.get(key)
        if found is not None:
            _FILE_DEPENDENCIES.move_to_end(key)
        return found


def _cache_file(key: tuple[str, tuple[Any, ...]], found: _FileDependencies) -> None:
    with _FILE_CACHE_LOCK:
        _FILE_DEPENDENCIES[key] = found
        _FILE_DEPENDENCIES.move_to_end(key)
        while len(_FILE_DEPENDENCIES) > _FILE_CACHE_SIZE:
            _FILE_DEPENDENCIES.popitem(last=False)


def _file_dependencies(path: str) -> tuple[_FileDependencies, bool]:
    """The step dependencies of every function in a source file, by name (with
    the line of each definition), and of every lambda, by line. Read once per
    version of the file: a module's tools are built one after another, and each
    would parse the whole file again. Only what was found is kept, since a big
    module's tree runs to tens of MB.

    Kept under the version of the file that was read: the one opened, unchanged
    from before the read to after it. Never under a version the path showed a
    moment earlier: a release switch between that look and the read would keep
    one release's steps under the other's key. On POSIX the version `stat`
    shows finds what was kept without opening the file; on Windows the digest
    needs the text, so the file is read every time.

    Also whether the path showed that one file throughout (settled): what was
    read while it moved to another is not kept for the function either."""
    looked = None
    if _CTIME_IS_CHANGE_TIME:
        looked = _version_of(os.stat(path), None)
        found = _cached_file((path, looked))
        if found is not None:
            return found, True
    with open(path, "rb") as f:
        before = os.fstat(f.fileno())
        data = f.read()
        after = os.fstat(f.fileno())
    key = (path, _version_of(before, data))
    unchanged = _version_of(after, data) == key[1]
    found = _cached_file(key)
    if found is None:
        found = _read_dependencies(data)
        if unchanged:
            _cache_file(key, found)
    return found, unchanged and looked in (None, key[1])


def _read_dependencies(data: bytes) -> _FileDependencies:
    """What a source file's functions and lambdas read, from its bytes.

    The analyzer finds a dependency only at a `.step_span(...)` call, so a file
    whose text never names `step_span` has none and is not parsed. Its text is
    read as Python reads identifiers (NFKC), which folds look-alikes into ASCII."""
    # As `open(path, encoding="utf-8")` reads it: universal newlines.
    source = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    names = source if source.isascii() else unicodedata.normalize("NFKC", source)
    if "step_span" not in names:
        return _NO_DEPENDENCIES
    tree = ast.parse(source)
    functions: dict[str, list[tuple[int, tuple[str, ...]]]] = {}
    lambdas: dict[int, tuple[str, ...]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            functions.setdefault(node.name, []).append((node.lineno, _visited(node)))
        elif isinstance(node, ast.Lambda) and node.lineno not in lambdas:
            lambdas[node.lineno] = _visited(node)
    return {name: tuple(found) for name, found in functions.items()}, lambdas


# A function's step dependencies, by its code object and name: the closures one
# `def` makes (a tool built for each request) share that object, so each
# definition is looked up once. Keyed by the object's identity, never by
# equality: two code objects compare equal when two files hold the same body at
# the same line, and their defaults or decorators, which are not in the code,
# may read different steps. A wrapper (`__wrapped__`) is not kept: which
# definition its lookup lands on depends on the function it wraps, which its
# code does not say. An entry goes with its code object.
class _CodeEntry(weakref.ref):
    """A code object's entry: a weak reference to it, its id (`slot`) and what
    its functions were found to read, by name (`kept`)."""

    __slots__ = ("kept", "slot")

    def __init__(self, code: CodeType, callback: Callable[[Any], None] | None = None) -> None:
        super().__init__(code, callback)
        self.slot = id(code)
        self.kept: dict[str, tuple[str, ...]] = {}


def _forget(entry: _CodeEntry) -> None:
    # Only this code object's entry: a new one may hold its id by now.
    if _STEP_DEPENDENCIES.get(entry.slot) is entry:
        del _STEP_DEPENDENCIES[entry.slot]


_STEP_DEPENDENCIES: dict[int, _CodeEntry] = {}


def _kept_dependencies(code: CodeType) -> dict[str, tuple[str, ...]] | None:
    entry = _STEP_DEPENDENCIES.get(id(code))
    return entry.kept if entry is not None and entry() is code else None


def _keep_dependencies(code: CodeType, name: str, dependencies: tuple[str, ...]) -> None:
    entry = _STEP_DEPENDENCIES.get(id(code))
    if entry is None or entry() is not code:
        entry = _STEP_DEPENDENCIES[id(code)] = _CodeEntry(code, _forget)
    entry.kept[name] = dependencies


def _step_dependencies(fn: Any) -> list[str]:
    """The sibling steps `fn` reads (`get_run_context().step_span(...)`), from its source."""
    code, name = getattr(fn, "__code__", None), getattr(fn, "__name__", None)
    kept = isinstance(code, CodeType) and isinstance(name, str) and not hasattr(fn, "__wrapped__")
    if kept:
        found = (_kept_dependencies(code) or {}).get(name)
        if found is not None:
            return list(found)
    try:
        source_file = inspect.getsourcefile(fn)
    except TypeError:
        source_file = None
    if not source_file or source_file == "<string>":
        return []
    try:
        (functions, lambdas), settled = _file_dependencies(source_file)
        candidates = functions.get(fn.__name__, ())
        if len(candidates) == 1:
            dependencies = candidates[0][1]
        elif len(candidates) > 1:
            # Narrow by source line range when multiple definitions share the same name.
            source_lines, start_line = inspect.getsourcelines(fn)
            dependencies = next(
                (found for line, found in candidates if start_line <= line <= start_line + len(source_lines)),
                candidates[0][1],
            )
        else:
            # Fallback for lambdas: match by first line number.
            dependencies = lambdas.get(fn.__code__.co_firstlineno, ())
    except Exception:
        _get_logger().debug("Could not determine step dependencies for runtime callable.")
        return []
    if kept and settled:
        _keep_dependencies(code, name, tuple(dependencies))
    return list(dependencies)


def _collector_output_on_interrupt(collector: Any) -> Any:
    """Best-effort partial output when the handler async generator stops abruptly.

    Core collectors' ``result()`` implementations are trivial and do not raise, but
    user-defined collectors may validate in ``result()`` and fail on incomplete
    streams.  We log failures and fall back to known private fields on bundled
    collectors (duck-typed to avoid import cycles).
    """
    raw: Any
    try:
        raw = collector.result()
    except Exception as e:
        _get_logger().warning(
            "collector_result_failed_on_interrupt",
            collector_type=type(collector).__name__,
            error=str(e),
            exc_info=True,
        )
        raw = getattr(collector, "_output_event", None)
        if raw is None:
            raw = getattr(collector, "_message", None)
    return raw.output if isinstance(raw, OutputEvent) else raw


_UNSET_SINK = object()


def _pause_status(event: ApprovalEvent | InteractionEvent) -> RunStatus:
    if isinstance(event, ApprovalEvent):
        return RunStatus(
            code="cancelled", reason="approval_required", message="Approval required before runnable execution."
        )
    return RunStatus(code="cancelled", reason="input_required", message="Input required to resume.")


def _record_error(span: Span, err: BaseException) -> None:
    # Commit the status before formatting user exceptions. Even str(err) can raise.
    span.status = RunStatus(code="error", reason=None, message=None)
    span.error = {"type": type(err).__name__, "message": str(err), "traceback": traceback.format_exc()}


async def _interrupt(span: Span, ctx: Any, err: BaseException, collector: Any) -> None:
    """Preserve partial output on close, timeout or cancellation. Set status before any cleanup await."""
    closing = isinstance(err, GeneratorExit)
    if closing:
        _note_abandoned_call(span.call_id, ctx)
        # A caller can stop at an approval or question before its child's output arrives.
        if span.status is None:
            span.status = RunStatus(code="cancelled", reason="interrupted", message="")
            if collector is not None:
                span.output = _collector_output_on_interrupt(collector)
                try:
                    span._output_dump = await dump(span.output)
                except Exception as exc:
                    _get_logger().warning("output_dump_failed_on_exit", error=str(exc))
    elif isinstance(err, RunTimeout):
        span.status = RunStatus(code="timeout", reason="timeout", message=str(err))
        span.error = {"type": "RunTimeout", "message": str(err), "timeout": err.timeout}
        _get_logger().warning(
            "Timed out", run_id=ctx.id, call_id=span.call_id, runnable_path=span.path, timeout=err.timeout
        )
        if collector is not None:
            span.output = _collector_output_on_interrupt(collector)
    else:
        span.status = RunStatus(code="cancelled", reason="interrupted", message=str(err))
        # If admission or input resolution was interrupted, keep the prompt for history recovery.
        if span._input_dump is None and span.input is not None:
            try:
                span._input_dump = await dump_trace(span.input)
            except Exception:
                span._input_dump = None
        if isinstance(err, InterruptError):
            _get_logger().warning(
                "Interrupted",
                run_id=ctx.id,
                call_id=span.call_id,
                type="timbal.InterruptError",
                from_call_id=err.call_id,
            )
            span.output = err.output
        else:
            _get_logger().warning("Interrupted", run_id=ctx.id, call_id=span.call_id, type="asyncio.CancelledError")
            if collector is None:
                return
            span.output = _collector_output_on_interrupt(collector)
        span._output_dump = await dump(span.output)
        return

    # An async for loop does not forward aclose to a nested iterator.
    if collector is not None:
        try:
            await collector.aclose()
        except Exception as exc:
            name = "collector_close_failed_on_exit" if closing else "collector_close_failed_on_timeout"
            _get_logger().warning(name, error=str(exc))
    if not closing:
        # A timed-out post hook may have edited a message before the normal cache invalidation.
        invalidate_message_dump_caches(span.output)
        span._output_dump = await dump(span.output)


async def _stop_call(span: Span, ctx: Any, err: BaseException, collector: Any) -> None:
    """Translate a control signal or handler failure to the trace's terminal state."""
    if isinstance(err, (GeneratorExit, RunTimeout, asyncio.CancelledError, InterruptError)):
        await _interrupt(span, ctx, err, collector)
    elif isinstance(err, RunCancelled):
        span.status = RunStatus(code="cancelled", reason=err.reason, message=err.message)
        span.output = {"status": err.reason, "reason": err.message}
        span._output_dump = await dump(span.output)
    elif isinstance(err, EarlyExit):
        reason = "early_exit" if err.propagate else "early_exit_local"
        span.status = RunStatus(code="cancelled", reason=reason, message=err.message)
        span.output = span._output_dump = None
    elif isinstance(err, GuardrailBlocked):
        span.status = RunStatus(code="blocked", reason=f"guardrail:{err.rail}:{err.stage}", message=err.reason)
        span.output = err.output
        span._output_dump = await dump(span.output)
    elif isinstance(err, PauseRequired):
        event = err.output_event
        span.status, span.output = event.status, event.output
        span._output_dump = event._output_dump if hasattr(event, "_output_dump") else await dump(span.output)
    elif isinstance(err, ApprovalPolicyError):
        original = err.original
        span.status = RunStatus(code="error", reason="approval_policy_error", message=str(original))
        span.error = {
            "type": type(original).__name__,
            "message": str(original),
            "traceback": "".join(traceback.format_exception(original)),
            "runnable_path": err.runnable_path,
        }
    elif isinstance(err, WorkflowStepError):
        step = err.step_error
        span.status = RunStatus(code="error", reason="step_failed", message=step.get("message") if step else str(err))
        if step is None:
            step = {
                "type": type(err).__name__,
                "message": str(err),
                "traceback": traceback.format_exc(),
                "step_name": err.step_name,
            }
        span.error = step
    elif isinstance(err, (KeyboardInterrupt, SystemExit)):
        span.status = RunStatus(code="cancelled", reason="interrupted", message="")
    else:
        _record_error(span, err)


async def _relay_until(agen: Any, deadline: float, path: str, timeout: float) -> AsyncGenerator[Any, None]:
    """Relay ``agen`` until the loop clock passes ``deadline``, then close it and raise ``RunTimeout``.

    The deadline wraps each ``__anext__`` only, never a ``yield``: a timeout held
    across a yield would cancel whatever the consumer is awaiting instead.
    Nested runnables absorb the cancellation and may still hand back their
    ``interrupted`` events. Those are relayed, but ``agen`` is then closed
    rather than resumed: leaving the timeout un-cancels the task, so the
    handler would otherwise carry on as if nothing happened.
    """
    loop = asyncio.get_running_loop()
    while True:
        if loop.time() >= deadline:
            await agen.aclose()
            raise RunTimeout(path, timeout)
        cm = asyncio.timeout_at(deadline)
        try:
            async with cm:
                item = await agen.__anext__()
        except StopAsyncIteration:
            if cm.expired():
                raise RunTimeout(path, timeout) from None
            return
        except Exception as exc:
            if cm.expired():
                raise RunTimeout(path, timeout) from exc
            raise
        yield item
        if cm.expired():
            await agen.aclose()
            raise RunTimeout(path, timeout)


async def _await_until(awaitable: Coroutine[Any, Any, Any], deadline: float, path: str, timeout: float) -> Any:
    """Await ``awaitable`` under ``deadline``; ``RunTimeout`` once it has passed.

    Checked on exit too: a nested runnable absorbs the cancellation and returns
    its interrupted output normally, which must not read as success.
    """
    loop = asyncio.get_running_loop()
    if loop.time() >= deadline:
        # Do not start the next stage after a previous hook used the budget.
        # The coroutine was constructed by the caller but has not been awaited.
        awaitable.close()
        raise RunTimeout(path, timeout)
    cm = asyncio.timeout_at(deadline)
    try:
        async with cm:
            result = await awaitable
    except Exception as exc:
        if cm.expired():
            raise RunTimeout(path, timeout) from exc
        raise
    if cm.expired() or loop.time() >= deadline:
        raise RunTimeout(path, timeout)
    return result


_TimbalCollector = None
"""Lazily imported TimbalCollector class — avoids importing collectors at module load."""


_BLOCKING_HANDLER_WARN_MS = float(os.getenv("TIMBAL_BLOCKING_WARN_MS", "100"))
"""Sync handlers running inline for longer than this (ms) get a one-time
warning suggesting offload_blocking=True / an async handler. Set to 0 to warn
on any sync handler; raise it (or set very high) to silence."""


# ElevenLabs Agents tool interruption modes. Set on a Tool, or on an Agent or
# Workflow passed in ``tools``. ``allow`` leaves caller barge-in unchanged.
InterruptionMode = Literal["allow", "disable_during_tool", "disable_during_tool_and_turn"]

ApprovalPolicy = bool | Callable[..., bool | ApprovalPolicyDecision | dict[str, Any]]
ApprovalPrompt = str | Callable[..., str | None] | None
ApprovalUi = dict[str, Any] | BaseModel | Callable[..., dict[str, Any] | BaseModel | None] | None


def _normalize_resume_values(raw: Any) -> dict[str, Any]:
    """Normalize caller-provided resume values keyed by id.

    The id is an approval_id (for an approval gate) or a suspension_id (for a
    ``suspend()`` call). Values are arbitrary: the approval gate normalizes its
    value to an ``ApprovalResolution`` lazily (see ``_coerce_approval_resolution``),
    while ``suspend()`` returns the value verbatim.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("resume must be a mapping of id to a resume value.")
    # A cancel may arrive as a Cancel instance or, over HTTP/JSON, as the tagged
    # dict {"type": "timbal.cancel", ...}. Normalize the wire form to a Cancel so
    # both the approval gate and suspend() see a real instance.
    normalized: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(v, Cancel) and Cancel.matches(v):
            v = Cancel.model_validate(v)
        normalized[str(k)] = v
    return normalized


ATTENDED_TRIGGER_KINDS = ("user_message", "resume")
"""Root ``metadata.trigger`` kinds an approval reviewer reads as a person's turn (``ApprovalRequest.attended``;
no trigger at all counts too). What an application starts (a wake, a routine) must not use them."""


class Runnable(ABC, BaseModel):
    """Abstract base class for all runnable components in the Timbal framework.

    A Runnable represents an executable unit that can process inputs and produce outputs
    through an async generator interface. Runnables can be nested to form complex
    execution graphs and support various execution patterns (sync, async, generators).

    Key features:
    - Parameter validation using Pydantic models
    - Schema generation for LLM tool calling (OpenAI/Anthropic formats)
    - Event streaming with collection support for real-time processing
    - Comprehensive execution tracing and monitoring
    - Flexible parameter filtering and transformation
    - Runtime hooks (pre_hook/post_hook) for cross-cutting concerns
    - Context-aware execution with state management
    - Support for sync/async handlers with automatic context propagation
    - Nested execution patterns for complex workflows
    - Automatic error handling and recovery
    - Integration with collectors system for output processing
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    name: str
    """The unique identifier for this runnable component."""
    description: str | None = None
    """Optional description of what this runnable does, used in LLM tool schemas."""
    metadata: dict[str, Any] = {}
    """Optional metadata for this runnable."""
    requires_approval: ApprovalPolicy = False
    """Whether this runnable invocation requires approval before handler execution.

    A callable receives the validated runnable input and may return a bool, dict,
    or ApprovalPolicyDecision.
    """
    approval_prompt: ApprovalPrompt = None
    """Optional approval prompt, or a callable that receives the validated runnable input."""
    approval_description: str | None = None
    """Optional approval description shown in ApprovalEvent."""
    approval_kind: str | None = None
    """Optional renderer discriminator for a rich approval card. Surfaced on
    ``ApprovalEvent.kind`` so the frontend can dispatch ``(kind, ui)`` to a
    component, exactly like it does ``(kind, payload)`` for interactions."""
    approval_ui: ApprovalUi = None
    """Optional structured approval card data. A dict or pydantic ``BaseModel``,
    or a callable receiving the (redacted) validated input by name and returning
    one. Pydantic models are dumped to JSON. The result is surfaced on
    ``ApprovalEvent.ui`` for the frontend to render. Presentation only — the
    handler still receives the unredacted input on resume."""
    approval_redactor: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    """Optional callable to redact sensitive fields before they reach any
    public approval surface (``ApprovalEvent.input``, persisted ``span.input``,
    ``span.metadata['approval']['input']``, exporters).

    Receives a copy of the validated input dict and must return a dict.
    The handler still runs with the unredacted validated input on resume.
    Takes precedence over ``approval_redact_keys`` when both are set.
    A redactor that raises or returns a non-dict falls back to a placeholder
    so the secret never leaks — see :meth:`_redact_validated_input`.
    """
    approval_redact_keys: list[str] | None = None
    """Ergonomic shortcut for ``approval_redactor``: each listed key in the
    validated input is replaced with ``"***"`` on the public approval
    surfaces. The handler still receives the unredacted input."""
    approval_grant_key: str | Callable[..., str | None] | None = None
    """What a ``scope="session"`` approval ("yes, don't ask again") is remembered
    under, or a callable over the validated input returning it. ``None`` means
    "this tool": this runnable's path, followed, inside an agent, for a tool set's
    tool or one of the agent's own, by ``@`` and a digest of whose tool it is
    (``_grant_key_for``). Set one per subcommand on a tool that multiplexes them.
    A key set here is used as given. A policy callable's
    ``ApprovalPolicyDecision.grant_key`` takes precedence."""
    approval_grantable: bool = True
    """Whether a human may remember an approval of this runnable for the rest of
    the session. ``False`` for decisions that must be taken every time."""
    defer_until_eot: bool = False
    """Mark a tool that must not run before a voice turn is confirmed.

    Deepgram's ``defer_until_eot`` name, for work that cannot be undone (book,
    charge, send, hang up). While speculative generation is on, every tool
    call waits for that confirmation, flagged or not: the handler, its
    ``pre_hook``, the approval gate, argument guardrails, and default-parameter
    callables do not start, and a discarded attempt cancels the wait. The flag
    records the intent (MCP sets it on tools annotated destructive). It does
    not by itself hold or release a call. With speculative generation off
    there is no gate, and a turn only starts after EndOfTurn, so tool timing
    is unchanged.
    """

    schema_params_mode: Literal["all", "required"] = "all"
    """Parameter inclusion mode: 'all' includes all params, 'required' only required ones."""
    schema_include_params: list[str] | None = None
    """Specific parameter names to include in the schema (additive to schema_params_mode)."""
    schema_exclude_params: list[str] | None = None
    """Specific parameter names to exclude from the schema."""

    default_params: dict[str, Any] = {}
    """Runtime default parameter injection.
    These parameters are added to the handler's parameters when the handler is called."""

    pre_hook: Callable[[], Any] | None = None
    """Pre-execution hook: parameterless callable; use get_run_context() for state.

    Runs after input resolution, Pydantic validation, and the approval gate,
    and only when the handler is about to run. Tool and workflow handlers
    receive the already-validated kwargs; mutating ``span.input`` updates the
    span record and is visible to later readers (an agent's
    ``resolve_memory``, a system-prompt callable, a post-hook) but does not
    change those kwargs. Defer expensive work until after approval by using
    this hook, the handler, or a nested Runnable.
    """
    post_hook: Callable[[], Any] | None = None
    """Post-execution hook for runtime processing. Must be a parameterless callable.
    Use get_run_context() to access execution state and output data.
    """

    guardrails: Any = Field(default=None, exclude=True)
    """Tool-local guardrails: rails that run only for this runnable's invocations, on top
    of any agent-level rails. Accepts the same values as ``Agent(guardrails=...)``
    (Guardrail instances, shorthand strings, callables). tool_args checks run after
    Pydantic validation and before the approval gate; an ``escalate`` verdict forces the
    approval gate."""

    timeout: float | None = None
    """Optional wall-clock seconds for one foreground call of this runnable (for an
    Agent, the whole turn: every LLM call and tool). Pre/post hooks share the
    same deadline with the handler. On expiry the handler is
    cancelled and closed, and the call ends with status ``timeout`` and a
    ``RunTimeout`` error, keeping any partial output. A parent agent sees that
    as an error tool result; a workflow step fails. ``None`` / non-positive = no
    deadline. Starts after input resolution and the approval gate, so a paused
    run does not spend it. Detached children use ``background_timeout`` instead.
    A sync handler running inline on the event loop cannot be interrupted."""

    background_mode: Literal["auto", "always", "never"] = "never"
    """Background execution mode"""

    background_timeout: float | None = None
    """Optional wall-clock seconds before a background child is cancelled as
    ``timed_out``. ``None`` / non-positive = no deadline. Only applies when the
    runnable actually detaches (``background_mode`` / ``run_in_background``)."""

    background_stall_timeout: float | None = None
    """Optional seconds without log events before a background child is
    cancelled as ``stalled``. Resets on every emitted event. Distinct from
    ``background_timeout`` (wall-clock). ``None`` / non-positive = disabled."""

    interruption_mode: InterruptionMode = "allow"
    """Whether a voice caller can barge in around this runnable when it is used as a tool.

    ``allow`` (default) interrupts at any time. ``disable_during_tool`` ignores
    barge-in only while it runs; the spoken reply after it can be interrupted.
    ``disable_during_tool_and_turn`` also plays that reply through, including the
    reply after an approval or ``ask_user`` pause. Speech during the protected
    window is still transcribed and opens the next turn. When several tools run
    together, the strictest mode applies to that batch. A mode on a tool inside
    a nested agent applies when that agent is the one on the call.
    """

    background_announce: Literal["when_idle", "silent", "interrupt"] | None = None
    """How this child's completion asks for the session's attention, overriding
    the channel's default: ``when_idle`` starts a turn once the channel is free,
    ``silent`` only reaches the next turn, ``interrupt`` cuts in where the
    channel can (voice; elsewhere it acts as ``when_idle``). ``None`` = default."""

    on_background_cancel: Callable[..., Any] | None = Field(default=None, exclude=True)
    """Optional hook fired when ``cancel_background_task`` cancels this child.
    Receives the ``BackgroundTask`` record (has ``task_id``, ``metadata`` with
    child ``run_id`` / ``cursor_agent_id`` once those events have arrived).
    Use this to stop external work the asyncio.Task cancel cannot reach."""

    offload_blocking: bool = False
    """If True, plain sync handlers run in the default thread pool so blocking
    code doesn't stall the event loop. Default False: sync handlers run inline
    on the event loop, which avoids a threadpool round-trip per call. Set this
    on tools whose sync handler blocks (network/disk I/O, heavy CPU) and that
    must not serialize concurrent runs — or better, make the handler async.
    Sync generator handlers always stream via the thread pool regardless of
    this flag."""

    tracing_provider: Any = Field(
        default=TRACING_UNSET,
        description=(
            "Tracing provider for runs started by this runnable. "
            "Unset (default) → auto-detect from env/config. "
            "None → disable tracing. "
            "A TracingProvider subclass → use that provider."
        ),
        exclude=True,
    )
    """Controls which tracing provider is used when this runnable creates a new RunContext.
    Only applies to the outermost runnable in a call chain — nested runnables inherit
    the RunContext (and provider) created by the outermost caller.
    """

    command: str | None = None
    """Optional command string that triggers automatic invocation of this runnable.

    When specified, this runnable will be automatically invoked when the command is received,
    bypassing LLM decision-making. This is particularly useful for Agents where you want
    direct command-based routing (e.g., '/help', '/search') without requiring the LLM to
    decide which tool to call.

    Note: This feature is primarily designed for Agent orchestrators and may not be
    applicable to all Runnable types.
    """

    # Workflow wiring. Declared as real (excluded-from-schema) fields rather than
    # relying on extra="allow" attributes: declared fields live in the instance
    # __dict__ and read ~8x faster than __pydantic_extra__ lookups, and these are
    # read on every step execution. Set by Workflow.step(); None outside workflows.
    previous_steps: Any = Field(default=None, exclude=True)
    """Names of steps this step waits for (set by Workflow.step)."""
    next_steps: Any = Field(default=None, exclude=True)
    """Names of steps that depend on this step (set by Workflow.step)."""
    previous_steps_kinds: Any = Field(default=None, exclude=True)
    """Per-source edge kinds ('ordering' | 'when' | 'while' | 'param') for introspection."""
    when: Any = Field(default=None, exclude=True)
    """Optional {'callable', 'is_coroutine', ...} guard evaluated before the step runs."""
    while_: Any = Field(default=None, exclude=True)
    """Optional loop config: {'count': N} or {'callable', 'is_coroutine', ...} (do-while)."""

    # NOTE — hot runtime attributes are plain instance attributes assigned in
    # model_post_init, NOT pydantic PrivateAttr declarations. PrivateAttr reads
    # route through BaseModel.__getattr__ (~20x slower than __dict__ lookup) and
    # these are read multiple times on every call:
    #   _path, _is_orchestrator, _is_coroutine, _is_gen, _is_async_gen,
    #   _dependencies, _default_fixed_params, _default_runtime_params,
    #   _pre_hook_is_coroutine, _pre_hook_dependencies,
    #   _post_hook_is_coroutine, _post_hook_dependencies,
    #   _log_events
    # Do not add class-level annotations for them — pydantic would turn any
    # annotated underscore name back into a (slow) private attribute.

    @classmethod
    def _inspect_callable(
        cls,
        fn: Any,
        allow_required_params: bool = False,
        allow_coroutine: bool = True,
        allow_gen: bool = False,
        allow_async_gen: bool = False,
    ) -> dict[str, Any]:
        """Inspect a runtime callable, return if the callable is a coroutine and its step dependencies."""
        if not callable(fn):
            raise ValueError(f"fn must be a callable, got {type(fn)}")

        is_coroutine = inspect.iscoroutinefunction(fn)
        if not allow_coroutine and is_coroutine:
            raise NotImplementedError("Coroutine functions are not supported for runtime callables yet.")
        is_gen = inspect.isgeneratorfunction(fn)
        if not allow_gen and is_gen:
            raise NotImplementedError("Generator functions are not supported for runtime callables yet.")
        is_async_gen = inspect.isasyncgenfunction(fn)
        if not allow_async_gen and is_async_gen:
            raise NotImplementedError("Async generator functions are not supported for runtime callables yet.")

        if not allow_required_params:
            sig = inspect.signature(fn)
            required_params = [
                name
                for name, param in sig.parameters.items()
                if param.default is param.empty and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
            ]
            if required_params:
                raise ValueError(f"Callable must not have any required parameters, got required: {required_params}")

        return {
            "is_coroutine": is_coroutine,
            "is_gen": is_gen,
            "is_async_gen": is_async_gen,
            "dependencies": _step_dependencies(fn),
        }

    @field_validator("pre_hook", "post_hook")
    @classmethod
    def _validate_hooks(cls, v: Any) -> Callable[[], Any] | None:
        """Validate a hook, raise ValueError if invalid.

        Inspection *results* (is_coroutine, dependencies) are stored per instance
        in model_post_init. They used to be written to ``cls`` here, which let two
        instances of the same class with different sync/async hooks clobber each
        other's flags.
        """
        if v is not None:
            cls._inspect_callable(v)
        return v

    def _hook_info(self, hook: Callable | None) -> tuple[bool | None, list[str]]:
        info = self._inspect_callable(hook) if hook is not None else {}
        return info.get("is_coroutine"), info.get("dependencies", [])

    def _prepare_default_params(self, default_params: dict[str, Any]) -> None:
        """Separates default_params into fixed (static) and runtime (callable) parameters."""
        if not isinstance(default_params, dict):
            raise ValueError("default_params must be a dictionary")
        for name, value in default_params.items():
            self.default_params[name] = value
            if callable(value):
                # Validate and store callable parameter
                self._default_runtime_params[name] = {"callable": value, **self._inspect_callable(value)}
            else:
                # Store static parameter
                self._default_fixed_params[name] = value

    def model_post_init(self, __context: Any) -> None:
        """Initialize the Runnable after Pydantic model creation."""
        # Plain instance attributes (see NOTE above the field declarations).
        self._dependencies: list[str] = []
        self._default_fixed_params: dict[str, Any] = {}
        self._default_runtime_params: dict[str, dict[str, Any]] = {}
        self._blocking_warned: bool = False
        # Guardrail wiring (see timbal.guardrails). _agent_guardrails is injected by the
        # owning Agent; _guardrails_exempt marks framework-internal runnables (the LLM
        # wrapper, read_offloaded) whose inputs are framework-owned.
        self._agent_guardrails: Any = None
        self._guardrails_exempt: bool = False
        self._own_guardrail_runner: Any = None
        self._combined_guardrail_runner: Any = None
        self._combined_agent_runner: Any = None
        self._pre_hook_is_coroutine, self._pre_hook_dependencies = self._hook_info(self.pre_hook)
        self._post_hook_is_coroutine, self._post_hook_dependencies = self._hook_info(self.post_hook)

        log_events = os.getenv("TIMBAL_LOG_EVENTS", "START,OUTPUT").split(",")
        self._log_events = set(event.strip() for event in log_events)
        self._prepare_default_params(self.default_params)
        # Allow users to override the type in metadata if desired. Else, use the class name.
        if "type" not in self.metadata:
            self.metadata["type"] = self.__class__.__name__

    @staticmethod
    def _partial_schema(annotation: Any) -> dict[str, Any]:
        """Build a JSON schema for a type annotation, marking non-serialisable
        variants (e.g. Callable) instead of failing entirely.
        """
        import typing

        args = typing.get_args(annotation)
        if not args:
            return {}

        seen: set[str] = set()
        variants: list[dict[str, Any]] = []
        for arg in args:
            if arg is type(None):
                if "null" not in seen:
                    seen.add("null")
                    variants.append({"type": "null"})
                continue
            try:
                schema = TypeAdapter(arg).json_schema()
                schema.pop("title", None)
                variants.append(schema)
            except Exception:
                if "callable" not in seen:
                    seen.add("callable")
                    variants.append({"type": "callable"})

        if len(variants) == 1:
            return variants[0]
        return {"anyOf": variants}

    @staticmethod
    def _coerce_to_json_safe(value: Any) -> Any:
        """Coerce a config value into something json.dumps can serialise.

        Pydantic models are dumped, lists/tuples/sets/dicts are recursed,
        primitives pass through, everything else falls back to ``str(value)``
        (or a ``"<ClassName>"`` placeholder if even that fails).
        """
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(k): Runnable._coerce_to_json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [Runnable._coerce_to_json_safe(v) for v in value]
        if hasattr(value, "model_name"):
            chain = value.model_name
            if isinstance(chain, str):
                return chain
        try:
            return str(value)
        except Exception:
            return f"<{type(value).__name__}>"

    def _annotate_config(
        self,
        values: dict[str, Any],
        required: set[str] | None = None,
    ) -> dict[str, Any]:
        """Annotate config values with their JSON schema from Pydantic model fields.

        For each key in *values*, generates the full JSON schema from the
        field's ``FieldInfo`` (type + default + validators + description)
        using ``TypeAdapter`` and merges it with the current value. For union
        types with non-serialisable variants (e.g. ``str | Callable | None``),
        serialisable variants get their JSON schema and non-serialisable ones
        are marked with ``{"_type": "callable"}``.

        Fields listed in *required* are marked ``"required": True`` and their
        ``None`` variant is stripped from ``anyOf`` unions so the schema
        advertises only the concrete type.
        """
        import typing
        from typing import Annotated

        from ..platform.integrations import Integration

        required = required or set()
        model_fields = self.__class__.model_fields

        result: dict[str, Any] = {}
        for key, value in values.items():
            field_info = model_fields.get(key)
            field_schema: dict[str, Any] = {}
            if field_info is not None and field_info.annotation is not None:
                try:
                    field_schema = TypeAdapter(Annotated[field_info.annotation, field_info]).json_schema()
                    field_schema.pop("title", None)
                except Exception:
                    pass

                # TypeAdapter silently drops non-serialisable union variants
                # (e.g. Callable). Use _partial_schema to get the full picture.
                union_args = typing.get_args(field_info.annotation)
                if union_args:
                    full = self._partial_schema(field_info.annotation)
                    full_variants = full.get("anyOf", [full] if full else [])
                    schema_variants = field_schema.get("anyOf", [field_schema] if field_schema else [])
                    if len(full_variants) > len(schema_variants):
                        # Preserve FieldInfo metadata (default, description, etc.)
                        # from the TypeAdapter result, but use the full anyOf.
                        field_schema["anyOf"] = full_variants

            # For required fields, unwrap the anyOf to just the concrete type.
            if key in required and "anyOf" in field_schema:
                non_null = [v for v in field_schema["anyOf"] if v != {"type": "null"}]
                if len(non_null) == 1:
                    field_schema.pop("anyOf")
                    field_schema.pop("default", None)
                    field_schema.update(non_null[0])

            if isinstance(value, Integration):
                field_schema["value"] = str(value)
            else:
                field_schema["value"] = self._coerce_to_json_safe(value)
            result[key] = field_schema
        return result

    def get_config(self) -> dict[str, Any]:
        """Return the configurable parameters for this runnable.

        Each field is a dict with JSON schema properties (type, anyOf, etc.)
        plus a ``value`` key holding the current value. Override in subclasses
        to expose additional construction-time settings.
        """
        return self._annotate_config(
            {"name": self.name, "description": self.description, "interruption_mode": self.interruption_mode}
        )

    @abstractmethod
    def nest(self, parent_path: str) -> None:
        """Set the nested path for this runnable within a parent context.

        This method is called when a runnable is nested inside another runnable
        (e.g., tools within an agent) to establish the hierarchical path.

        Args:
            parent_path: The path of the parent runnable
        """
        pass

    # NOTE: Pydantic's `@computed_field` and functool's `@cached_property` interfere
    # with the abstract method's ability to force an implementation at instantiation time
    # @computed_field
    # @cached_property
    @abstractmethod
    def params_model(self) -> BaseModel:
        """Return the Pydantic model defining the input parameters for this runnable.

        This model is used for:
        - Input validation when the runnable is called
        - Schema generation for LLM tool calling
        - Parameter filtering based on schema_params_mode, schema_include_params, schema_exclude_params

        Returns:
            A Pydantic BaseModel class defining the expected input parameters
        """
        pass

    @computed_field
    @cached_property
    def params_model_schema(self) -> dict[str, Any]:
        """Get the JSON schema for the params model.

        Returns:
            The JSON schema representation of the params_model
        """
        return self.params_model.model_json_schema()

    # NOTE: Pydantic's `@computed_field` and functool's `@cached_property` interfere
    # with the abstract method's ability to force an implementation at instantiation time
    # @computed_field
    # @cached_property
    @abstractmethod
    def return_model(self) -> Any:
        """Return the type/model defining the expected output of this runnable.

        This is used for:
        - Type checking and validation
        - Schema generation for documentation
        - LLM integration where output types matter

        Returns:
            A type, Pydantic model, or other type annotation representing the output
        """
        pass

    @computed_field
    @cached_property
    def return_model_schema(self) -> dict[str, Any]:
        """Get the JSON schema for the return model.

        Returns:
            The JSON schema representation of the return_model
        """
        return TypeAdapter(self.return_model).json_schema()

    @cached_property
    def _formatted_params_schema(self) -> dict[str, Any]:
        """Cached implementation of format_params_model_schema().

        Computed once per instance; depends on schema_params_mode,
        schema_include_params, schema_exclude_params, and background_mode —
        all of which are fixed at construction time.
        """
        schema = self.params_model_schema
        required = schema.get("required", [])
        fields = schema["properties"]
        selected = set(required if self.schema_params_mode == "required" else fields)
        selected.update(self.schema_include_params or ())
        selected.difference_update(self.schema_exclude_params or ())

        # Keep schema order and expose message envelopes as ordinary agent prompts.
        properties = {}
        for name, spec in fields.items():
            if name in selected:
                if spec.get("title") == "TimbalMessage":
                    spec = {"type": "string", "description": "The input message to the agent."}
                properties[name] = spec
        if self.background_mode != "never":
            properties["run_in_background"] = {
                "type": "boolean",
                "default": self.background_mode == "always",
                "description": "Run in the background",
            }
        return {**schema, "properties": properties, "required": [name for name in required if name in selected]}

    def format_params_model_schema(self) -> dict[str, Any]:
        """Format the parameter schema based on filtering rules.

        Applies the schema_params_mode, schema_include_params, and schema_exclude_params settings
        to filter which parameters are included in the final schema.

        Returns:
            A filtered JSON schema containing only the selected parameters
        """
        return self._formatted_params_schema

    @computed_field
    @cached_property
    def openai_chat_completions_schema(self) -> dict[str, Any]:
        """Tool schema in OpenAI Chat Completions format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or "",
                "parameters": self._formatted_params_schema,
            },
        }

    @computed_field
    @cached_property
    def openai_responses_schema(self) -> dict[str, Any]:
        """Tool schema in OpenAI Responses API format."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description or "",
            "parameters": self._formatted_params_schema,
        }

    @computed_field
    @cached_property
    def anthropic_schema(self) -> dict[str, Any]:
        """Tool schema in Anthropic format."""
        return {
            "name": self.name,
            "description": self.description or "",
            "input_schema": self._formatted_params_schema,
        }

    @model_serializer
    def serialize(self) -> dict[str, Any]:
        """We use the simpler anthropic schema for serialization."""
        return self.anthropic_schema

    def get_background_task(self, task_id: str) -> dict[str, Any]:
        """Peek a summary of a session-scoped background task. Does not drain.

        Acks a pending completion notice when the child is already terminal so
        the next turn does not re-announce a status the model just fetched.
        """
        from ..state.background import get_background_task as _get

        return _get(task_id, ack_completion=True)

    def list_background_tasks(self) -> list[dict[str, Any]]:
        """List background tasks for the current session.

        Acks completion notices for any terminal children returned.
        """
        from ..state.background import list_background_tasks as _list

        return _list(ack_completion=True)

    def cancel_background_task(self, task_id: str) -> dict[str, Any]:
        """Cancel a running background task in the current session."""
        from ..state.background import cancel_background_task as _cancel

        return _cancel(task_id)

    def message_background_task(self, task_id: str, message: str) -> dict[str, Any]:
        """Send a running background agent a message it reads after its current step."""
        from ..state.background import message_background_task as _message

        return _message(task_id, message, source="parent")

    @property
    def _takes_task_messages(self) -> bool:
        """Whether this runnable, detached as a background task, reads messages sent to it (agents do)."""
        return False

    def read_background_transcript(self, task_id: str, after: int = 0) -> dict[str, Any]:
        """Raw events for a background task from cursor ``after``."""
        from ..state.background import read_background_transcript as _read

        return _read(task_id, after=after)

    async def wait_for_background(
        self,
        task_id: str,
        *,
        timeout: float | None = None,
        after: int | None = None,
    ) -> dict[str, Any]:
        """Block until a session background child is terminal or new events arrive."""
        from ..state.background import wait_for_background as _wait

        return await _wait(task_id, timeout=timeout, after=after)

    async def _execute_runtime_callable(self, fn: Callable[..., Any], is_coroutine: bool) -> Any:
        """Execute a runtime callable handling async context automatically.

        Sync callables run inline on the event loop. These are param/`when`
        lambdas and hooks — documented as cheap accessors over the run context
        (e.g. ``step_span()``) — so a threadpool round-trip per evaluation is
        pure overhead. Running inline also lets them see the live context vars
        (the workflow sets ``parent_call_id`` right before evaluating them)
        without a context copy.
        """
        if is_coroutine:
            return await fn()
        return fn()

    async def _execute_approval_callable(self, fn: Callable[..., Any], validated_input: dict[str, Any]) -> Any:
        """Execute an approval policy callable with matching validated input parameters."""
        sig = inspect.signature(fn)
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
            kwargs = validated_input
        else:
            kwargs = {name: validated_input[name] for name in sig.parameters if name in validated_input}

        if inspect.iscoroutinefunction(fn):
            return await fn(**kwargs)

        return await asyncio.to_thread(fn, **kwargs)

    async def _resolve_approval_decision(self, validated_input: dict[str, Any]) -> ApprovalPolicyDecision:
        """Normalize approval configuration for this invocation.

        Wraps **all** policy resolution errors — callable exceptions, invalid
        return types, malformed dicts that fail pydantic validation, prompt
        callable exceptions — in :class:`ApprovalPolicyError` so the gate
        surfaces a dedicated ``approval_policy_error`` reason rather than a
        generic handler error. The wrapping spans the whole function so any
        future code added here inherits the same contract.
        """
        try:
            policy = self.requires_approval
            raw = await self._execute_approval_callable(policy, validated_input) if callable(policy) else policy
            if isinstance(raw, bool):
                required, decision = raw, None
            elif isinstance(raw, (ApprovalPolicyDecision, dict)):
                decision = ApprovalPolicyDecision.model_validate(raw)
                required = decision.required
            else:
                raise TypeError(
                    "requires_approval must be a bool or callable returning bool, dict, or ApprovalPolicyDecision; "
                    f"got {type(raw).__name__}."
                )

            prompt = decision.prompt if decision is not None else None
            ui = decision.ui if decision is not None else None
            key = decision.grant_key if decision is not None else None
            if required:
                if prompt is None:
                    prompt = self.approval_prompt
                    if callable(prompt):
                        prompt = await self._execute_approval_callable(prompt, validated_input)
                if ui is None:
                    ui = self.approval_ui
                    if callable(ui) and not isinstance(ui, BaseModel):
                        ui = await self._execute_approval_callable(ui, self._redact_validated_input(validated_input))
                if key is None:
                    key = self.approval_grant_key
                    if callable(key):
                        key = await self._execute_approval_callable(key, validated_input)

            return ApprovalPolicyDecision(
                required=required,
                prompt=prompt,
                description=(decision and decision.description) or self.approval_description,
                kind=(decision and decision.kind) or self.approval_kind,
                ui=ui.model_dump(mode="json") if isinstance(ui, BaseModel) else ui,
                grant_key=key,
                grantable=(decision is None or decision.grantable) and self.approval_grantable,
                metadata=decision.metadata if decision is not None else {},
            )
        except ApprovalPolicyError:
            raise
        except Exception as exc:
            raise ApprovalPolicyError(self._path, exc) from exc

    def _redact_validated_input(self, validated_input: dict[str, Any]) -> dict[str, Any]:
        """Apply ``approval_redactor`` / ``approval_redact_keys`` to produce
        the public-facing input snapshot.

        The original ``validated_input`` is never mutated. The returned dict
        is what flows into :class:`ApprovalEvent`, ``span.input`` (when the
        gate fires), and ``span.metadata['approval']['input']``. The handler
        on resume keeps receiving the unredacted validated input.

        Defensive: a redactor that raises or returns a non-dict is treated
        as a config bug — we log and fall back to a placeholder so the
        secret never reaches a public surface.
        """
        if self.approval_redactor is None and not self.approval_redact_keys:
            return dict(validated_input)

        if self.approval_redactor is not None:
            try:
                redacted = self.approval_redactor(dict(validated_input))
            except Exception as exc:
                _get_logger().warning(
                    "approval_redactor raised; falling back to placeholder so the secret does not leak.",
                    runnable_path=self._path,
                    error=repr(exc),
                )
                return {"_approval_redaction_error": True}
            if not isinstance(redacted, dict):
                _get_logger().warning(
                    "approval_redactor must return a dict; falling back to placeholder.",
                    runnable_path=self._path,
                    returned_type=type(redacted).__name__,
                )
                return {"_approval_redaction_error": True}
            return redacted

        redacted = dict(validated_input)
        for key in self.approval_redact_keys or ():
            if key in redacted:
                redacted[key] = "***"
        return redacted

    async def _resolve_input_params(self, input: dict[str, Any] | None = None) -> dict[str, Any]:
        """Merge fixed defaults, runtime defaults (lambdas), and input. Input takes priority."""
        if not self._default_runtime_params:
            return {**self._default_fixed_params, **(input or {})}
        input = input or {}
        resolved = dict(self._default_fixed_params)

        # Resolve runtime params (lambdas), skipping any already in input
        pending = {
            name: self._execute_runtime_callable(info["callable"], info["is_coroutine"])
            for name, info in self._default_runtime_params.items()
            if name not in input
        }
        if pending:
            results = await asyncio.gather(*pending.values())
            resolved.update(zip(pending.keys(), results, strict=True))

        # Input takes priority over defaults
        resolved.update(input)
        return resolved

    async def _execute_simple(self, validated_input: dict[str, Any]) -> Any:
        """Execute a non-streaming (plain sync or coroutine) handler and return its output.

        Fast path used by __call__ for handlers that cannot yield events — skips
        the async-generator/tuple protocol of :meth:`_execute_handler` entirely.
        Subclasses may override to add fallback behavior (see Tool's proxy path).
        """
        if self._is_coroutine:
            return await self.handler(**validated_input)
        if self.offload_blocking:
            return await asyncio.to_thread(self.handler, **validated_input)
        # Sync handlers run inline on the event loop: while one runs, every
        # other coroutine on this worker waits. Cheap handlers benefit (no
        # threadpool hop); blocking ones degrade concurrent request latency,
        # so flag them once with an actionable warning.
        t0 = time.perf_counter()
        try:
            return self.handler(**validated_input)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            if elapsed_ms >= _BLOCKING_HANDLER_WARN_MS and not self._blocking_warned:
                self._blocking_warned = True
                _get_logger().warning(
                    "Sync handler blocked the event loop; concurrent runs stall while it executes. "
                    "Make the handler async, or set offload_blocking=True to run it in a thread.",
                    runnable_path=self._path,
                    handler_elapsed_ms=round(elapsed_ms, 1),
                    threshold_ms=_BLOCKING_HANDLER_WARN_MS,
                )

    def _publish_stream_item(self, item: Any, run_context: Any, span: Any, event_queue: Any) -> Event:
        # Nested events have already been logged but still belong in the background transcript.
        if isinstance(item, BaseEvent):
            event = item
        else:
            event = DeltaEvent(
                run_id=run_context.id,
                parent_run_id=run_context.parent_id,
                path=span.path,
                call_id=span.call_id,
                parent_call_id=span.parent_call_id,
                item=item if isinstance(item, DeltaItem) else Custom(id=span.call_id, data=item),
            )
            self._log_event(event)
        if event_queue:
            event_queue.put_nowait(event)
        return event

    async def _execute_handler(
        self, validated_input: dict[str, Any], run_context: Any, span: Any, event_queue: Any | None = None
    ) -> AsyncGenerator[tuple[Event | None, Any, Any], None]:
        """Relay chunks, exposing the collector before the first event for interruption and handoff."""
        if not self._is_gen and not self._is_async_gen:
            yield None, await self._execute_simple(validated_input), None
            return
        start = time.perf_counter()
        if self._is_gen:
            loop, ctx = asyncio.get_running_loop(), contextvars.copy_context()
            source = sync_to_async_gen(self.handler(**validated_input), loop, ctx)
        else:
            source = self.handler(**validated_input)
        try:
            first = await source.__anext__()
        except StopAsyncIteration:
            # Empty workflows and generators have no collector or result.
            yield None, None, None
            return
        factory = get_collector_registry().get_collector_type(first)
        if not factory:
            yield None, None, None
            return
        collector = factory(async_gen=source, start=start)
        if event_queue is not None and hasattr(event_queue, "_handler_aclose"):
            event_queue._handler_aclose = collector.aclose
        yield None, None, collector

        # A provider can produce several items from the chunk used to choose the collector.
        first_item = collector.process(first)
        pop = getattr(collector, "pop_pending_stream_item", None)
        if callable(pop):
            pending = [first_item] if first_item is not None else []
            while (item := pop()) is not None:
                pending.append(item)
            for item in pending:
                yield self._publish_stream_item(item, run_context, span, event_queue), None, collector
        elif first_item is not None:
            yield self._publish_stream_item(first_item, run_context, span, event_queue), None, collector
        async for item in collector:
            yield self._publish_stream_item(item, run_context, span, event_queue), None, collector
        yield None, collector.result(), collector

    def _record_default_usage(self) -> None:
        """Tools opt into per-request billing on successful completion."""

    def _set_agent_guardrails(self, runner: Any) -> None:
        """Inject the owning agent's guardrail runner (called at tool registration)."""
        self._agent_guardrails = runner
        self._combined_guardrail_runner = None
        self._combined_agent_runner = None

    def _resolve_guardrail_runner(self, agent_runner: Any = None) -> Any:
        """The effective runner for this runnable: agent-level rails + tool-local rails.

        Returns None when nothing applies (the fast path). Combined runners are cached
        per injected agent runner.
        """
        if self._guardrails_exempt:
            return None
        if agent_runner is None:
            agent_runner = self._agent_guardrails
        # An orchestrator's `guardrails` config describes the four edges of ITS run
        # (input/output/tool stages handled by its own loop) — it must not double as
        # tool-local rails gating the orchestrator's own invocation. Only rails injected
        # by a parent agent apply to an orchestrator used as a tool.
        own = None if self._is_orchestrator else (self.guardrails or None)
        if agent_runner is None and own is None:
            return None
        from ..guardrails.presets import build_guardrail_runner, coerce_rail, default_safety

        if agent_runner is None:
            if self._own_guardrail_runner is None:
                self._own_guardrail_runner = build_guardrail_runner(own)
            return self._own_guardrail_runner
        if self._combined_guardrail_runner is None or self._combined_agent_runner is not agent_runner:
            # "default" must mean the same thing here as in the standalone path above —
            # build_guardrail_runner expands it, so the merge path has to as well.
            if isinstance(own, str) and own.strip().lower() == "default":
                own_rails = default_safety()
            elif isinstance(own, list | tuple):
                own_rails = [coerce_rail(r) for r in own]
            else:
                own_rails = [coerce_rail(own)] if own else []
            self._combined_guardrail_runner = agent_runner.merged_with(own_rails)
            self._combined_agent_runner = agent_runner
        return self._combined_guardrail_runner

    async def _apply_tool_args_guardrails(
        self,
        guardrail_runner: Any,
        validated_input: dict[str, Any],
        span: Any,
        run_context: Any,
    ) -> tuple[dict[str, Any], list[Any], "ApprovalPolicyDecision | None", bool]:
        """Run tool_args rails on the validated input.

        Returns ``(validated_input, guardrail_events, forced_approval, blocked)``:

        - replace verdicts rewrite the args (re-validated through the params model);
        - an ``escalate`` verdict returns a forced ApprovalPolicyDecision so the caller
          routes into the existing human-approval gate;
        - ``blocked=True`` means the span was stamped ``blocked`` and the caller must
          return without executing the handler.
        """
        from ..guardrails.apply import build_guardrail_events, record_guardrails_metadata
        from ..guardrails.types import GuardrailContext, GuardrailStage

        args_text = json.dumps(validated_input, sort_keys=True, default=str)
        ctx = GuardrailContext(
            stage=GuardrailStage.TOOL_ARGS,
            tool_name=self.name,
            tool_args=validated_input,
            payload=validated_input,
        )
        outcome = await guardrail_runner.run_stage(GuardrailStage.TOOL_ARGS, args_text, ctx)
        record_guardrails_metadata(span, outcome.triggered, run_context=run_context)
        events = build_guardrail_events(outcome.triggered, run_context=run_context, span=span)

        if outcome.replaced:
            new_args: dict[str, Any] | None = outcome.replacement_args
            if new_args is None and outcome.text != args_text:
                # A scrub rewrote the JSON projection of the args — parse it back.
                # Redaction placeholders live inside string values, so the JSON shape
                # survives; anything unparseable fails open with the original args.
                try:
                    parsed = json.loads(outcome.text)
                    if isinstance(parsed, dict):
                        new_args = parsed
                except (json.JSONDecodeError, ValueError):
                    _get_logger().warning(
                        "Guardrail replacement broke the tool-args JSON; keeping original args.",
                        runnable_path=self._path,
                    )
            if new_args is not None:
                validated_input = dict(iter(self.params_model.model_validate(new_args)))

        verdict, rail = outcome.verdict, outcome.rail
        if verdict is None:
            return validated_input, events, None, False

        if verdict.action == "escalate":
            prompt = verdict.approval_prompt or (
                f"Guardrail '{rail.name}' flagged this call to '{self.name}'"
                + (f": {verdict.reason}" if verdict.reason else ".")
            )
            forced = ApprovalPolicyDecision(
                required=True,
                prompt=prompt,
                description=verdict.reason,
                kind="guardrail_escalation",
                # (A runnable whose approvals cannot be remembered keeps that when a guardrail asks for one.)
                grantable=self.approval_grantable,
                metadata={"guardrail": rail.name},
            )
            return validated_input, events, forced, False

        # block (and retry, which has no meaning before execution): stamp the span so
        # the agent feeds a "[Blocked by guardrail]" tool result back to the LLM.
        span.status = RunStatus(
            code="blocked",
            reason=f"guardrail:{rail.name}:tool_args",
            message=verdict.reason or f"Tool call blocked by guardrail '{rail.name}'.",
        )
        span.output = None
        span._output_dump = None
        return validated_input, events, None, True

    _apply_approval_gate = approval.apply_approval_gate

    async def _review_gate(
        self,
        approval_decision: ApprovalPolicyDecision,
        redacted_input: Any,
        span: Any,
        run_context: Any,
        *,
        hidden: bool = False,
    ) -> Any:
        """The verdict of the nearest calling agent's ``approval_reviewer`` on this gate, or None (no reviewer, or
        one that does not review this kind of approval)."""
        from ..types.message import Message

        caller = run_context.parent_of(span)
        while caller is not None and getattr(caller.runnable, "_approval_reviewer", None) is None:
            caller = run_context.parent_of(caller)
        if caller is None:
            return None
        reviewer = caller.runnable._approval_reviewer
        if not reviewer.reviews(approval_decision.kind):
            return None
        from .approval_reviewer import ApprovalRequest, said_by_the_user

        # Evidence is what the person said, to the agent the person talks to: the root agent of the run a person
        # (or a channel) started. Every agent below it got its prompt from a model or from code: a subagent,
        # an agent under a workflow step, and an agent some call's code started as a run of its own (inside a
        # tool or step body, where it is its run's root). Followed up the call chain, across those runs.
        outermost, top_context, top_span = caller, run_context, caller
        while True:
            above = top_context.parent_of(top_span)
            if above is None:
                invoker = top_context.__dict__.get("_invoker")
                if invoker is None:
                    break
                invoking_context, invoking_call_id = invoker
                above = invoking_context._trace.get(invoking_call_id) if invoking_context is not None else None
                if above is None:
                    outermost = None  # the call that started this run cannot be found: nobody to cite
                    break
                top_context = invoking_context
            top_span = above
            if isinstance(top_span.memory, list):
                outermost = top_span

        def said(span: Any) -> list[str]:
            memory = span.memory if isinstance(span.memory, list) else []
            return [
                text
                for message in memory
                if isinstance(message, Message)
                and said_by_the_user(message)
                and (text := message.collect_text().strip())
            ]

        # The request the person-facing agent is acting on may itself be one a running call posted to its
        # session (``ChatSession.send`` from a tool): its latest message that is not the runtime's.
        posted_by_code = None
        if outermost is not None:
            for message in reversed(outermost.memory if isinstance(outermost.memory, list) else []):
                if (
                    isinstance(message, Message)
                    and message.role == "user"
                    and (message.metadata or {}).get("source") is None
                ):
                    if (message.metadata or {}).get("sent_by"):
                        posted_by_code = message.collect_text().strip() or None
                    break

        if outermost is not None and outermost is top_span:
            # ``top_span`` is the root of the run nothing else started: an agent there talks to the person.
            user_messages = said(outermost)
            delegated_by = caller if outermost is not caller else None
        else:
            # Under a workflow step, a tool, or a chain that cannot be followed: a request, not the user's words.
            user_messages = []
            delegated_by = caller
        # Who started the turn is on the root of that same run; a chain that cannot be followed shows nobody,
        # and neither does a turn opened by a message a call's code posted.
        trigger = (top_span.metadata or {}).get("trigger") if outermost is not None else None
        attended = (
            outermost is not None
            and posted_by_code is None
            and (not isinstance(trigger, dict) or trigger.get("kind") in ATTENDED_TRIGGER_KINDS)
        )
        user_messages = user_messages[-reviewer.context_messages :] if reviewer.context_messages else []
        delegation = posted_by_code
        if delegated_by is not None:
            asked = said(delegated_by)
            delegation = asked[-1] if asked else delegation
        request = ApprovalRequest(
            tool=self.name,
            arguments=redacted_input,
            description=getattr(self, "description", None),
            prompt=approval_decision.prompt,
            kind=approval_decision.kind,
            ui=approval_decision.ui,
            user_messages=user_messages,
            attended=attended,
            trigger=trigger if isinstance(trigger, dict) else None,
            delegation=delegation,
            hidden_arguments=hidden,
        )
        return await reviewer.decide(request)

    @staticmethod
    async def _find_approval_grant(run_context: Any, grant_key: str) -> ApprovalGrant | None:
        """The live session grant for ``grant_key``, if any.

        Grants live in the run's session data, which every tracing provider already
        carries across ``parent_id`` (root span ``session``), so a "don't ask again"
        survives process restarts wherever the trace itself does. An expired or
        malformed entry is treated as absent — the gate then asks.
        """
        try:
            session = await run_context.get_session()
        except Exception as exc:
            _get_logger().warning(
                "Could not load session data for approval grants; asking.",
                grant_key=grant_key,
                error=repr(exc),
            )
            return None
        grants = session.get(APPROVAL_GRANTS_SESSION_KEY)
        if not isinstance(grants, dict) or grant_key not in grants:
            return None
        try:
            grant = ApprovalGrant.model_validate(grants[grant_key])
        except Exception:
            return None
        return None if grant.is_expired() else grant

    @staticmethod
    async def _store_approval_grant(run_context: Any, grant: ApprovalGrant) -> None:
        """Extend this branch alone. The parent and siblings may still read the old grant map."""
        session = await run_context.get_session()
        grants = session.get(APPROVAL_GRANTS_SESSION_KEY)
        updated = dict(grants) if isinstance(grants, dict) else {}
        updated[grant.key] = grant.model_dump(mode="json")
        session[APPROVAL_GRANTS_SESSION_KEY] = updated

    async def _finalize_suspend(self, suspend_signal: Suspend, span: Any, run_context: Any) -> InteractionEvent:
        """Record a ``suspend()`` pause on the span and build its InteractionEvent.

        The same durable resume rails as approvals (parent_id + tracing
        provider) re-fire the handler with the supplied value on resume.
        """
        key = suspend_signal.suspension_id
        body = {"kind": suspend_signal.kind, "payload": suspend_signal.payload}
        span.status = RunStatus(code="cancelled", reason="input_required", message="Input required to resume.")
        span.output = {"suspension_id": key, "status": "input_required", **body}
        span._output_dump = await dump(span.output)
        body["response_schema"] = suspend_signal.response_schema
        body["tool_call_id"] = span.metadata.get("tool_call_id")
        origin = await run_context._question_origin_for_pause(key)
        span.metadata["suspension"] = {"id": key, **body}
        if origin is not None:
            span.metadata["suspension"]["pending_since"] = origin
        run_context.update_usage("suspends:required", 1)
        return InteractionEvent(interaction_id=key, **approval.card_fields(self, run_context, span), **body)

    def _spawn_background_task(
        self, input: dict, run_context: Any, span: Span, *, params=None, events=None, collector=None
    ) -> tuple[dict[str, Any], asyncio.Future[None], Any]:
        """Start a handler or take over its live stream. Only a handoff waits for a foreground snapshot.

        A new task owns its output but the foreground call owns its placeholder status. A continuation
        owns the original span, including its final status, post-hook edits and durable final save.
        """
        from ..state import background

        continuing = events is not None
        if not continuing and not run_context.parent_span():
            raise ValueError("Parent span not found. Cannot run in background.")

        store = background.ensure_background_store(run_context)
        depth = background.get_background_depth()
        ready = asyncio.get_running_loop().create_future()

        async def run() -> Any:
            token = background.set_background_depth(depth + 1)
            run_context._live_background += 1
            sink = output = task_token = None
            try:
                # The record must exist before even an eager task can emit. A handoff also waits
                # for the final foreground save, outside the stall watchdog but inside the timeout.
                await ready
                task_token = background.set_background_task_id(record.task_id)
                sink = span._emit_sink = _EmitSink(asyncio.get_running_loop(), forward=record.put_nowait)
                if continuing:
                    record.schedule_stall_watchdog()
                    stream = events
                else:
                    stream = self._execute_handler(params, run_context, span, record)
                async for event, result, _ in stream:
                    if continuing and event is not None:
                        record.ingest(event)
                    if result is not None:
                        output = result

                if continuing and isinstance(output, OutputEvent):
                    if output.status.code in {"cancelled", "error", "timeout"}:
                        span.status, span.error = output.status, output.error
                    output = output.output
                if not continuing:
                    span._output_dump = await dump(output)
                span.output = output
                if not continuing or span.status is None:
                    self._record_default_usage()

                set_parent_call_id(span.parent_call_id)
                set_call_id(span.call_id)
                if self.post_hook is not None:
                    await self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine)
                    if continuing:
                        invalidate_message_dump_caches(span.output)
                if continuing:
                    span._output_dump = await dump(span.output)
                    if span.status is None:
                        reason = output.stop_reason if isinstance(output, Message) else None
                        span.status = RunStatus(code="success", reason=reason, message=None)
                return output
            except asyncio.CancelledError:
                if continuing:
                    span.status = RunStatus(code="cancelled", reason="interrupted", message="")
                raise
            except Exception as err:
                if continuing:
                    _record_error(span, err)
                raise
            finally:
                if sink is not None:
                    sink.close()
                try:
                    if continuing:
                        span.t1 = int(time.time() * 1000)
                        run_context._live_background -= 1
                        await run_context._save_trace(barrier=True)
                finally:
                    if task_token is not None:
                        background.reset_background_task_id(task_token)
                    background.reset_background_depth(token)
                    if record is not None:
                        record.log.close()
                    if not continuing:
                        await run_context._end_background_work()

        # Reserve before creating the task so concurrent launches cannot exceed the session cap.
        store.begin_spawn(depth)
        task = record = None
        try:
            task = asyncio.create_task(run())
            _DETACHED_CALLS[span.call_id] = run_context
            task.add_done_callback(lambda _, call_id=span.call_id: _DETACHED_CALLS.pop(call_id, None))
            record = background.register_background_task_on(
                store,
                reserved=True,
                name=self.name,
                input=input,
                task=task,
                on_cancel=self.on_background_cancel,
                timeout=self.background_timeout,
                stall_timeout=self.background_stall_timeout,
                announce=self.background_announce,
            )
            inherit_answers(run_context, span.path, record.task_id, task)
            record.steerable, record.call_id = self._takes_task_messages, span.call_id
            if continuing:

                async def close_stream() -> None:
                    await events.aclose()
                    if collector is not None:
                        await collector.aclose()

                record.clear_watchdogs()
                record.schedule_timeout()
                record._handler_aclose = close_stream
            else:
                ready.set_result(None)
        except BaseException:
            store.abort_spawn()
            if task is not None:
                task.cancel()
            raise
        return {"task_id": record.task_id, "status": "running"}, ready, record

    def __call__(self, **kwargs: Any) -> Any:
        """Execute the runnable, returning a TimbalCollector over its event stream.

        This is the public entry point. The collector is the API boundary: it
        supports ``async for`` iteration and ``.collect()``, and enriches the
        final OutputEvent with pending approvals/interactions. Framework
        internals (workflow steps, agent tools) iterate :meth:`_stream`
        directly, skipping the per-event collector layer.

        Args:
            **kwargs: Runtime parameters for the runnable execution.

        Returns:
            A TimbalCollector that yields Events and provides collect().

        Raises:
            ValidationError: If input parameters don't match the params_model
            Exception: Any exception raised during handler execution (captured in OutputEvent)
        """
        global _TimbalCollector
        if _TimbalCollector is None:
            from ..collectors.impl.timbal import TimbalCollector

            _TimbalCollector = TimbalCollector
        background_handoff = None
        if self.background_mode == "auto" or self._is_orchestrator:
            from ..state.background import BackgroundHandoff

            background_handoff = BackgroundHandoff()
        return _TimbalCollector(
            async_gen=self._stream(_background_handoff_control=background_handoff, **kwargs),
            background_handoff=background_handoff,
        )

    def _holds_for_unconfirmed_turn(self, parent_call_id: str | None) -> bool:
        """Whether this call waits until a speculative voice turn is confirmed.

        False for the root agent, the internal LLM tool, and any call with no
        speculative gate. See :func:`timbal.core.speculative_gate.holds_for_unconfirmed_turn`.
        """
        from .speculative_gate import holds_for_unconfirmed_turn

        return holds_for_unconfirmed_turn(self, parent_call_id)

    def _log_event(self, event: Event) -> None:
        # Avoid serializing the event when INFO is disabled.
        if event.type in self._log_events and _stdlib_events_logger.isEnabledFor(logging.INFO):
            fields = event.model_dump()
            if recording_refused():
                fields = {key: fields[key] for key in _WORDLESS_EVENT_FIELDS if key in fields}
            _get_logger().info(event.type, **fields)

    def _handoff(
        self, control, event, stream, raw, ctx, span, collector
    ) -> tuple[dict, asyncio.Future[None], Any] | None:
        if isinstance(event, (ApprovalEvent, InteractionEvent)):
            control.fail(RuntimeError("A runnable waiting for approval or input cannot move to the background."))
            return None
        try:
            return self._spawn_background_task(raw, ctx, span, events=stream, collector=collector)
        except Exception as exc:
            control.fail(exc)
            return None

    async def _stream(self, _background_handoff_control: Any = None, **kwargs: Any) -> AsyncGenerator[Event, None]:
        """Run one invocation. Keep the stream here so each chunk crosses only one foreground yield."""
        t0 = int(time.time() * 1000)
        background = self.background_mode == "always" or (
            self.background_mode == "auto" and kwargs.pop("run_in_background", False)
        )
        resume = _normalize_resume_values(kwargs.pop("resume")) if "resume" in kwargs else {}
        call = Invocation(self, kwargs.pop("parent_id", None))
        ctx = call.context
        span = Span(
            path=self._path,
            call_id=call.call_id,
            parent_call_id=call.parent_id,
            t0=t0,
            metadata=call.metadata(self),
            runnable=self,
            input=kwargs,
        )
        span._input_dump = span._output_dump = None
        collector = output = handoff = deadline = loop = None
        foreground_sink = _UNSET_SINK
        closed = False
        control = call.attach(span, resume, _background_handoff_control)
        try:
            event = StartEvent(
                run_id=ctx.id,
                parent_run_id=ctx.parent_id,
                path=span.path,
                call_id=span.call_id,
                parent_call_id=span.parent_call_id,
            )
            self._log_event(event)
            yield event
            call.reclaim()

            # A speculative tool must wait before defaults, guardrails, approvals and hooks.
            if _SPECULATIVE_GATE.get() is not None and self._holds_for_unconfirmed_turn(call.parent_id):
                from .speculative_gate import wait_for_turn_confirmation

                await wait_for_turn_confirmation()
                call.reclaim()
            if call.parent_id is None and (ctx._bg_store is not None or ctx.parent_id is not None):
                await call.admit()
            if ctx._session_data is None:
                await ctx.get_session()
                call.reclaim()

            # Preserve the arguments before validation and any approval override.
            raw = span.input = await self._resolve_input_params(kwargs)
            if raw and (
                self.previous_steps is not None or (call.parent_id is None and span.metadata.get("type") == "Workflow")
            ):
                span._input_dump = await dump_workflow(raw, span)
            else:
                span._input_dump = await dump_trace(raw)
            try:
                # Pydantic yields field pairs. Passing the model directly probes a possibly user-defined keys field.
                params = dict(iter(self.params_model.model_validate(raw)))
            except ValidationError:
                object.__setattr__(span, "_arguments_invalid", True)
                raise

            forced = None
            runner = self._resolve_guardrail_runner()
            if runner is not None:
                from ..guardrails.types import GuardrailStage

                if runner.has_stage(GuardrailStage.TOOL_ARGS):
                    params, events, forced, blocked = await self._apply_tool_args_guardrails(runner, params, span, ctx)
                    for event in events:
                        self._log_event(event)
                        yield event
                        call.reclaim()
                    if blocked:
                        return

            if self.requires_approval is not False or forced is not None:
                decision = (
                    await self._resolve_approval_decision(params) if self.requires_approval is not False else forced
                )
                if not decision.required and forced is not None:
                    decision = forced
                if decision.required:
                    proceed, event, params = await self._apply_approval_gate(decision, params, span, ctx)
                    if event is not None:
                        self._log_event(event)
                        yield event
                        call.reclaim()
                        if control is not None and control.target_call_id == span.call_id:
                            control.fail(RuntimeError("A runnable waiting for approval cannot move to the background."))
                    if not proceed:
                        return

            if span._reapproval is not None:
                raise ValueError(
                    "This paused call did not record its project endpoint or caller. The current tool does not "
                    "require approval, so the call was not run. Make a new call if it is still needed."
                )

            # One deadline from pre-hook through end hooks. A handoff transfers the raw iterator.
            timeout = self.timeout
            if not background and timeout is not None and timeout > 0:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout
            if self.pre_hook is not None:
                hook = self._execute_runtime_callable(self.pre_hook, self._pre_hook_is_coroutine)
                await (hook if deadline is None else _await_until(hook, deadline, self._path, timeout))
                set_parent_call_id(call.parent_id)
                set_call_id(call.call_id)

            if background:
                # The child can rebind the span's sink before we publish the placeholder.
                foreground_sink = span._emit_sink
                output, _, _ = self._spawn_background_task(raw, ctx, span, params=params)
            else:
                try:
                    if not self._is_async_gen and not self._is_gen:
                        work = self._execute_simple(params)
                        output = await (work if deadline is None else _await_until(work, deadline, self._path, timeout))
                    else:
                        stream = self._execute_handler(params, ctx, span)
                        relay = stream if deadline is None else _relay_until(stream, deadline, self._path, timeout)
                        async for event, result, current in relay:
                            if current is not None:
                                collector = current
                            sink = span._emit_sink
                            if sink is not None and sink.has_pending():
                                for emitted in sink.drain():
                                    self._log_event(emitted)
                                    yield emitted
                                    call.reclaim()
                            if event is not None:
                                # Stopping at a child's card must leave the parent resumable.
                                if span.status is None and isinstance(event, (ApprovalEvent, InteractionEvent)):
                                    span.status = _pause_status(event)
                                yield event
                                call.reclaim()
                                if control is not None and control.target_call_id == span.call_id:
                                    handoff = self._handoff(control, event, stream, raw, ctx, span, collector)
                                    if handoff is not None:
                                        return
                            if result is not None:
                                output = result
                except Suspend as signal:
                    event = await self._finalize_suspend(signal, span, ctx)
                else:
                    event = None
                if event is not None:
                    self._log_event(event)
                    yield event
                    call.reclaim()
                    return

            status = None
            if isinstance(output, OutputEvent):
                if output.status.code in {"cancelled", "error", "timeout"}:
                    status = output.status
                    if output.error is not None:
                        span.error = output.error
                output = output.output
            if status is None:
                reason = output.stop_reason if isinstance(output, Message) else None
                status = RunStatus(code="success", reason=reason, message=None)
            span.status, span.output = status, output
            if not background and status.code == "success":
                self._record_default_usage()

            set_parent_call_id(call.parent_id)
            set_call_id(call.call_id)
            if self.post_hook is not None and not background:
                hook = self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine)
                await (hook if deadline is None else _await_until(hook, deadline, self._path, timeout))
                invalidate_message_dump_caches(span.output)
            if self.previous_steps is not None and type(span.output) in (dict, list):
                span._output_dump = await dump_workflow(span.output, span, output=True)
            else:
                span._output_dump = await dump(span.output)
        except BaseException as err:
            closed = isinstance(err, GeneratorExit)
            await _stop_call(span, ctx, err, collector)
            if not isinstance(err, (Exception, asyncio.CancelledError)):
                raise
        finally:
            # Snapshot before finish wakes a continuation. Close before draining to exclude racing emits.
            sink = foreground_sink if foreground_sink is not _UNSET_SINK else span._emit_sink
            event = await call.finish(span, deadline, loop, control, handoff)
            if sink is not None:
                sink.close()
                if not closed:
                    for emitted in sink.drain():
                        self._log_event(emitted)
                        yield emitted
            self._log_event(event)
            if not closed:
                yield event


RunnableLike = Runnable | dict[str, Any] | Callable[..., Any]
"""Type alias for objects that can be used as tools for an agent or steps in a workflow."""
