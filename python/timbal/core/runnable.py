import ast
import asyncio
import collections
import contextlib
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
from types import CodeType, MappingProxyType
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
from uuid_extensions import uuid7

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
    _VOLATILE_PROVIDER_PREFIX,
    _answered_unbound,
    _call_bindings,
    get_call_id,
    get_parent_call_id,
    get_run_context,
    set_call_id,
    set_parent_call_id,
    set_run_context,
)
from ..state.context import (  # noqa: F401  (_own_copy: chat_session imports it from here)
    _DETACHED_CALLS,
    _HOOKS_CLOSED,
    _LIVE_CALLS,
    RunContext,
    _EmitSink,
    _left_behind,
    _note_abandoned_call,
    _own_copy,
    _running_call,
)
from ..state.dependency_analyzer import RunContextDependencyAnalyzer
from ..state.tracing.providers import TRACING_UNSET
from ..state.tracing.span import Span
from ..types.approval import (
    APPROVAL_GRANTS_SESSION_KEY,
    ApprovalGrant,
    ApprovalPolicyDecision,
    ApprovalResolution,
    Cancel,
    GrantKeyOrigin,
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
from .speculative_gate import _GATE as _SPECULATIVE_GATE
from .tool_policy import describe_tool_policy


def _get_logger():
    import structlog

    return structlog.get_logger("timbal.core.runnable")


_stdlib_events_logger = logging.getLogger("timbal.core.runnable")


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


def _events_logging_enabled() -> bool:
    """Cheap gate for per-event INFO logging.

    ``event.model_dump()`` is expensive and is evaluated eagerly as a call
    argument, so callers must check this BEFORE building the log kwargs.
    Timbal's structlog setup is stdlib-backed (see logs.setup_logging), so the
    stdlib effective level (which also respects ``logging.disable``) is
    authoritative.
    """
    return _stdlib_events_logger.isEnabledFor(logging.INFO)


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
        raw = None
        ev = getattr(collector, "_output_event", None)
        if ev is not None:
            raw = ev
        else:
            msg = getattr(collector, "_message", None)
            if msg is not None:
                raw = msg
    if isinstance(raw, OutputEvent):
        return raw.output
    return raw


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


def _left_of(deadline: float | None, loop: asyncio.AbstractEventLoop | None) -> float | None:
    """Seconds left before ``deadline``, a time of ``loop``'s clock (the loop that set it: a stream closed from another
    loop ends there, and that loop's clock may have another origin); 0 once it has passed; None for no deadline."""
    return None if deadline is None or loop is None else max(0.0, deadline - loop.time())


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


_Tool = None
_record_tool_requests = None


def _emit_default_tool_usage(runnable: Any) -> None:
    """On successful Tool completion, record ``{tool.name}:requests`` for billing defaults.

    Runs on every successful call — the imports are cached in module globals
    after the first invocation.
    """
    global _Tool, _record_tool_requests
    if _Tool is None:
        from ..state import _record_tool_requests as _record_fn
        from .tool import Tool

        _Tool = Tool
        _record_tool_requests = _record_fn

    if not isinstance(runnable, _Tool):
        return
    if not runnable.record_default_request_usage:
        return
    _record_tool_requests(runnable.name)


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


_current_task = asyncio.current_task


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


def _coerce_approval_resolution(value: Any) -> ApprovalResolution:
    """Coerce a resume value landing on an approval gate into an ``ApprovalResolution``.

    Accepts ``bool``, ``dict``, or ``ApprovalResolution``. Raises ``ValueError``
    for anything else so a misrouted resume value fails fast at the gate rather
    than silently approving/denying.
    """
    if isinstance(value, ApprovalResolution):
        return value
    if isinstance(value, bool):
        return ApprovalResolution(approved=value)
    if isinstance(value, dict):
        return ApprovalResolution.model_validate(value)
    raise ValueError(
        f"resume value for an approval gate must be a bool, dict, or ApprovalResolution; got {type(value).__name__}."
    )


def _approval_id_for(path: str, input_dump: Any, bound: dict[str, str] | None = None) -> str:
    """Compute a stable approval_id for an invocation.

    Hashes ``(path, validated_input)`` so the same decision resumes any retry
    of the same call. Treat the returned id as opaque: the derivation is an
    internal contract and may change across SDK versions, so do not persist
    ids beyond the lifetime of a single pending run.

    ``bound``: whose tools the call and the calls it runs in are (``state._call_bindings``: a tool set's provider,
    a tool of the agent's own), so the approval given for one tool set's ``lookup`` is not taken by another's at a
    resume, also one that has no run to check the call against (a caller's own history, no ``parent_id``). Left
    out for an application's own tools (none bound), whose ids are unchanged.
    """
    payload = {"path": path, "input": input_dump}
    if bound:
        payload["bound"] = bound
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _grant_key_for(path: str, bound: dict[str, str] | None = None) -> str:
    """What a session grant ("don't ask again") of a call is remembered under when the application named no key
    of its own (``ApprovalPolicyDecision.grant_key``, ``Runnable.approval_grant_key``): "this tool".

    An application's own tool (``bound`` None): its path, as before. A tool set's tool, or a tool of the agent's
    own (``bound``, :func:`state._call_bindings`, as in :func:`_approval_id_for`): its path, ``@``, and a digest
    of whose tools the call and the calls it runs in are. So a grant given for one tool set's ``lookup`` is not
    taken by another tool set's ``lookup`` (two MCP servers), nor by a tool of the agent's own under a name an
    application's tool had, in a later turn of the session (#398). A binding is the same in every process (a
    tool set's provider digest, a built-in's kind), so the grant holds wherever the later turns run. A tool set
    whose identity changes (a rotated credential in its headers) asks again once.
    """
    if not bound:
        return path
    return f"{path}@{hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()[:16]}"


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
                if param.default is inspect.Parameter.empty
                and param.kind != inspect.Parameter.VAR_POSITIONAL
                and param.kind != inspect.Parameter.VAR_KEYWORD
            ]
            if required_params:
                raise ValueError(f"Callable must not have any required parameters, got required: {required_params}")

        dependencies = _step_dependencies(fn)

        return {
            "is_coroutine": is_coroutine,
            "is_gen": is_gen,
            "is_async_gen": is_async_gen,
            "dependencies": dependencies,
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
        if v is None:
            return v
        cls._inspect_callable(v)
        return v

    def _prepare_default_params(self, default_params: dict[str, Any]) -> None:
        """Separates default_params into fixed (static) and runtime (callable) parameters."""
        if not isinstance(default_params, dict):
            raise ValueError("default_params must be a dictionary")
        for param_name, param_value in default_params.items():
            self.default_params[param_name] = param_value
            if callable(param_value):
                # Validate and store callable parameter
                inspect_result = self._inspect_callable(param_value)
                self._default_runtime_params[param_name] = {"callable": param_value, **inspect_result}
            else:
                # Store static parameter
                self._default_fixed_params[param_name] = param_value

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
        if self.pre_hook is not None:
            pre_hook_inspect = self._inspect_callable(self.pre_hook)
            self._pre_hook_is_coroutine: bool | None = pre_hook_inspect["is_coroutine"]
            self._pre_hook_dependencies: list[str] = pre_hook_inspect["dependencies"]
        else:
            self._pre_hook_is_coroutine = None
            self._pre_hook_dependencies = []
        if self.post_hook is not None:
            post_hook_inspect = self._inspect_callable(self.post_hook)
            self._post_hook_is_coroutine: bool | None = post_hook_inspect["is_coroutine"]
            self._post_hook_dependencies: list[str] = post_hook_inspect["dependencies"]
        else:
            self._post_hook_is_coroutine = None
            self._post_hook_dependencies = []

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
            chain = getattr(value, "model_name")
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
        params_model_schema = self.params_model.model_json_schema()
        return params_model_schema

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
        return_model_schema = TypeAdapter(self.return_model).json_schema()
        return return_model_schema

    @cached_property
    def _formatted_params_schema(self) -> dict[str, Any]:
        """Cached implementation of format_params_model_schema().

        Computed once per instance; depends on schema_params_mode,
        schema_include_params, schema_exclude_params, and background_mode —
        all of which are fixed at construction time.
        """
        selected_params = set()
        # Start with either all params or just required ones
        if self.schema_params_mode == "required":
            selected_params = set(self.params_model_schema.get("required", []))
        else:
            selected_params = set(self.params_model_schema["properties"].keys())

        # Add any explicitly included params
        if self.schema_include_params is not None:
            selected_params.update(self.schema_include_params)

        # Remove any explicitly excluded params
        if self.schema_exclude_params is not None:
            selected_params.difference_update(self.schema_exclude_params)

        # Filter properties to only include selected params
        properties = {}
        for k, v in self.params_model_schema["properties"].items():
            if k not in selected_params:
                continue
            # Simplify the structure of messages for LLM tool calling
            if v.get("title") == "TimbalMessage":
                properties[k] = {
                    "type": "string",
                    "description": "The input message to the agent.",
                }
            else:
                properties[k] = v

        # When background mode is auto, we'll expose this parameter to the LLM to let it decide
        if self.background_mode != "never":
            properties["run_in_background"] = {
                "type": "boolean",
                "default": True if self.background_mode == "always" else False,
                "description": "Run in the background",
            }

        # Strip excluded params from required
        required = [r for r in self.params_model_schema.get("required", []) if r in selected_params]

        return {
            **self.params_model_schema,
            "properties": properties,
            "required": required,
        }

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

        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()

        def fn_with_ctx():
            return ctx.run(fn, **kwargs)

        return await loop.run_in_executor(None, fn_with_ctx)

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
            raw_policy = self.requires_approval
            if callable(raw_policy):
                raw_decision = await self._execute_approval_callable(raw_policy, validated_input)
            else:
                raw_decision = raw_policy

            if isinstance(raw_decision, ApprovalPolicyDecision):
                decision = raw_decision
            elif isinstance(raw_decision, bool):
                decision = ApprovalPolicyDecision(required=raw_decision)
            elif isinstance(raw_decision, dict):
                decision = ApprovalPolicyDecision.model_validate(raw_decision)
            else:
                raise TypeError(
                    "requires_approval must be a bool or callable returning bool, dict, or ApprovalPolicyDecision; "
                    f"got {type(raw_decision).__name__}."
                )

            prompt = decision.prompt
            if decision.required and prompt is None and self.approval_prompt is not None:
                if callable(self.approval_prompt):
                    prompt = await self._execute_approval_callable(self.approval_prompt, validated_input)
                else:
                    prompt = self.approval_prompt

            # Resolve the structured card. Callables receive the *redacted* input
            # so a redactor/redact_keys config keeps secrets out of the card for
            # free; static dict/BaseModel values are used as-authored.
            ui = decision.ui
            if decision.required and ui is None and self.approval_ui is not None:
                if callable(self.approval_ui) and not isinstance(self.approval_ui, BaseModel):
                    redacted = self._redact_validated_input(validated_input)
                    ui = await self._execute_approval_callable(self.approval_ui, redacted)
                else:
                    ui = self.approval_ui
            if isinstance(ui, BaseModel):
                ui = ui.model_dump(mode="json")

            grant_key = decision.grant_key
            if decision.required and grant_key is None and self.approval_grant_key is not None:
                if callable(self.approval_grant_key):
                    grant_key = await self._execute_approval_callable(self.approval_grant_key, validated_input)
                else:
                    grant_key = self.approval_grant_key

            return ApprovalPolicyDecision(
                required=decision.required,
                prompt=prompt,
                description=decision.description or self.approval_description,
                kind=decision.kind or self.approval_kind,
                ui=ui,
                grant_key=grant_key,
                grantable=decision.grantable and self.approval_grantable,
                metadata=decision.metadata,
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
        input = input or {}
        resolved = dict(self._default_fixed_params)

        # Resolve runtime params (lambdas), skipping any already in input
        if self._default_runtime_params:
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
            loop = asyncio.get_running_loop()
            ctx = contextvars.copy_context()

            def handler_func():
                return ctx.run(self.handler, **validated_input)

            return await loop.run_in_executor(None, handler_func)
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

    async def _execute_handler(
        self, validated_input: dict[str, Any], run_context: Any, span: Any, event_queue: Any | None = None
    ) -> AsyncGenerator[tuple[Event | None, Any, Any], None]:
        """Execute the handler with optional event streaming.

        Yields tuples of (event, output, collector) where output is None until the final iteration.
        Collector is yielded so it can be accessed for partial results on interruption.
        """
        handler_start = time.perf_counter()
        async_gen = None
        output = None
        collector = None

        if self._is_gen:
            loop = asyncio.get_running_loop()
            ctx = contextvars.copy_context()
            gen = self.handler(**validated_input)
            async_gen = sync_to_async_gen(gen, loop, ctx)
        elif self._is_async_gen:
            async_gen = self.handler(**validated_input)
        else:
            output = await self._execute_simple(validated_input)

        if async_gen:
            output = None
            # Peek at first element to determine collector type.
            # An empty generator (e.g. a Workflow with zero steps) is valid: leave
            # output as None and skip collector setup. We must catch
            # StopAsyncIteration here because letting it escape the body of
            # this async generator becomes a RuntimeError per PEP 479/525.
            try:
                first_chunk = await async_gen.__anext__()
            except StopAsyncIteration:
                first_chunk = None
                async_gen = None
        if async_gen:
            collector_type = get_collector_registry().get_collector_type(first_chunk)
            if collector_type:
                collector = collector_type(async_gen=async_gen, start=handler_start)
                if event_queue is not None and hasattr(event_queue, "_handler_aclose"):
                    event_queue._handler_aclose = collector.aclose

                # Yield collector immediately so it's available for interruption handling
                yield (None, None, collector)

                def process_event(event):
                    # Already a BaseEvent: a nested runnable (or a handler that
                    # speaks Timbal events natively, e.g. a coding-harness
                    # sidecar) built and logged it, so it needs no wrapping. It
                    # still has to reach the sink — after detach the background
                    # event log is the *only* copy of a child's stream, and
                    # dropping these leaves the parent with an empty transcript
                    # and no child ids to cancel or resume by.
                    if isinstance(event, BaseEvent):
                        if event_queue:
                            event_queue.put_nowait(event)
                        return event
                    # Wrap non-delta events in a CustomItem
                    if not isinstance(event, DeltaItem):
                        # We use the runnable call id to aggregate events from the same call
                        event = Custom(id=span.call_id, data=event)
                    event = DeltaEvent(
                        run_id=run_context.id,
                        parent_run_id=run_context.parent_id,
                        path=span.path,
                        call_id=span.call_id,
                        parent_call_id=span.parent_call_id,
                        item=event,
                    )
                    if event.type in self._log_events and _events_logging_enabled():
                        _get_logger().info(event.type, **event.model_dump())
                    if event_queue:
                        event_queue.put_nowait(event)
                    return event

                # We need to manually process the first chunk, since we removed it from the generator.
                # Some collectors (e.g. ChatCompletionCollector) can emit multiple stream items
                # per source chunk — process() returns the first and queues the rest.
                first_event = collector.process(first_chunk)
                pending_events = [first_event] if first_event is not None else []
                pop_pending = getattr(collector, "pop_pending_stream_item", None)
                if callable(pop_pending):
                    while True:
                        pending_item = pop_pending()
                        if pending_item is None:
                            break
                        pending_events.append(pending_item)
                for raw_event in pending_events:
                    event = process_event(raw_event)
                    if event is not None:
                        yield (event, None, collector)
                # Process remaining events
                async for event in collector:
                    event = process_event(event)
                    if event is not None:
                        yield (event, None, collector)
                # Keep the final result
                output = collector.result()

        # Yield a final marker with the output and collector
        yield (None, output, collector)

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
                validated_input = dict(self.params_model.model_validate(new_args))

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

    async def _apply_approval_gate(
        self,
        approval_decision: ApprovalPolicyDecision,
        validated_input: dict[str, Any],
        span: Any,
        run_context: Any,
    ) -> tuple[bool, "ApprovalEvent | None", dict[str, Any]]:
        """Run the human-approval gate for one invocation.

        All span status/output/metadata mutations for the gate happen here.

        Returns ``(proceed, approval_event, validated_input)``:

        - ``proceed=False, event=None`` — the gate ended the run (claimed by
          another worker, cancelled, or denied); the caller just returns.
        - ``proceed=False, event=ApprovalEvent`` — the gate is pending; the
          caller yields the event and returns.
        - ``proceed=True`` — approved; ``validated_input`` may carry the
          human's edit-on-approve overrides.
        """
        # ``approval_id`` MUST be derived from the unredacted input
        # so the resume call (which carries the full input) lands
        # on the same id as the original gate.
        input_dump = await dump(validated_input)
        bound = _call_bindings(span, run_context._trace)
        approval_id = _approval_id_for(span.path, input_dump, bound)

        # Compute the redacted view once and use it for every
        # public surface. The unredacted ``validated_input`` is
        # still what the handler sees on resume.
        redacted_input = self._redact_validated_input(validated_input)
        redaction_active = self.approval_redactor is not None or bool(self.approval_redact_keys)
        if redaction_active:
            span.input = redacted_input
            span._input_dump = await dump(redacted_input)

        try:
            input_schema = self.format_params_model_schema()
        except Exception:
            input_schema = None
        # Set by the agent on the START event when this gate fires inside a
        # tool call (see Agent._safe_tool_dispatch). None for direct calls.
        tool_call_id = span.metadata.get("tool_call_id")
        # "This tool" unless the decision named something narrower: for a tool set's tool or one of the agent's
        # own, bound to whose tool it is (an application's own tool keeps its path).
        key_origin: GrantKeyOrigin
        if approval_decision.grant_key:
            grant_key = approval_decision.grant_key
            key_origin = "explicit"
        else:
            grant_key = _grant_key_for(span.path, bound)
            key_origin = "bound" if bound else "application"
            if bound and any(binding.startswith(f"tool@{_VOLATILE_PROVIDER_PREFIX}") for binding in bound.values()):
                approval_decision = approval_decision.model_copy(update={"grantable": False})
        span.metadata["approval"] = {
            "id": approval_id,
            "required": True,
            "prompt": approval_decision.prompt,
            "description": approval_decision.description,
            "kind": approval_decision.kind,
            "ui": approval_decision.ui,
            "input_schema": input_schema,
            "tool_call_id": tool_call_id,
            "grant_key": grant_key,
            "grantable": approval_decision.grantable,
            "metadata": approval_decision.metadata,
            "input": redacted_input,
        }
        # What this gate is, among those the run being continued left waiting: this tool call's. The approval
        # id alone is the call's path and arguments, which a second, identical call shares.
        async def _pending_claim() -> tuple[str, str] | None:
            waiting = await run_context._left_waiting()
            claim = waiting.get((approval_id, tool_call_id))
            if claim is None and bound and waiting:
                # A pre-upgrade trace can identify the outstanding call under its old id.
                # This recovers only its durable claim. Answers still need the current public id.
                claim = waiting.get((_approval_id_for(span.path, input_dump), tool_call_id))
            return claim

        approval_resolution = None
        approval_cancel: Cancel | None = None
        granted_by: ApprovalGrant | None = None
        reapproval = span._reapproval
        if approval_id in run_context._resume_values and (reapproval is None or approval_id in reapproval.issued_cards):
            run_context._used_resume_ids.add(approval_id)
            raw_resume = run_context._resume_values[approval_id]
            # A Cancel value aborts the whole run rather than approving or
            # denying. It is not a valid ApprovalResolution input, so it
            # routes around coercion — but still flows through the durable
            # claim below so a cancel and an approve racing on two workers
            # can't both win.
            if isinstance(raw_resume, Cancel):
                approval_cancel = raw_resume
            else:
                approval_resolution = _coerce_approval_resolution(raw_resume)
        elif bound and run_context._resume_values:
            _answered_unbound(
                run_context._resume_values, _approval_id_for(span.path, input_dump), approval_id, span.path
            )
        if approval_resolution is not None and approval_resolution.is_expired():
            span.metadata["approval"]["expired"] = True
            span.metadata["approval"]["expired_at"] = approval_resolution.expires_at
            # Counter fires for the *expired* resolution. The gate
            # then re-emits below, which adds a fresh :required tick.
            run_context.update_usage("approvals:expired", 1)
            approval_resolution = None

        # No explicit answer for this call: an earlier "don't ask again" in this
        # session may cover it. An explicit resume value always wins — a human who
        # declined *this* call after remembering the tool meant this call.
        if (
            reapproval is None
            and approval_decision.grantable
            and approval_resolution is None
            and approval_cancel is None
        ):
            granted_by = await self._find_approval_grant(run_context, grant_key)
            if granted_by is not None and not granted_by.matches_origin(span.path, key_origin):
                granted_by = None
            if granted_by is not None:
                approval_resolution = ApprovalResolution(
                    approved=True,
                    scope="session",
                    reason="Approved by a session grant.",
                    approver_id=granted_by.approver_id,
                    comment=granted_by.comment,
                    decided_at=granted_by.granted_at,
                    expires_at=granted_by.expires_at,
                    metadata={"granted_by": granted_by.approval_id, "grant_key": granted_by.key},
                )
                span.metadata["approval"]["granted"] = granted_by.model_dump(mode="json")
                run_context.update_usage("approvals:granted", 1)
            elif key_origin == "bound":
                # A grant under the path alone is one an application's own tool of this name was given, or this
                # tool before grants were bound to their tool (#398): it may be another tool's, and is not used.
                unbound = await self._find_approval_grant(run_context, span.path)
                if unbound is not None:
                    _get_logger().warning(
                        "A session grant under this tool's path, without its tool's binding, is not used for this "
                        "call: it was given for another tool of this name, or before an upgrade.",
                        path=span.path,
                        grant_key=grant_key,
                        granted_by=unbound.approval_id,
                    )

        # A decision OR a cancel claims the gate; the first claimer wins and
        # any later duplicate (resolve or cancel) stops here. A grant claims
        # only a gate that was left waiting: a fresh call it approves has
        # nothing to race for.
        async def _claim(*, only_if_waiting: bool = False) -> bool:
            """Claim the gate for this run; False (and the span closed as already claimed) when another run did."""
            if run_context._tracing_provider is None:
                return True
            # Under the run the gate first waited in, not always the one this run continues: a partial resume
            # carries an unanswered gate forward, and it then waits in both runs. Runs continuing either one
            # must be after the same claim.
            pending = await _pending_claim()
            if pending is None and only_if_waiting:
                return True
            claim_run, claim_id = pending or (
                str(run_context.parent_id) if run_context.parent_id else None,
                approval_id,
            )
            claimed = await run_context._tracing_provider.claim_approval(
                claim_run,
                claim_id,
                str(run_context.id),
            )
            if not claimed:
                span.metadata["approval"]["claim"] = {
                    "claimed": False,
                    "parent_id": str(run_context.parent_id) if run_context.parent_id else None,
                }
                span.status = RunStatus(
                    code="cancelled",
                    reason="approval_already_claimed",
                    message="Approval was already claimed by another resume run.",
                )
                span.output = {
                    "approval_id": approval_id,
                    "status": "approval_already_claimed",
                }
                span._output_dump = await dump(span.output)
            return claimed

        if approval_resolution is not None or approval_cancel is not None:
            # A grant claims too when it resolves a gate the run this one continues left waiting: that call
            # is being run again here, and another run continuing the same one would find the same grant.
            if not await _claim(only_if_waiting=granted_by is not None):
                return False, None, validated_input

        if approval_cancel is not None:
            run_context.update_usage("approvals:cancelled", 1)
            message = approval_cancel.reason or "Run cancelled by user."
            span.metadata["approval"]["cancelled"] = True
            span.status = RunStatus(code="cancelled", reason="cancelled", message=message)
            span.output = {"approval_id": approval_id, "status": "cancelled", "reason": message}
            span._output_dump = await dump(span.output)
            return False, None, validated_input

        # Nobody answered this call yet: the agent's reviewer (if it has one) may, before a person is asked.
        review = None
        if approval_resolution is None and reapproval is None:
            hidden = redaction_active and await dump(redacted_input) != input_dump
            review = await self._review_gate(approval_decision, redacted_input, span, run_context, hidden=hidden)
            if review is not None:
                span.metadata["approval"]["review"] = review.record()
                run_context.update_usage(f"approvals:reviewer_{review.verdict}", 1)
                if review.verdict != "escalate":
                    # A gate the run this one continues left waiting is being run again here, resume values
                    # given or not, and another run continuing the same one may be deciding it too: claimed
                    # like a person's answer, so the call runs at most once. The run that loses a claim
                    # stops there (see ``RunCancelled``), so what would follow is not done twice either.
                    # A call that waited nowhere has nothing to race for.
                    if not await _claim(only_if_waiting=True):
                        return False, None, validated_input
                    approved = review.verdict == "approve"
                    approval_resolution = ApprovalResolution(
                        approved=approved,
                        reason=review.reason if approved else f"Denied by the approval reviewer: {review.reason}",
                        approver_id=review.reviewer,
                        decided_at=int(time.time() * 1000),
                        metadata={"reviewed": True},
                    )

        if approval_resolution is None:
            # Waiting again in a run that continues one it already waited in: it keeps the run it first
            # waited in (see ``_claim``), for whoever continues this run to claim it under.
            carried = await _pending_claim()
            if carried is not None:
                original_run, original_id = carried
                span.metadata["approval"]["pending_since"] = original_run
                if original_id != approval_id:
                    span.metadata["approval"]["claim_id"] = original_id
            # Status/output MUST be set BEFORE the caller yields the event.
            # If the consumer breaks the stream right after seeing the
            # ApprovalEvent, GeneratorExit fires at the yield and we'd
            # otherwise persist this span as 'interrupted'.
            span.status = RunStatus(
                code="cancelled",
                reason="approval_required",
                message="Approval required before runnable execution.",
            )
            span.output = {
                "approval_id": approval_id,
                "status": "approval_required",
                "prompt": approval_decision.prompt,
            }
            span._output_dump = await dump(span.output)

            approval_event = ApprovalEvent(
                run_id=run_context.id,
                parent_run_id=run_context.parent_id,
                path=span.path,
                call_id=span.call_id,
                parent_call_id=span.parent_call_id,
                t0=int(time.time() * 1000),
                approval_id=approval_id,
                runnable_path=span.path,
                runnable_name=self.name,
                runnable_type=self.metadata.get("type", self.__class__.__name__),
                tool_call_id=tool_call_id,
                input=redacted_input,
                input_schema=input_schema,
                prompt=approval_decision.prompt,
                description=approval_decision.description,
                kind=approval_decision.kind,
                ui=approval_decision.ui,
                grant_key=grant_key,
                grantable=approval_decision.grantable,
                # An escalating reviewer's reason goes on the card: why a person is asked.
                metadata=(
                    {**(approval_decision.metadata or {}), "review": review.record()}
                    if review is not None
                    else approval_decision.metadata
                ),
            )
            run_context.update_usage("approvals:required", 1)
            return False, approval_event, validated_input

        # Resolution found and not expired — capture the audit
        # snapshot before deciding the gate's outcome. Typed fields
        # are surfaced under ``resolution`` so trace consumers can
        # query e.g. ``approval.resolution.approver_id`` directly.
        span.metadata["approval"]["resolution"] = {
            "approved": approval_resolution.approved,
            "scope": approval_resolution.scope,
            "reason": approval_resolution.reason,
            "approver_id": approval_resolution.approver_id,
            "comment": approval_resolution.comment,
            "decided_at": approval_resolution.decided_at,
            "expires_at": approval_resolution.expires_at,
            "override_input": approval_resolution.override_input,
            "metadata": approval_resolution.metadata,
        }
        if not approval_resolution.approved:
            run_context.update_usage("approvals:denied", 1)
            span.status = RunStatus(
                code="cancelled",
                reason="approval_denied",
                message=approval_resolution.reason or "Approval denied.",
            )
            span.output = {
                "approval_id": approval_id,
                "status": "approval_denied",
                "reason": approval_resolution.reason,
            }
            span._output_dump = await dump(span.output)
            return False, None, validated_input

        run_context.update_usage("approvals:approved", 1)

        # "Yes, and don't ask again": remember the human's decision for the rest
        # of the session. A grant-derived resolution is already remembered.
        if approval_resolution.scope == "session" and granted_by is None:
            if approval_decision.grantable:
                await self._store_approval_grant(
                    run_context,
                    ApprovalGrant(
                        key=grant_key,
                        key_origin=key_origin,
                        runnable_path=span.path,
                        approval_id=approval_id,
                        run_id=str(run_context.id),
                        granted_at=approval_resolution.decided_at or int(time.time() * 1000),
                        expires_at=approval_resolution.expires_at,
                        approver_id=approval_resolution.approver_id,
                        comment=approval_resolution.comment,
                    ),
                )
                run_context.update_usage("approvals:remembered", 1)
            else:
                # The call itself is approved; only the memory is refused.
                span.metadata["approval"]["grant_refused"] = True
                _get_logger().warning(
                    "Approval resolution asked for scope='session' on a gate that is not grantable; "
                    "approving this call only.",
                    runnable_path=span.path,
                    approval_id=approval_id,
                )

        # Edit-on-approve: merge the human's overrides over the proposed
        # input (override wins) and re-validate so the handler runs with
        # the corrected, type-checked values. The audit snapshot above
        # already recorded what was overridden.
        if approval_resolution.override_input:
            merged_input = {**validated_input, **approval_resolution.override_input}
            validated_input = dict(self.params_model.model_validate(merged_input))
            # Reflect what actually runs on the public input surface (redacted).
            span.input = self._redact_validated_input(validated_input)
            span._input_dump = await dump(span.input)
            span.metadata["approval"]["effective_input"] = span.input

        if reapproval is not None:
            reapproval.approved = True
            span._reapproval = None
        return True, None, validated_input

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
        if not isinstance(grants, dict):
            return None
        raw = grants.get(grant_key)
        if raw is None:
            return None
        try:
            grant = ApprovalGrant.model_validate(raw)
        except Exception:
            return None
        if grant.is_expired():
            return None
        return grant

    @staticmethod
    async def _store_approval_grant(run_context: Any, grant: ApprovalGrant) -> None:
        """Persist a grant in the session; ``_save_trace`` writes it to the root span."""
        session = await run_context.get_session()
        grants = session.get(APPROVAL_GRANTS_SESSION_KEY)
        if not isinstance(grants, dict):
            grants = {}
            session[APPROVAL_GRANTS_SESSION_KEY] = grants
        grants[grant.key] = grant.model_dump(mode="json")

    async def _finalize_suspend(self, suspend_signal: Suspend, span: Any, run_context: Any) -> InteractionEvent:
        """Record a ``suspend()`` pause on the span and build its InteractionEvent.

        The same durable resume rails as approvals (parent_id + tracing
        provider) re-fire the handler with the supplied value on resume.
        """
        span.status = RunStatus(
            code="cancelled",
            reason="input_required",
            message="Input required to resume.",
        )
        span.output = {
            "suspension_id": suspend_signal.suspension_id,
            "status": "input_required",
            "kind": suspend_signal.kind,
            "payload": suspend_signal.payload,
        }
        span._output_dump = await dump(span.output)
        # Set by the agent on the START event when this suspension fires
        # inside a tool call. None for direct (non-agent) calls.
        tool_call_id = span.metadata.get("tool_call_id")
        span.metadata["suspension"] = {
            "id": suspend_signal.suspension_id,
            "kind": suspend_signal.kind,
            "payload": suspend_signal.payload,
            "response_schema": suspend_signal.response_schema,
            "tool_call_id": tool_call_id,
        }
        run_context.update_usage("suspends:required", 1)
        return InteractionEvent(
            run_id=run_context.id,
            parent_run_id=run_context.parent_id,
            path=span.path,
            call_id=span.call_id,
            parent_call_id=span.parent_call_id,
            t0=int(time.time() * 1000),
            interaction_id=suspend_signal.suspension_id,
            kind=suspend_signal.kind,
            runnable_path=span.path,
            runnable_name=self.name,
            runnable_type=self.metadata.get("type", self.__class__.__name__),
            tool_call_id=tool_call_id,
            payload=suspend_signal.payload,
            response_schema=suspend_signal.response_schema,
        )

    def _spawn_background_task(
        self, validated_input: dict[str, Any], input: dict[str, Any], run_context: Any, span: Any
    ) -> dict[str, Any]:
        """Spawn the handler as a background task on the session bag.

        Returns the ``{"task_id", "status"}`` placeholder output for the
        launching span. Events go to an append-only log on the current
        :class:`~timbal.state.background.BackgroundTaskStore` (inherited
        across sequential turns via ``parent_id``). They are **not** yielded
        back onto the parent stream after detach.
        """
        from ..state.background import (
            ensure_background_store,
            get_background_depth,
            register_background_task,
            reset_background_depth,
            reset_background_task_id,
            set_background_depth,
            set_background_task_id,
        )

        parent_span = run_context.parent_span()
        if not parent_span:
            raise ValueError("Parent span not found. Cannot run in background.")

        store = ensure_background_store(run_context)
        depth = get_background_depth()
        # Reserve before create_task so parallel tool spawns cannot overrun the cap.
        store.begin_spawn(depth)
        record_box: list[Any] = []

        async def _bg_handler_execution():
            token = set_background_depth(depth + 1)
            run_context._live_background += 1
            record = record_box[0]
            task_id_token = set_background_task_id(record.task_id)
            # Ambient emits from the detached child must reach its background
            # log — after detach the only copy of its stream — not the finished
            # foreground call. Nested runnables inside the child attach their
            # own per-call sinks whose drained events reach the record via
            # process_event; only this root frame needs the forwarding sink.
            bg_emit_sink = _EmitSink(asyncio.get_running_loop(), forward=record.put_nowait)
            span._emit_sink = bg_emit_sink
            output = None
            try:
                async for _, final_output, _handler_collector in self._execute_handler(
                    validated_input, run_context, span, record
                ):
                    if final_output is not None:
                        output = final_output

                # Post hook might modify the output, so we dump afterwards
                span._output_dump = await dump(output)
                span.output = output
                _emit_default_tool_usage(self)

                set_parent_call_id(span.parent_call_id)
                set_call_id(span.call_id)
                if self.post_hook is not None:
                    await self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine)

            except asyncio.CancelledError:
                raise
            finally:
                bg_emit_sink.close()
                reset_background_task_id(task_id_token)
                reset_background_depth(token)
                record.log.close()
                await run_context._end_background_work()
            return output

        task: asyncio.Task | None = None
        registered = False
        try:
            task = asyncio.create_task(_bg_handler_execution(), context=contextvars.copy_context())
            _DETACHED_CALLS[span.call_id] = run_context
            task.add_done_callback(lambda _task, call_id=span.call_id: _DETACHED_CALLS.pop(call_id, None))
            record = register_background_task(
                name=self.name,
                input=input,
                task=task,
                on_cancel=self.on_background_cancel,
                timeout=self.background_timeout,
                stall_timeout=self.background_stall_timeout,
                announce=self.background_announce,
            )
            registered = True
        except BaseException:
            if not registered:
                store.abort_spawn()
                if task is not None:
                    task.cancel()
            raise
        record.steerable, record.call_id = self._takes_task_messages, span.call_id
        record_box.append(record)
        return {"task_id": record.task_id, "status": "running"}

    def _handoff_background_task(
        self,
        handler_events: AsyncGenerator[tuple[Event | None, Any, Any], None],
        input: dict[str, Any],
        run_context: Any,
        span: Any,
        collector: Any,
    ) -> tuple[dict[str, Any], asyncio.Event, Any]:
        """Transfer exclusive ownership of a live handler iterator to a child task."""
        from ..state.background import (
            ensure_background_store,
            get_background_depth,
            register_background_task,
            reset_background_depth,
            set_background_depth,
            set_background_task_id,
        )

        store = ensure_background_store(run_context)
        depth = get_background_depth()
        store.begin_spawn(depth)
        start = asyncio.Event()
        record_box: list[Any] = []

        async def _continue_in_background() -> Any:
            token = set_background_depth(depth + 1)
            run_context._live_background += 1
            output = None
            bg_emit_sink = None
            try:
                await start.wait()
                record = record_box[0]
                # This task's own context: no reset needed, the task ends with it.
                set_background_task_id(record.task_id)
                # After cutover the record log is the only copy of the child's
                # stream: rebind ambient RunContext.emit() delivery to it (the
                # foreground sink was drained and closed by _stream's finally).
                bg_emit_sink = _EmitSink(asyncio.get_running_loop(), forward=record.put_nowait)
                span._emit_sink = bg_emit_sink
                record.schedule_stall_watchdog()
                async for event, final_output, _handler_collector in handler_events:
                    if event is not None:
                        record.ingest(event)
                    if final_output is not None:
                        output = final_output

                if isinstance(output, OutputEvent):
                    if output.status.code in {"cancelled", "error", "timeout"}:
                        span.status = output.status
                        span.error = output.error
                    output = output.output
                span.output = output
                if span.status is None:
                    _emit_default_tool_usage(self)

                set_parent_call_id(span.parent_call_id)
                set_call_id(span.call_id)
                if self.post_hook is not None:
                    await self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine)
                    invalidate_message_dump_caches(span.output)
                span._output_dump = await dump(span.output)
                if span.status is None:
                    stop_reason = output.stop_reason if isinstance(output, Message) else None
                    span.status = RunStatus(code="success", reason=stop_reason, message=None)
                return output
            except asyncio.CancelledError:
                span.status = RunStatus(code="cancelled", reason="interrupted", message="")
                raise
            except Exception as err:
                span.status = RunStatus(code="error", reason=None, message=None)
                span.error = {
                    "type": type(err).__name__,
                    "message": str(err),
                    "traceback": traceback.format_exc(),
                }
                raise
            finally:
                if bg_emit_sink is not None:
                    bg_emit_sink.close()
                span.t1 = int(time.time() * 1000)
                run_context._live_background -= 1
                try:
                    # The continuation's end: stored before the task finishes, like the end of a root run.
                    await run_context._save_trace(barrier=True)
                finally:
                    reset_background_depth(token)
                    if record_box:
                        record_box[0].log.close()

        task: asyncio.Task | None = None
        registered = False
        try:
            task = asyncio.create_task(_continue_in_background(), context=contextvars.copy_context())
            _DETACHED_CALLS[span.call_id] = run_context
            task.add_done_callback(lambda _task, call_id=span.call_id: _DETACHED_CALLS.pop(call_id, None))
            record = register_background_task(
                name=self.name,
                input=input,
                task=task,
                on_cancel=self.on_background_cancel,
                timeout=self.background_timeout,
                stall_timeout=self.background_stall_timeout,
                announce=self.background_announce,
            )
            # Stall time starts when the continuation owns the iterator. Keep
            # the wall-clock timeout armed so a stuck trace snapshot is bounded.
            record.clear_watchdogs()
            record.schedule_timeout()

            async def _close_handler() -> None:
                await handler_events.aclose()
                if collector is not None:
                    await collector.aclose()

            record._handler_aclose = _close_handler
            registered = True
        except BaseException:
            if not registered:
                store.abort_spawn()
                if task is not None:
                    task.cancel()
            raise
        record.steerable, record.call_id = self._takes_task_messages, span.call_id
        record_box.append(record)
        return {"task_id": record.task_id, "status": "running"}, start, record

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

    async def _stream(self, _background_handoff_control: Any = None, **kwargs: Any) -> AsyncGenerator[Event, None]:
        """Raw event stream for one runnable execution (internal entry point).

        Handles:
        - Parameter validation and merging with default_params
        - Run context management and tracing setup
        - Event streaming (StartEvent, DeltaEvents, OutputEvent)
        - Error handling and cleanup
        """
        t0 = int(time.time() * 1000)

        if self.background_mode == "auto":
            run_in_background = kwargs.pop("run_in_background", False)
        elif self.background_mode == "always":
            run_in_background = True
        else:
            run_in_background = False

        resume_values: dict[str, Any] = {}
        if "resume" in kwargs:
            resume_values.update(_normalize_resume_values(kwargs.pop("resume")))
        explicit_parent_id = kwargs.pop("parent_id", None)

        # Generate new context or reset it if appropriate
        _parent_call_id = get_parent_call_id()
        _call_id = get_call_id()
        run_context = get_run_context()
        # Entry snapshot for the finally block. A non-None entry call id means
        # we're executing inside another runnable's call on this task; if we
        # swap in a fresh RunContext below (top-level runnable invoked from a
        # handler, e.g. an agent called inside a tool), the caller's context
        # must be restored on exit or the swap leaks into the caller's run.
        _entry_run_context = run_context
        _entry_call_id = _call_id
        if run_context is None:
            run_context = RunContext(parent_id=explicit_parent_id, tracing_provider=self.tracing_provider)
            _entry_parent_call_id = _parent_call_id  # put back at exit when a call's code started this run
            _parent_call_id = None
            _call_id = None
        elif "." not in self._path:
            if run_context._trace:
                # Top-level runnable sees an existing context with traces.
                # If the root span has completed (t1 is set), this is a finished
                # previous run — chain session data via parent_id.
                # If the root span is still running (t1 is None), this context
                # belongs to a concurrent sibling — create a fresh context.
                # Inherit the parent's platform_config: a forked child run (linked
                # by parent_id, same process/deployment) shares it. Without this, the
                # fresh context re-resolves from env only and an explicitly-injected
                # platform_config is lost — breaking platform API calls (e.g. a
                # standalone Agent instantiated inside a step body).
                _inherited_platform_config = run_context.platform_config
                root = run_context.root_span()
                if root is not None and root.t1 is not None:
                    run_context = RunContext(
                        parent_id=explicit_parent_id or run_context.id,
                        tracing_provider=self.tracing_provider,
                        platform_config=_inherited_platform_config,
                    )
                    if _entry_call_id is not None:
                        # Started by a call that outlived its run (a background tool): its tools are still
                        # that run's, so a read-only tool cannot run an agent with write tools.
                        _inherit_tool_policy(run_context, _entry_run_context, _entry_call_id)
                        from ..state.background import current_background_task_id

                        if current_background_task_id() is not None:
                            # A background child's code, for certain (an id a stream abandoned mid-way
                            # left behind in its consumer's task is nobody's code).
                            run_context.__dict__["_invoker"] = (_entry_run_context, _entry_call_id)
                else:
                    run_context = RunContext(
                        parent_id=explicit_parent_id,
                        tracing_provider=self.tracing_provider,
                        platform_config=_inherited_platform_config,
                    )
                    if _entry_call_id is not None:
                        # Started by a running call's code (an Agent inside a tool or step
                        # body): link the two runs both ways so a trace viewer can follow it.
                        run_context._invoked_by = {"run_id": _entry_run_context.id, "call_id": _entry_call_id}
                        run_context.__dict__["_invoker"] = (_entry_run_context, _entry_call_id)
                        # Its tools are the caller's run's: a read-only tool cannot run an agent with write tools.
                        _inherit_tool_policy(run_context, _entry_run_context, _entry_call_id)
                        caller_span = _entry_run_context._trace.get(_entry_call_id)
                        if caller_span is not None:
                            caller_span.metadata.setdefault("invoked_runs", []).append(run_context.id)
            # Whether we forked above or kept a caller-provided context whose
            # trace is still empty (e.g. `set_run_context(RunContext(...))`
            # inside a handler, a common platform-bootstrap pattern), the
            # ambient call ids belong to the *previous* context on this task.
            # A top-level invoke always mints the first span of its context,
            # and that span must be a root: carrying the stale ids over would
            # produce an orphan parent_call_id that trace validation rejects.
            _entry_parent_call_id = _parent_call_id  # put back at exit when a call's code started this run
            _parent_call_id = None
            _call_id = None
        set_run_context(run_context)

        _new_parent_call_id = _call_id
        if _new_parent_call_id is not None and _new_parent_call_id not in run_context._trace:
            # The ambient parent id doesn't resolve within this context: the
            # call ids leaked from another context (e.g. a caller swapped in a
            # RunContext mid-handler). An unresolvable parent is fatal — usage
            # propagation asserts trace closure and platform trace validation
            # rejects the whole run — so repair to the only in-trace answer:
            # the current root (None on an empty trace, making this span the
            # root; the existing root otherwise, keeping the trace closed and
            # single-rooted).
            _repaired_parent_call_id = run_context._trace._root_call_id
            _get_logger().warning(
                "Ambient parent call id not found in the current run context; reparenting the "
                "span to the context's root so the trace stays closed. This usually means call "
                "ids leaked across a manual set_run_context() swap.",
                runnable_path=self._path,
                orphan_parent_call_id=_new_parent_call_id,
                repaired_parent_call_id=_repaired_parent_call_id,
                run_id=run_context.id,
            )
            _new_parent_call_id = _repaired_parent_call_id
        _new_call_id: str = uuid7(as_type="hex")  # type: ignore
        set_parent_call_id(_new_parent_call_id)
        set_call_id(_new_call_id)

        assert _new_call_id not in run_context._trace, f"Call ID {_new_call_id} already exists in trace."
        metadata = {**self.metadata}  # Shallow copy
        if _new_parent_call_id is None:
            if _entry_call_id is not None and run_context.__dict__.get("_invoker") is None:
                # A run of its own that the forks above did not link, minted while a call is ambient: on a
                # context the handler built and set, or with none set. If that call is still running (or
                # detached, its code still running), its code started this run all the same.
                invoking = _running_call(_entry_call_id)
                if invoking is None and not _left_behind(_entry_call_id):
                    # The call has ended: its id is ambient here because something its code started is still
                    # going, a task it left running (also when its stream was cut meanwhile). Not so in the
                    # task that was consuming a stream it left mid-way: there the id is only left behind,
                    # nobody's code. Its run is the context that task carries, when that holds the call.
                    held = _entry_run_context is not None and _entry_call_id in _entry_run_context._trace
                    run_context.__dict__["_invoker"] = (_entry_run_context if held else None, _entry_call_id)
                    invoking = _entry_run_context if held else None
                elif invoking is not None:
                    run_context.__dict__["_invoker"] = (invoking, _entry_call_id)
                if invoking is not None and run_context._tool_policy is None:
                    # Its tools are the caller's run's here too: a read-only tool cannot run an agent
                    # with write tools by building it a context of its own.
                    _inherit_tool_policy(run_context, invoking, _entry_call_id)
            if run_context._invoked_by is not None:
                metadata["invoked_by"] = run_context._invoked_by
            if run_context._tool_policy is not None:
                # What a run resuming this one restores when it does not say (see server/http.py).
                metadata["tool_policy"] = describe_tool_policy(run_context._tool_policy)
            if isinstance(run_context.trigger, dict):
                # What started the run, over the runnable's own static metadata (an approval reviewer reads it). A
                # copy: a tool's write to ``ctx.trigger`` changes nothing stored.
                metadata["trigger"] = _own_copy(run_context.trigger)
        span = Span(
            path=self._path,
            call_id=_new_call_id,
            parent_call_id=_new_parent_call_id,
            t0=t0,
            metadata=metadata,
            runnable=self,
        )
        run_context._trace[_new_call_id] = span
        # Capture the loop once per run so off-thread emit() can marshal onto
        # it. The per-call sink itself is allocated lazily on first emit() —
        # benches never emit, so this is a pointer compare, not an object.
        if run_context._loop is None:
            # And the task consuming this run: where its ids stay behind if it leaves the stream mid-way.
            run_context.__dict__.update(_loop=asyncio.get_running_loop(), _driver=_current_task())

        def _restore_context():
            """Restore this invocation's context vars.

            Between yields, another coroutine sharing the same asyncio Task
            may overwrite the context vars. Call this after every yield to
            reclaim ownership. Skips the writes if context is already correct
            (the common single-consumer case). The run-context check matters
            independently of the call-id one: a nested top-level runnable may
            have swapped in (and restored the ids around) a fresh RunContext.
            """
            if get_call_id() != _new_call_id or get_run_context() is not run_context:
                set_run_context(run_context)
                set_parent_call_id(_new_parent_call_id)
                set_call_id(_new_call_id)

        # We store a preliminary version of the input and output in the span, in case resolution fails
        input, output, error = kwargs, None, None
        span.input = input
        span._input_dump = None  # ? await dump(input)
        span._output_dump = None
        collector = None
        suspend_signal: Suspend | None = None
        _generator_closed = False
        handed_off = False
        handoff_start: asyncio.Event | None = None
        handoff_result: dict[str, Any] | None = None
        handoff_record = None
        # Foreground sink this _stream owns. Spawn-at-birth rebinds
        # span._emit_sink to a forwarding sink on the same span; we snapshot
        # first so finally closes *this* object, not the child's.
        emit_sink = None
        spawned_background = False
        # The foreground deadline, once the handler's budget starts (below), and the loop whose clock it is on: the
        # end hooks get what is left of it.
        deadline: float | None = None
        deadline_loop: asyncio.AbstractEventLoop | None = None
        # Installed last, with nothing that can raise before the ``try`` whose ``finally`` takes them
        # back off: a call that fails while it is being set up leaves neither on the context.
        previous_handoff_control = getattr(run_context, "_background_handoff_control", None)
        if _background_handoff_control is not None:
            run_context.__dict__["_background_handoff_control"] = _background_handoff_control
        # A read-only mapping (see RunContext's NOTE), so a call without resume values shares it.
        previous_resume_values = run_context._resume_values
        if resume_values:
            run_context.__dict__["_resume_values"] = MappingProxyType({**previous_resume_values, **resume_values})
        handoff_control = (
            getattr(run_context, "_background_handoff_control", None)
            if self.background_mode == "auto" and self._is_async_gen and not self._is_orchestrator
            else None
        )
        if handoff_control is not None:
            handoff_control.register(span.call_id, self.name)
        _LIVE_CALLS[_new_call_id] = run_context
        try:
            start_event = StartEvent(
                run_id=run_context.id,
                parent_run_id=run_context.parent_id,
                path=span.path,
                call_id=span.call_id,
                parent_call_id=span.parent_call_id,
            )
            if start_event.type in self._log_events and _events_logging_enabled():
                _get_logger().info(start_event.type, **start_event.model_dump())
            yield start_event
            _restore_context()

            # Speculative generation is already inside this call. Pipecat holds
            # the speculative reply until the turn commits and drops it on
            # resume; Deepgram's Flux guide says to cancel on TurnResumed
            # before any tool runs. The root agent and its LLM still run.
            # Every other call waits here, before input defaults, guardrails,
            # approval, pre_hook, and the handler. Discard cancels the wait,
            # so none of those start. No gate (speculation off) skips this.
            # Audio already held until confirm is untouched.
            if _SPECULATIVE_GATE.get() is not None and self._holds_for_unconfirmed_turn(_new_parent_call_id):
                from .speculative_gate import wait_for_turn_confirmation

                await wait_for_turn_confirmation()
                _restore_context()

            # Before param resolution and pre_hook: a turn refused here must not run either.
            if _new_parent_call_id is None:
                session_store = run_context._bg_store
                if session_store is None and run_context.parent_id is not None:
                    # Chained onto a run from before its session had a store: nothing was inherited.
                    from ..state.background import store_joined_from

                    session_store = store_joined_from(run_context.parent_id)
                if session_store is not None and session_store._continuation is not None:
                    await session_store.admit_root_turn(run_context)
                    _restore_context()
            # Session data is loaded once per run, after admission: a queued turn reads what the
            # turn it waited for saved. Nested calls see it already set.
            if run_context._session_data is None:
                await run_context.get_session()
                _restore_context()

            # Resolve input params (merging fixed defaults, runtime defaults, and provided input)
            # We then store the unvalidated input, as sent by the user to ensure full replayability of the run.
            input = await self._resolve_input_params(input)
            span.input = input
            span._input_dump = await dump(input)

            # Pydantic model_validate() does not mutate the input dict
            try:
                validated_input = dict(self.params_model.model_validate(input))
            except ValidationError:
                # The arguments failed, so the handler never ran: Agent's schema hint may suggest a retry.
                object.__setattr__(span, "_arguments_invalid", True)
                raise

            # tool_args guardrails: after validation, before the approval gate — so an
            # escalate verdict can force that gate, and a block spends nothing.
            forced_approval: ApprovalPolicyDecision | None = None
            guardrail_runner = self._resolve_guardrail_runner()
            if guardrail_runner is not None:
                from ..guardrails.types import GuardrailStage as _GuardrailStage

                if guardrail_runner.has_stage(_GuardrailStage.TOOL_ARGS):
                    (
                        validated_input,
                        guardrail_events,
                        forced_approval,
                        guardrail_blocked,
                    ) = await self._apply_tool_args_guardrails(guardrail_runner, validated_input, span, run_context)
                    for guardrail_event in guardrail_events:
                        if guardrail_event.type in self._log_events and _events_logging_enabled():
                            _get_logger().info(guardrail_event.type, **guardrail_event.model_dump())
                        yield guardrail_event
                        _restore_context()
                    if guardrail_blocked:
                        return

            # Fast path: requires_approval=False (the default) skips the whole
            # gate — no policy resolution, no ApprovalPolicyDecision construction.
            if self.requires_approval is not False or forced_approval is not None:
                if self.requires_approval is not False:
                    approval_decision = await self._resolve_approval_decision(validated_input)
                    if not approval_decision.required and forced_approval is not None:
                        approval_decision = forced_approval
                else:
                    approval_decision = forced_approval
                if approval_decision.required:
                    proceed, approval_event, validated_input = await self._apply_approval_gate(
                        approval_decision, validated_input, span, run_context
                    )
                    if approval_event is not None:
                        if approval_event.type in self._log_events and _events_logging_enabled():
                            _get_logger().info(approval_event.type, **approval_event.model_dump())
                        yield approval_event
                        _restore_context()
                        if handoff_control is not None and handoff_control.target_call_id == span.call_id:
                            handoff_control.fail(
                                RuntimeError("A runnable waiting for approval cannot move to the background.")
                            )
                    if not proceed:
                        return

            if span._reapproval is not None:
                raise ValueError(
                    "This paused call did not record its project endpoint or caller. The current tool does not "
                    "require approval, so the call was not run. Make a new call if it is still needed."
                )

            # One foreground budget covers both hooks and the handler. The
            # approval gate and runs spawned directly in the background are
            # outside it; a later handoff transfers the raw, unbounded stream.
            run_timeout = self.timeout if self.timeout is not None and self.timeout > 0 else None
            if run_in_background:
                run_timeout = None
            if run_timeout is not None:
                deadline_loop = asyncio.get_running_loop()
                deadline = deadline_loop.time() + run_timeout

            # pre_hook runs only when we're actually going to execute the
            # handler. We deliberately defer it past the approval gate so
            # external side-effects don't fire on gated/denied attempts.
            if self.pre_hook is not None:
                if run_timeout is None:
                    await self._execute_runtime_callable(self.pre_hook, self._pre_hook_is_coroutine)
                else:
                    await _await_until(
                        self._execute_runtime_callable(self.pre_hook, self._pre_hook_is_coroutine),
                        deadline,
                        self._path,
                        run_timeout,
                    )
                set_parent_call_id(_new_parent_call_id)
                set_call_id(_new_call_id)
            # Background task
            if run_in_background:
                emit_sink = span._emit_sink
                spawned_background = True
                output = self._spawn_background_task(validated_input, input, run_context, span)
            elif not self._is_async_gen and not self._is_gen:
                # Fast path: plain sync/coroutine handlers cannot yield events,
                # so skip the async-generator/tuple protocol entirely.
                # RunContext.emit() during the handler is buffered on the span
                # and flushed in finally, still before OUTPUT. We deliberately
                # do NOT Task-wrap this await: that extra schedule hop shows up
                # in the framework-overhead benches (trivial `return a + b`).
                try:
                    if run_timeout is None:
                        output = await self._execute_simple(validated_input)
                    else:
                        output = await _await_until(
                            self._execute_simple(validated_input),
                            deadline,
                            self._path,
                            run_timeout,
                        )
                except Suspend as susp:
                    suspend_signal = susp
            else:
                # Iterate over events from handler and yield them
                handler_events = self._execute_handler(validated_input, run_context, span)
                # A handoff below passes the raw generator on, so a detached
                # continuation is not bound by this call's deadline.
                handler_iter = (
                    handler_events
                    if run_timeout is None
                    else _relay_until(
                        handler_events,
                        deadline,
                        self._path,
                        run_timeout,
                    )
                )
                try:
                    async for event, final_output, handler_collector in handler_iter:
                        # Update collector immediately so it's available for interruption handling
                        if handler_collector is not None:
                            collector = handler_collector
                        # Interleave ambient RunContext.emit() events at chunk
                        # boundaries. The sink is None until the first emit —
                        # the `is not None` check is a slot load, not an alloc.
                        emit_sink = span._emit_sink
                        if emit_sink is not None and emit_sink.has_pending():
                            for emitted in emit_sink.drain():
                                if emitted.type in self._log_events and _events_logging_enabled():
                                    _get_logger().info(emitted.type, **emitted.model_dump())
                                yield emitted
                                _restore_context()
                        if event is not None:
                            # If a child gates/suspends, set our own status BEFORE the
                            # yield so that a consumer breaking the stream right after
                            # the ApprovalEvent/InteractionEvent doesn't end up with our
                            # span recorded as 'interrupted' (GeneratorExit clobbers
                            # late-set status). See test_agent_break_on_approval_event.
                            if span.status is None and isinstance(event, ApprovalEvent | InteractionEvent):
                                reason, message = (
                                    ("approval_required", "Approval required before runnable execution.")
                                    if isinstance(event, ApprovalEvent)
                                    else ("input_required", "Input required to resume.")
                                )
                                span.status = RunStatus(code="cancelled", reason=reason, message=message)
                            yield event
                            _restore_context()
                            if handoff_control is not None and handoff_control.target_call_id == span.call_id:
                                if isinstance(event, ApprovalEvent | InteractionEvent):
                                    handoff_control.fail(
                                        RuntimeError(
                                            "A runnable waiting for approval or input cannot move to the background."
                                        )
                                    )
                                else:
                                    try:
                                        output, handoff_start, handoff_record = self._handoff_background_task(
                                            handler_events,
                                            input,
                                            run_context,
                                            span,
                                            collector,
                                        )
                                    except Exception as exc:
                                        handoff_control.fail(exc)
                                    else:
                                        handed_off = True
                                        handoff_result = output
                                        break
                        if final_output is not None:
                            output = final_output
                except Suspend as susp:
                    # This runnable's own handler called suspend(). Pause: emit an
                    # InteractionEvent and end with status input_required. The same
                    # durable resume rails as approvals (parent_id + tracing provider)
                    # re-fire the handler with the supplied value on resume.
                    suspend_signal = susp

            if handed_off:
                pass
            elif suspend_signal is not None:
                interaction_event = await self._finalize_suspend(suspend_signal, span, run_context)
                if interaction_event.type in self._log_events and _events_logging_enabled():
                    _get_logger().info(interaction_event.type, **interaction_event.model_dump())
                yield interaction_event
                _restore_context()
            else:
                # If the output is an OutputEvent, we extract the output
                # to avoid nesting an output event inside another output event
                status_already_set = False
                if isinstance(output, OutputEvent):
                    if output.status.code in {"cancelled", "error", "timeout"}:
                        span.status = output.status
                        if output.error is not None:
                            span.error = output.error
                        status_already_set = True
                    output = output.output

                if not status_already_set:
                    # Determine stop_reason from Message output (LLM responses)
                    stop_reason = output.stop_reason if isinstance(output, Message) else None
                    span.status = RunStatus(code="success", reason=stop_reason, message=None)

                span.output = output

                if not run_in_background and not handed_off and span.status.code == "success":
                    _emit_default_tool_usage(self)

                set_parent_call_id(_new_parent_call_id)
                set_call_id(_new_call_id)
                if self.post_hook is not None and not run_in_background and not handed_off:
                    if run_timeout is None:
                        await self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine)
                    else:
                        await _await_until(
                            self._execute_runtime_callable(self.post_hook, self._post_hook_is_coroutine),
                            deadline,
                            self._path,
                            run_timeout,
                        )
                    # Hooks may mutate message content in place; drop any cached
                    # dumps on the output so the re-dump below sees the changes.
                    invalidate_message_dump_caches(span.output)

                # Post hook might modify the output, so we dump afterwards
                span._output_dump = await dump(span.output)

        except GeneratorExit:
            _generator_closed = True
            _note_abandoned_call(_new_call_id, run_context)
            # Only overwrite status if no earlier branch (e.g. approval gate)
            # already set it. This keeps approval_required, early_exit etc.
            # intact when a consumer breaks the stream right after their event.
            if span.status is None:
                span.status = RunStatus(code="cancelled", reason="interrupted", message="")
                if collector is not None:
                    span.output = _collector_output_on_interrupt(collector)
                    # Stored from its dump, like every other way a call ends: without it the trace says
                    # the call produced nothing, whatever it had streamed. (Plain data: no suspension.)
                    try:
                        span._output_dump = await dump(span.output)
                    except Exception as dump_err:
                        _get_logger().warning("output_dump_failed_on_exit", error=str(dump_err))
            if collector is not None and not handed_off:
                # Closing a parent must also close a suspended nested handler;
                # async-for does not propagate aclose() to its inner iterator.
                try:
                    await collector.aclose()
                except Exception as close_err:
                    _get_logger().warning("collector_close_failed_on_exit", error=str(close_err))
            raise

        except RunCancelled as cancelled:
            # A human supplied a Cancel on the resume channel (approval or
            # suspend). Terminal: the whole run ends cancelled and nothing is
            # fed back to the model. Distinct from a denial (approval_denied).
            # Or a gate below was already claimed by another run continuing the same paused one
            # (``reason="approval_already_claimed"``): that run goes on with the turn, this one stops.
            span.status = RunStatus(code="cancelled", reason=cancelled.reason, message=cancelled.message)
            span.output = {"status": cancelled.reason, "reason": cancelled.message}
            span._output_dump = await dump(span.output)

        except EarlyExit as early_exit:
            reason = "early_exit" if early_exit.propagate else "early_exit_local"
            span.status = RunStatus(code="cancelled", reason=reason, message=early_exit.message)
            span.output = None
            span._output_dump = None

        except GuardrailBlocked as guardrail_blocked_err:
            # A guardrail blocked the run. This is a controlled stop, not an error: the
            # output carries the user-safe blocked message (rendered like any assistant
            # reply) and the status names the rail so callers can branch on it.
            span.status = RunStatus(
                code="blocked",
                reason=f"guardrail:{guardrail_blocked_err.rail}:{guardrail_blocked_err.stage}",
                message=guardrail_blocked_err.reason,
            )
            span.output = guardrail_blocked_err.output
            span._output_dump = await dump(span.output)

        except PauseRequired as pause_required:
            # A child runnable paused — either on an approval gate
            # (approval_required) or a suspend() call (input_required). It already
            # emitted its Approval/Interaction event; we just propagate the paused
            # status so this run also ends paused and persists for resume.
            output_event = pause_required.output_event
            span.status = output_event.status
            span.output = output_event.output
            span._output_dump = (
                output_event._output_dump if hasattr(output_event, "_output_dump") else await dump(span.output)
            )

        except ApprovalPolicyError as policy_err:
            original = policy_err.original
            span.status = RunStatus(
                code="error",
                reason="approval_policy_error",
                message=str(original),
            )
            span.error = {
                "type": type(original).__name__,
                "message": str(original),
                "traceback": "".join(traceback.format_exception(type(original), original, original.__traceback__)),
                "runnable_path": policy_err.runnable_path,
            }

        except RunTimeout as timed_out:
            # Status first, as in the cancellation branch below: a second
            # cancellation can land at any await that follows.
            span.status = RunStatus(code="timeout", reason="timeout", message=str(timed_out))
            span.error = {"type": "RunTimeout", "message": str(timed_out), "timeout": timed_out.timeout}
            _get_logger().warning(
                "Timed out",
                run_id=run_context.id,
                call_id=span.call_id,
                runnable_path=self._path,
                timeout=timed_out.timeout,
            )
            if collector is not None:
                output = _collector_output_on_interrupt(collector)
                # The handler generator may still be suspended mid-stream; close it
                # so its own cleanup (tool tasks, memory salvage) runs now.
                try:
                    await collector.aclose()
                except Exception as close_err:
                    _get_logger().warning("collector_close_failed_on_timeout", error=str(close_err))
                span.output = output
            # A post-hook timeout also retains a plain handler's completed output.
            # Hooks may have mutated a Message before cancellation interrupted
            # the normal cache invalidation below post_hook.
            invalidate_message_dump_caches(span.output)
            span._output_dump = await dump(span.output)

        except (asyncio.CancelledError, InterruptError) as e:
            # Set status FIRST before any awaits. A second CancelledError can arrive
            # at any subsequent await (e.g. dump() below) and exit this handler before
            # the original assignment, leaving span.status=None and causing a Pydantic
            # ValidationError in the finally block (OutputEvent.status is required).
            span.status = RunStatus(code="cancelled", reason="interrupted", message=str(e))
            if span._input_dump is None and span.input is not None:
                # Cut before its input was resolved (admission, session data, the params themselves): stored
                # as it was given. A turn that stored neither its memory nor its input would take its prompt
                # out of the conversation: the next turn rebuilds a cut turn from it (Agent._previous_memory).
                try:
                    span._input_dump = await dump(span.input)
                except Exception:
                    span._input_dump = None
            if isinstance(e, InterruptError):
                _get_logger().warning(
                    "Interrupted",
                    run_id=run_context.id,
                    call_id=span.call_id,
                    type="timbal.InterruptError",
                    from_call_id=e.call_id,
                )
                span.output = e.output
                span._output_dump = await dump(e.output)
            else:
                _get_logger().warning(
                    "Interrupted",
                    run_id=run_context.id,
                    call_id=span.call_id,
                    type="asyncio.CancelledError",
                )
                if collector is not None:
                    output = _collector_output_on_interrupt(collector)
                    span.output = output
                    span._output_dump = await dump(output)

        except WorkflowStepError as workflow_step_err:
            step_error = workflow_step_err.step_error
            span.status = RunStatus(
                code="error",
                reason="step_failed",
                message=step_error.get("message") if step_error else str(workflow_step_err),
            )
            if step_error is not None:
                span.error = step_error
            else:
                span.error = {
                    "type": type(workflow_step_err).__name__,
                    "message": str(workflow_step_err),
                    "traceback": traceback.format_exc(),
                    "step_name": workflow_step_err.step_name,
                }

        except Exception as err:
            # Set status FIRST before any operations that could raise (str(err),
            # traceback.format_exc()).  If those fail, span.status is already valid.
            span.status = RunStatus(
                code="error",
                reason=None,  # TODO
                message=None,  # TODO
            )
            error = {
                "type": type(err).__name__,
                "message": str(err),
                "traceback": traceback.format_exc(),
            }
            span.error = error  # No need to model dump the error. It's already a json compatible dict

        except (KeyboardInterrupt, SystemExit):
            span.status = RunStatus(code="cancelled", reason="interrupted", message="")
            raise

        except BaseException as err:
            # Any remaining BaseException subclass that is not an Exception —
            # e.g. custom BaseException subclasses from user code.
            span.status = RunStatus(code="error", reason=None, message=None)
            span.error = {
                "type": type(err).__name__,
                "message": str(err),
                "traceback": traceback.format_exc(),
            }
            raise

        finally:
            _LIVE_CALLS.pop(_new_call_id, None)
            # Only skip the snapshot when spawn actually rebound the sink.
            # run_in_background is set at _stream entry; a raise / early
            # return from pre_hook, approval, guardrails, or param
            # resolution never reaches spawn — those buffered emits still
            # live on span._emit_sink and must flush before OUTPUT.
            # Handoff snapshots here, before handoff_start.set(), so the
            # continuation can rebind after.
            if not spawned_background:
                emit_sink = span._emit_sink
            if handoff_control is not None and not handed_off:
                handoff_control.unregister(span.call_id)
            t1 = int(time.time() * 1000)
            if handed_off:
                output_event = OutputEvent(
                    run_id=run_context.id,
                    parent_run_id=run_context.parent_id,
                    path=span.path,
                    call_id=span.call_id,
                    parent_call_id=span.parent_call_id,
                    input=span.input,
                    status=RunStatus(code="success", reason=None, message=None),
                    output=handoff_result,
                    error=None,
                    t0=span.t0,
                    t1=t1,
                    usage=dict(span.usage),
                    metadata={**span.metadata, "background_handoff": True},
                )
            else:
                span.t1 = t1
                output_event = OutputEvent(
                    run_id=run_context.id,
                    parent_run_id=run_context.parent_id,
                    path=span.path,
                    call_id=span.call_id,
                    parent_call_id=span.parent_call_id,
                    input=span.input,
                    status=span.status,
                    output=span.output,
                    error=span.error,
                    t0=span.t0,
                    t1=span.t1,
                    usage=dict(span.usage),
                    metadata=span.metadata,
                )
            output_event._input_dump = span._input_dump
            output_event._output_dump = await dump(handoff_result) if handed_off else span._output_dump
            end_cut = False
            try:
                if handoff_start is None:
                    # The end of the root run is stored before the caller goes on, even with background work
                    # still live.
                    await run_context._save_trace(barrier=span is run_context.root_span())
                    # The save counts on the span (a failure, the tracing counters) after the event copied
                    # its usage.
                    output_event.usage = dict(span.usage)
                else:
                    # The continuation must not mutate the shared span until the
                    # foreground placeholder has been snapshotted for tracing.
                    try:
                        await run_context._save_trace(barrier=True)
                        output_event.usage = dict(span.usage)
                    finally:
                        handoff_start.set()
                        if handoff_control is not None and handoff_result is not None:
                            if handoff_record is not None and (
                                handoff_record.task.done() or handoff_record.task.cancelling()
                            ):
                                status = handoff_record.status_code()
                                output_event.output = {**handoff_result, "status": status}
                                output_event._output_dump = await dump(output_event.output)
                                handoff_control.fail(
                                    RuntimeError(f"Foreground-to-background handoff ended before cutover: {status}.")
                                )
                                handoff_control.unregister(span.call_id)
                            else:
                                handoff_control.complete(span.call_id, handoff_result)
            except BaseException:
                end_cut = True
                if _new_parent_call_id is None and run_context._foreign_turn_of is not None:
                    # The save was cut (a turn interrupted as it ended). Once more before the session
                    # lets the next turn in, which reads this run. Shielded: a second cut ends the
                    # wait, not the save.
                    with contextlib.suppress(BaseException):
                        await asyncio.shield(run_context._save_trace(barrier=True))
                raise
            finally:
                # After the save: a turn queued behind this one reads what it stored. Also when the save
                # was cut: the session it was admitted to must not keep counting it as running, or no
                # turn of that session would ever start again.
                if _new_parent_call_id is None and run_context._foreign_turn_of is not None:
                    scheduler, run_context._foreign_turn_of = run_context._foreign_turn_of, None
                    scheduler.foreign_finished(run_context.id, span.status)
                if end_cut:
                    # Cut as it ended. The run is over all the same: its end hooks run (each is called before
                    # any is waited for, so a second cut ends only the wait), and the caller gets its context
                    # back before the cut goes on, as below, or it would go on as the finished run.
                    if (
                        _new_parent_call_id is None
                        and run_context.__dict__.setdefault("_end_hooks", _HOOKS_CLOSED) is not _HOOKS_CLOSED
                        and (hooks := run_context._take_end_hooks())
                    ):
                        with contextlib.suppress(BaseException):
                            await run_context._run_end_hooks(_new_call_id, _left_of(deadline, deadline_loop), hooks)
                    set_parent_call_id(_parent_call_id)
                    set_call_id(_call_id)
                    if _entry_call_id is not None:
                        set_run_context(_entry_run_context)
                        if _call_id is None and run_context.__dict__.get("_invoker") is not None:
                            set_parent_call_id(_entry_parent_call_id)
                            set_call_id(_entry_call_id)
            # Warn about resume values that didn't match any gate or suspend()
            # so callers find typos / stale IDs instead of silently dropping
            # them. Only check the IDs introduced by THIS call; nested children
            # don't re-introduce them.
            if resume_values:
                # Only a call that installed values takes them off (a plain attribute, see RunContext's
                # NOTE). A call that brought none has nothing to undo, and writing back what it saw when
                # it started would reinstall them if it outlived the call that did (a background child).
                run_context.__dict__["_resume_values"] = previous_resume_values
                unused = [rid for rid in resume_values if rid not in run_context._used_resume_ids]
                if unused:
                    _get_logger().warning(
                        "Unrecognized resume values ignored — these IDs did not "
                        "match any approval gate or suspend() during this run.",
                        unused_resume_ids=unused,
                        runnable_path=self._path,
                    )
            if _background_handoff_control is not None:
                _background_handoff_control.close()
                if previous_handoff_control is None:
                    if getattr(run_context, "_background_handoff_control", None) is _background_handoff_control:
                        del run_context._background_handoff_control
                else:
                    run_context._background_handoff_control = previous_handoff_control
            try:
                # Last: the run is over (a per-run MCP connection closes here). In the run's own context: a hook
                # may read its credentials or record on its trace. The caller gets its context back in the finally,
                # also when a cut ends the wait. Every finished root closes registration, hooks or not: one added
                # later would never run. With none added, one atomic setdefault does it (on_end adds the list the
                # same way, see _HOOKS_CLOSED); with some, _take_end_hooks takes them under the lock on_end takes.
                if (
                    _new_parent_call_id is None
                    and run_context.__dict__.setdefault("_end_hooks", _HOOKS_CLOSED) is not _HOOKS_CLOSED
                    and (hooks := run_context._take_end_hooks())
                ):
                    # Within what is left of the runnable's timeout (none left: not waited for at all).
                    await run_context._run_end_hooks(_new_call_id, _left_of(deadline, deadline_loop), hooks)
            finally:
                set_parent_call_id(_parent_call_id)
                set_call_id(_call_id)
                if _entry_call_id is not None:
                    # Nested invocation: restore the caller's run context. A
                    # top-level runnable invoked from a handler may have swapped in
                    # a fresh RunContext above; with direct in-task iteration
                    # (agent tool fast path, linear workflow steps) that swap would
                    # otherwise leak into the caller's run. Top-level invocations
                    # (entry call id None) deliberately leave their context set so
                    # sequential same-task runs chain sessions implicitly.
                    set_run_context(_entry_run_context)
                    if _call_id is None and run_context.__dict__.get("_invoker") is not None:
                        # This was a run of its own, started by a call's code, and that code goes on: it is
                        # still inside its call. Without its ids back, the next run it starts would look like
                        # one nobody's code started (no link, no tool policy inherited, and an approval
                        # reviewer reading its prompt as a person's). The context set may be one the handler
                        # swapped in, which these ids are not from: as it was before this run started
                        # (``RunContext.update_usage`` records on that context's root then).
                        set_parent_call_id(_entry_parent_call_id)
                        set_call_id(_entry_call_id)
            # Flush any still-buffered RunContext.emit() events (post_hook,
            # error paths, plain handlers) so every emission is ordered
            # before this call's OUTPUT. Close first: a racing off-loop emit
            # either lands in this drain or is dropped, never stranded.
            if emit_sink is not None:
                emit_sink.close()
                if not _generator_closed:
                    for emitted in emit_sink.drain():
                        if emitted.type in self._log_events and _events_logging_enabled():
                            _get_logger().info(emitted.type, **emitted.model_dump())
                        yield emitted
            if output_event.type in self._log_events and _events_logging_enabled():
                _get_logger().info(output_event.type, **output_event.model_dump())
            if not _generator_closed:
                yield output_event


RunnableLike = Runnable | dict[str, Any] | Callable[..., Any]
"""Type alias for objects that can be used as tools for an agent or steps in a workflow."""
