from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...waiting_calls import mark_stored
from ..span import Span
from ..trace import Trace

if TYPE_CHECKING:
    from ...context import RunContext


class _RedactedRunContextView:
    """Read-only view of a RunContext with a redacted trace swapped in.

    Providers and exporters read ``_trace``/``id``/``parent_id`` — everything else
    delegates to the original context. The live run's spans are never mutated: the
    redaction operates on span copies, so agent memory, dumps, and outputs keep their
    raw content in-process while storage and export see the redacted view.
    """

    def __init__(self, original: "RunContext", trace: Trace) -> None:
        self._original = original
        self._trace = trace

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def _as_made(run_context: Any) -> Trace | None:
    """The trace as the run made it, behind any redacted views of it (an exporter that hands a view on to a second
    provider): what that provider's copy is compared with (``mark_stored``), never what is stored. None when it
    cannot be reached."""
    while isinstance(run_context, _RedactedRunContextView):
        run_context = run_context._original
    trace = getattr(run_context, "_trace", None)
    return trace if isinstance(trace, Trace) else None


_SPAN_DUMP_ATTRS = ("_input_dump", "_output_dump", "_memory_dump", "_prev_memory_dump", "_session_dump")


def _redacted_trace(trace: Trace, redact: Callable[[Any], Any], made: Trace | None = None) -> Trace:
    """Copy every span with its serialized surfaces passed through ``redact``. ``made``: the trace as the run made it,
    when ``trace`` is another provider's copy of it (``trace`` itself by default)."""
    from ....core.llm.prompt_cache import SystemPrompt

    out = Trace()
    for call_id, span in trace.data.items():
        raw_input = span.input
        if isinstance(raw_input, dict) and isinstance(prompt := raw_input.get("system_prompt"), SystemPrompt):
            # Redactors walk JSON fields. Expose both prompt parts on the copy, including to
            # exporters that read span.input directly instead of its serialized dump.
            raw_input = {**raw_input, "system_prompt": prompt.model_dump()}
        copied = Span(
            path=span.path,
            call_id=span.call_id,
            parent_call_id=span.parent_call_id,
            t0=span.t0,
            t1=span.t1,
            # Raw input/output may hold live objects (Messages); the walker rebuilds
            # dict/list/str values and passes everything else through untouched.
            input=redact(raw_input),
            status=span.status,
            output=redact(span.output),
            error=redact(span.error),
            usage=span.usage,
            metadata=redact(span.metadata),
            runnable=span.runnable,
            **(span._extra or {}),
        )
        for attr in _SPAN_DUMP_ATTRS:
            if hasattr(span, attr):
                setattr(copied, attr, redact(getattr(span, attr)))
        # Session chaining reads ``span.memory`` from stored traces (see
        # Agent.resolve_memory). Point it at the redacted dump so in-memory and
        # durable providers resume with the same (redacted) history.
        if hasattr(copied, "_memory_dump"):
            copied.memory = copied._memory_dump
        # A paused turn's record says which of its waiting calls this copy no longer holds as made, by id: the run
        # that resumes it gives those back where this process holds them, and runs none of them elsewhere. Compared
        # with the span as made (what another provider's redactor did to the copy it was given counts too).
        baseline = made.get(call_id) if made is not None else None
        mark_stored(baseline if isinstance(baseline, Span) else span, copied)
        out[call_id] = copied
    return out


class TraceRedactionError(RuntimeError):
    """A provider's ``_trace_redactor`` raised, so nothing was stored or exported.

    It names only the class of the redactor's exception (``error_type``). The message is left out: a
    redactor that fails on a value can quote it (``ValueError(f"cannot scrub {text}")``), and the save's
    failure is logged.
    """

    def __init__(self, error_type: type[BaseException]) -> None:
        self.error_type = error_type
        super().__init__(
            f"The trace redactor raised {error_type.__name__}, so nothing was stored "
            "(its message is not shown: it may quote the value being redacted)."
        )

    def __reduce__(self) -> tuple:
        return type(self), (self.error_type,), self.__dict__


def _redacted_or_refused(trace: Trace, redact: Callable[[Any], Any], made: Trace | None = None) -> Trace:
    """``_redacted_trace``, or a :class:`TraceRedactionError` when the redactor raises."""

    def redact_value(value: Any) -> Any:
        try:
            return redact(value)
        except Exception as error:
            error_type = type(error)
        # Raise outside the handler to keep the redactor's message out of the exception chain.
        raise TraceRedactionError(error_type)

    return _redacted_trace(trace, redact_value, made)


class Exporter(ABC):
    """Abstract base class for trace exporters.

    Exporters are write-only sinks attached to a ``TracingProvider``. After
    every run, ``TracingProvider.put()`` calls each exporter in
    ``cls._exporters`` once the primary storage has been written.

    Exporters are attached via ``configured()``::

        provider = JsonlTracingProvider.configured(
            path=Path("traces.jsonl"),
            _exporters=[OTelExporter(endpoint="http://...")],
        )

    **Why not a full TracingProvider?**

    Some backends (OpenTelemetry, Datadog, Langfuse) are write-only — they
    have no retrieval API for session chaining. Forcing them into the
    ``TracingProvider`` interface would require a fake ``get()`` that always
    returns ``None``. Exporters are the right abstraction: they fire after
    every run and never participate in session chaining.

    **Implementing a custom exporter**

    Subclass ``Exporter`` and implement ``export()``::

        class MyExporter(Exporter):
            async def export(self, run_context):
                # Forward run_context._trace to your backend
                ...
    """

    @abstractmethod
    async def export(self, run_context: "RunContext") -> None:
        """Forward the completed run's trace to an external backend.

        Called after ``TracingProvider._store()`` completes. Exceptions are
        silently caught by the framework to avoid breaking the run.

        Args:
            run_context: The current run context. Read ``run_context._trace``
                         for spans and ``run_context.id`` for the run id.
        """
        pass


class TracingProvider(ABC):
    """Abstract base class for tracing providers.

    Providers are responsible for persisting and retrieving run traces. Timbal
    calls ``put()`` at the end of every run to store the completed trace, and
    ``get()`` at the start of a run to retrieve the parent's trace when session
    chaining is active (i.e. when ``run_context.parent_id`` is set).

    **Durability**

    ``durable`` says whether what a provider stores outlives the process that stored it. A provider whose
    traces another process can read leaves it True; a process-local one (``InMemoryTracingProvider``) sets
    it False, which tells callers that keep state across restarts — durable chat sessions — that they cannot
    rely on this one.

    **Why class-based, not instance-based?**

    Providers are passed as **types** (classes), not instances::

        agent = Agent(..., tracing_provider=MyProvider)

    All methods are ``@classmethod`` — there is no ``self``. Shared state
    lives in class-level attributes, so it is naturally available across all
    runs without threading an instance through every call.

    **Configuration via ``configured()``**

    Class-level attributes are the provider's configuration surface.
    ``configured()`` creates an isolated **subclass** with those attributes
    overridden — the original class is never mutated::

        # Each call returns a new, independent subclass:
        provider_a = JsonlTracingProvider.configured(path=Path("a.jsonl"))
        provider_b = JsonlTracingProvider.configured(path=Path("b.jsonl"))

        # provider_a._path and provider_b._path are independent.
        # JsonlTracingProvider._path is still None (unchanged).

    Under the hood this is just ``type(cls.__name__, (cls,), kwargs)``, so
    any attribute you declare at class level can be overridden:

    1. Declare the attribute with a sensible default::

        class MyProvider(TracingProvider):
            endpoint: str = ""
            _timeout: float = 30.0

    2. Users override it at call-site::

        provider = MyProvider.configured(endpoint="http://...", _timeout=5.0)

    3. ``get()`` and ``_store()`` read ``cls.endpoint``, ``cls._timeout``, etc.

    **Attaching exporters**

    Pass one or more ``Exporter`` instances via ``_exporters`` to forward
    traces to write-only sinks (OTel, Langfuse, Datadog, etc.) after the
    primary storage has been written::

        provider = JsonlTracingProvider.configured(
            path=Path("traces.jsonl"),
            _exporters=[OTelExporter(endpoint="http://...")],
        )

    Exporter exceptions are silenced so they never break a run.

    **Implementing a custom provider**

    Subclass ``TracingProvider``, declare any class-level attributes your
    implementation needs, and implement ``get()`` and ``_store()``::

        class MyProvider(TracingProvider):
            endpoint: str = ""

            @classmethod
            async def get(cls, run_context):
                # Return the parent run's Trace, or None
                ...

            @classmethod
            async def _store(cls, run_context):
                # Persist run_context._trace
                ...

    See ``JsonlTracingProvider`` for a reference implementation.
    """

    _exporters: list[Exporter] = []

    durable: bool = True
    """Whether what this provider stores outlives the process that stored it (see **Durability**)."""

    _trace_redactor: Callable[[Any], Any] | None = None
    """Optional redactor applied to every span's serialized surfaces (input/output/
    memory dumps, error, metadata) before ``_store()`` and before exporters fire.
    Attach via ``configured(_trace_redactor=timbal.guardrails.trace_redactor(...))``.
    Runs on span copies — the live run is never mutated. Note that resumed sessions
    load memory from stored traces, so chained turns see the redacted history."""

    durability: str | None = None
    """``"sync"``: every save is awaited. ``"buffered"``: a save while the run is still going is stored in
    the background, coalesced, and the run waits only at its end and at other barriers (see
    :mod:`timbal.state.tracing.uploads`). ``"end"``: saves while the run is going are skipped; only its end
    and other barriers store. ``None`` reads ``TIMBAL_TRACE_DURABILITY``, else :attr:`default_durability`."""

    default_durability: str = "sync"
    """The mode when neither :attr:`durability` nor ``TIMBAL_TRACE_DURABILITY`` sets one."""

    overlapping_saves: bool = False
    """Whether ``sync`` saves of one run may be on their way at once. False: :meth:`put` is called for one
    of them at a time, so a snapshot ``_store`` took earlier never lands after a later one (the end of the
    root run and the end of background work that outlives it are two saves, and so are parallel calls that
    end together); a save that waited behind another is skipped when a ``put`` that began after it was asked
    for has returned. True for a provider that keeps that order itself or has none to keep: the platform
    provider sends one request per run at a time and folds the saves asked for meanwhile into the next, the
    in-memory one stores the trace in the step that copies it. A subclass of either whose ``_store`` copies
    the trace and then awaits sets it back to False. Not while exporters are attached (``_exporters``): they
    are awaited in :meth:`put`, and their exports are ordered by the queue like any other write.

    What this does not cover: a ``put`` whose caller is cancelled returns at once, and the next save starts.
    A provider whose write goes on without its caller (a worker thread, a shielded request) has to drop it
    itself once a later save has landed, as ``SqliteTracingProvider`` does. And the queue is one event loop's:
    a save of the run from another loop goes straight to :meth:`put`, ordered only by a provider that orders
    its own writes, as ``SqliteTracingProvider`` does."""

    flush_interval_s: float | None = None
    """Buffered mode: the least time between the starts of two background saves of one run. ``None`` reads
    ``TIMBAL_TRACE_FLUSH_INTERVAL_MS``, else 0.5 s."""

    max_lag_s: float | None = None
    """Buffered mode: how old a run's oldest unsaved change may get before its saves are awaited again
    (uploads failing or falling behind). ``None`` reads ``TIMBAL_TRACE_MAX_LAG_S``, else 30 s."""

    store_before_acting: bool = False
    """Buffered mode: an agent stores the run before running a tool batch that is not all read-only, so a
    crash between a call and its effects never leaves the effects with no record of the call (crash
    recovery reads it). One awaited save per such batch. ``ChatSession`` turns it on for the buffered
    providers it configures."""

    @classmethod
    def configured(cls, **kwargs: Any) -> type["TracingProvider"]:
        """Return a configured subclass with the given class-level attributes.

        Creates a new subclass with the specified attributes set at the class
        level. The original class is never mutated, so multiple independent
        configurations can coexist safely.

        Args:
            **kwargs: Class-level attributes to set on the new subclass.
                      What attributes are valid depends on the provider — see
                      the provider's class docstring for the full list.
                      ``path`` is the public alias of ``_path`` for file-backed
                      providers. Pass ``_exporters=[...]`` to attach write-only sinks.

        Returns:
            A new subclass of this provider with the given attributes applied.
        """
        if "path" in kwargs:
            if "_path" in kwargs:
                raise TypeError(f"{cls.__name__}.configured() received both path and _path")
            path = kwargs.pop("path")
            kwargs["_path"] = path if isinstance(path, Path) else Path(path)
        return type(cls.__name__, (cls,), kwargs)

    @classmethod
    @abstractmethod
    async def get(cls, run_context: "RunContext") -> Trace | None:
        """Retrieve the parent run's trace for session chaining.

        Called at the start of a run when ``run_context.parent_id`` is set.
        Should return the ``Trace`` from the parent run, or ``None`` if not
        found or if session chaining is not supported by this provider.

        Set ``Trace.parent_id`` to the run the returned one continued from when
        it is stored: an agent whose previous turn ended before it assembled its
        memory continues from the turn before that one. Without it, that agent
        starts over from the previous turn's prompt alone.

        Return the spans in the order they started (the order the run's trace
        holds them): a durable chat session's recovery reads a tool span as the
        call of the model call before it, which tells apart calls that share an
        id (``ChatSession``, ``_tool_calls``).

        Args:
            run_context: The current run context. Use ``run_context.parent_id``
                         to look up the parent run.

        Returns:
            The parent run's Trace, or None.
        """
        pass

    @classmethod
    async def get_strict(cls, run_context: "RunContext") -> Trace | None:
        """:meth:`get`, except that a failed read raises: ``None`` means the run is not stored.

        For callers that must not take an unreadable run for a missing one (a
        chat session continuing a run that may be waiting for an approval).
        The built-in providers implement it; the default calls :meth:`get`,
        so a provider whose ``get`` returns ``None`` on errors cannot tell.
        """
        return await cls.get(run_context)

    @classmethod
    async def put(cls, run_context: "RunContext") -> None:
        """Persist the completed run's trace and fire all attached exporters.

        Called at the end of every run (in a finally block — always executes).
        Calls ``_store()`` first, then calls each exporter in ``_exporters``
        in order. Exporter exceptions are silenced so they never break a run.

        A ``_trace_redactor`` that raises fails the save before anything is stored or
        exported, with a :class:`TraceRedactionError` that does not carry its message.

        Args:
            run_context: The current run context. Persist ``run_context._trace``
                         keyed by ``run_context.id``.
        """
        if cls._trace_redactor is not None:
            trace = _redacted_or_refused(run_context._trace, cls._trace_redactor, _as_made(run_context))
            run_context = _RedactedRunContextView(run_context, trace)
        await cls._store(run_context)
        for exporter in cls._exporters:
            try:
                await exporter.export(run_context)
            except Exception:
                pass

    @classmethod
    async def claim_approval(cls, parent_id: str | None, approval_id: str, run_id: str) -> bool:
        """Atomically claim an approval resolution before executing it.

        Durable providers override this to prevent two workers from resuming
        the same pending approval and executing the gated handler twice. The
        claim key is ``(parent_id, approval_id)`` because duplicate-resume
        races are about multiple child runs consuming the same parent gate.

        The default is permissive so existing custom tracing providers keep
        working, but they do not get duplicate-resume protection until they
        implement this method.
        """
        _ = (parent_id, approval_id, run_id)
        return True

    @classmethod
    async def release_approval(cls, parent_id: str | None, approval_id: str, run_id: str) -> None:
        """Let go of a claim :meth:`claim_approval` gave ``run_id``, which that run has not acted on.

        A run that resumes calls whose arguments a store changed claims each call's answers together, before any
        gate runs, and lets go of those it took when it loses another or a claim fails, so the card stays free for
        the run that does act on it. A claim another run holds is left alone. The default keeps no claims, so there
        is nothing to let go of; a provider that overrides :meth:`claim_approval` should override this as well.
        """
        _ = (parent_id, approval_id, run_id)

    @classmethod
    @abstractmethod
    async def _store(cls, run_context: "RunContext") -> None:
        """Persist the completed run's trace (provider-specific storage).

        Implement this in your provider subclass. Called by ``put()`` before
        exporters are fired.

        Args:
            run_context: The current run context. Persist ``run_context._trace``
                         keyed by ``run_context.id``.
        """
        pass
