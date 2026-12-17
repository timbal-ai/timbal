from copy import copy
from operator import attrgetter
from typing import Any, ClassVar

from ..._slots import SlotModel, dump_value


class _SpanState:
    """Only spans with history, errors, replay state or extra fields need this storage."""

    __slots__ = ("memory", "session", "error", "_extra", "_reapproval") + (
        "_memory_dump",
        "_prev_memory_dump",
        "_session_dump",
        "_arguments_invalid",  # Validation failed before the handler ran.
        "_workflow_lossy",  # A workflow cannot reuse this serialized value on resume.
        "_parent_read",  # Record and peer send IDs read from the paused turn.
    )

    def __init__(self, extra=None, error=None, memory=None, session=None) -> None:
        self._extra, self.error, self.memory, self.session, self._reapproval = extra, error, memory, session, None


class _NoState:
    """Immutable defaults for ordinary calls. A first write allocates private state."""

    __slots__ = ()
    memory = session = error = _extra = _reapproval = None


_EMPTY = _NoState()


def _optional(name: str) -> property:
    """Forward a rarely written field without allocating storage when it is read."""

    def write(span, value):
        if isinstance(span._state, _NoState):
            object.__setattr__(span, "_state", _SpanState())
        setattr(span._state, name, value)

    return property(attrgetter(f"_state.{name}"), write)


class Span(SlotModel):
    """A single runnable invocation inside a run's trace.

    Plain ``__slots__`` class (constructed once per runnable call — hot path).
    Preserves the old pydantic surface:

    - ``model_dump()`` with ``elapsed`` included and ``input``/``output``/
      ``memory``/``session`` replaced by their dumped versions when available.
    - ``runnable``/``memory``/``session`` excluded from dumps (``memory`` and
      ``session`` only appear via their ``_*_dump`` counterparts).
    - Tolerant construction from serialized records: unknown keys are kept and
      re-emitted on dump (old ``extra="allow"``), ``elapsed`` is recomputed.
    - ``status`` is stored as-is: a live span holds a ``RunStatus``; a span
      reloaded from a provider keeps the plain dict (intentional).
    """

    _CALL = ("path", "call_id", "parent_call_id", "t0", "t1", "input", "status", "output")
    _DETAILS = ("usage", "metadata")
    _FIELDS = _CALL + ("error",) + _DETAILS
    # Keep common fields on every span, including the tool binding and per-call event sink.
    __slots__ = (
        _CALL
        + _DETAILS
        + ("runnable", "_input_dump", "_output_dump", "_binding", "_emit_sink", "_trace_view", "_state")
    )

    # pydantic-compat: evals introspect Span.model_fields.keys() to know which
    # names address span properties (includes non-serialized fields).
    model_fields: ClassVar[dict[str, None]] = dict.fromkeys(_FIELDS + ("runnable", "memory", "session"))

    def __init__(
        self,
        *,
        path: str,
        call_id: str,
        t0: int,
        parent_call_id: str | None = None,
        t1: int | None = None,
        input: Any = None,
        status: Any = None,
        output: Any = None,
        error: Any = None,
        usage: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
        runnable: Any = None,
        memory: Any = None,
        session: Any = None,
        **extra: Any,
    ) -> None:
        put = super().__setattr__ if type(self) is Span else self.__setattr__
        # Unknown keys from storage remain data. They cannot install private replay state.
        extra.pop("elapsed", None)
        state = _EMPTY
        if extra or error is not None or memory is not None or session is not None:
            state = _SpanState(extra or None, error, memory, session)
        put("_state", state)
        put("_emit_sink", None)
        put("path", path)
        """The path of the runnable."""
        put("call_id", call_id)
        """The call id of the runnable."""
        put("parent_call_id", parent_call_id)
        """The parent call id of the runnable."""
        put("t0", t0)
        """The start time of the runnable."""
        put("t1", t1)
        """The end time of the runnable. Will be None if the runnable has not yet completed."""
        put("input", input)
        """The input of the runnable."""
        put("status", status)
        """The status of the runnable."""
        put("output", output)
        """The output of the runnable."""
        put("usage", usage if usage is not None else {})
        """The usage of the runnable."""
        put("metadata", metadata if metadata is not None else {})
        """Flexible metadata storage for run-specific metrics and data."""
        # Restrict the stored view before validation or approval can stop a call.
        put("_trace_view", getattr(runnable, "__dict__", {}).get("_trace_view"))
        put("runnable", runnable)
        """A reference to the runnable being executed. Excluded from dumps.
        Will be None when initializing traces from serialized data."""
        if type(self) is not Span:
            self.error, self.memory, self.session, self._reapproval = error, memory, session, None

    @property
    def elapsed(self) -> int | None:
        """The elapsed time in milliseconds (t1 - t0). None if span is not yet completed."""
        return None if self.t1 is None else self.t1 - self.t0

    def __getstate__(self):
        # A shallow copy shares the field values, but reassigning one must still be local to that span.
        attrs, slots = super().__getstate__()
        if isinstance(self._state, _SpanState):
            slots["_state"] = copy(self._state)
        return attrs, slots

    # Only the first five default to None. Unset snapshots and replay flags must still fail hasattr().
    memory = _optional("memory")
    session = _optional("session")
    error = _optional("error")
    _reapproval = _optional("_reapproval")
    _extra = _optional("_extra")
    _memory_dump = _optional("_memory_dump")
    _prev_memory_dump = _optional("_prev_memory_dump")
    _session_dump = _optional("_session_dump")
    _parent_read = _optional("_parent_read")
    _arguments_invalid = _optional("_arguments_invalid")
    _workflow_lossy = _optional("_workflow_lossy")

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and (extra := self._extra) and name in extra:
            return extra[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        try:
            object.__setattr__(self, name, value)
        except AttributeError:
            if name.startswith("_"):
                raise
            if self._extra is None:
                self._extra = {name: value}
            else:
                self._extra[name] = value

    def model_dump(self, mode: str = "python", **_kwargs: Any) -> dict[str, Any]:
        """Serialize the span, preferring the dumped versions of input/output/memory/session."""
        if self._trace_view is not None:
            return self._trace_view(self).model_dump(mode=mode)
        data: dict[str, Any] = {}
        for field in self._FIELDS:
            if field == "input" and hasattr(self, "_input_dump"):
                data[field] = self._input_dump
            elif field == "output" and hasattr(self, "_output_dump"):
                data[field] = self._output_dump
            else:
                data[field] = dump_value(getattr(self, field), mode)
            if field == "t1":
                data["elapsed"] = self.elapsed
        if extra := self._extra:
            data.update(extra)
        if hasattr(self, "_memory_dump"):
            data["memory"] = self._memory_dump
        elif getattr(self.runnable, "_dumps_memory", False):
            # An agent that has not assembled its memory (yet): the key still marks it as a span resuming
            # reads, for stores that keep only those (the platform's resume projection).
            data["memory"] = None
        if hasattr(self, "_session_dump"):
            data["session"] = self._session_dump
        return data
