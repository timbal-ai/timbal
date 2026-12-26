import asyncio
import contextvars
import json
import math
from ast import literal_eval
from collections.abc import AsyncGenerator, Generator, Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_json

if TYPE_CHECKING:
    from ..state.tracing.span import Span
    from ..types.message import Message


def _plain_json(value: Any, floats: Iterator[int]) -> bool:
    # Only use the fast encoder for values with identical JSON on the wire.
    # In particular, keep HTTPX's float formatting and non-finite value rejection.
    kind = type(value)
    if value is None or kind is str or kind is bool:
        return True
    if kind is int:
        return value.bit_length() <= 63
    if kind is float:
        # The encoders can spell the same exponent differently. Bound the
        # per-value checks so numeric arrays fall back to json.dumps quickly.
        return next(floats, None) is not None and math.isfinite(value) and to_json(value) == repr(value).encode()
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str or not _plain_json(item, floats):
                return False
        return True
    if kind is list:
        for item in value:
            if not _plain_json(item, floats):
                return False
        return True
    return False


def compact_json_bytes(value: Any, *, max_floats: int = 0) -> bytes | None:
    """Match compact UTF-8 json.dumps exactly, or leave encoding to the caller."""
    try:
        if _plain_json(value, iter(range(max_floats))):
            return to_json(value)
    except (ValueError, RecursionError):
        pass
    return None


def json_response_carries(value: Any) -> bool:
    """Whether a JSON response can carry ``value`` as the server writes one (Starlette's ``JSONResponse``: no
    NaN or Infinity, UTF-8, so no lone surrogate). The JSON a request is parsed from lets both through
    (``json.loads`` reads ``NaN`` and ``"\\ud800"``), so what a run echoes back must be checked before it starts."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):  # (UnicodeEncodeError is a ValueError)
        return False
    return True


def safe_is_nan(value: Any) -> bool:
    """Utility function to check if a value is NaN or NA-like."""
    if value is None:
        return True
    # Catch NA sentinel types (e.g. NAType from numpy or similar libraries).
    if type(value).__name__ == "NAType":
        return True
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Cached type references (lazy-loaded once to avoid per-call import overhead)
# ---------------------------------------------------------------------------
_File = None
_Message = None
_FileContent = None
_Runnable = None
_Tool = None


def _ensure_types():
    global _File, _Message, _FileContent, _Runnable, _Tool
    if _File is None:
        from ..core.runnable import Runnable
        from ..core.tool import Tool
        from ..types.content.file import FileContent
        from ..types.file import File
        from ..types.message import Message

        _File = File
        _Message = Message
        _FileContent = FileContent
        _Runnable = Runnable
        _Tool = Tool


# A reused exception would retain every file and its caller via chained tracebacks.
class _NeedsAsync(Exception):
    """Sentinel: value tree contains a File that requires async I/O."""


# ---------------------------------------------------------------------------
# Sync fast path — zero asyncio overhead for the 99% case (no File objects)
# ---------------------------------------------------------------------------

# Primitive types that are always JSON-safe and need zero processing
_PASSTHROUGH_TYPES = (int, str, bool, type(None))


@cache
def _tool_schema_adapter() -> TypeAdapter:
    return TypeAdapter(list[dict[str, Any]])


@cache
def _tool_list_adapter() -> TypeAdapter:
    from ..core.tool import Tool

    return TypeAdapter(list[Tool])


def _cache_message(value: "Message", result: dict, length: int, cache: bool = True) -> dict:
    """Finish the same snapshot whether or not a content block required async I/O."""
    if value.stop_reason is not None:
        result["stop_reason"] = value.stop_reason
    metadata = value.metadata
    if metadata:
        result["metadata"] = dict(metadata)
    if not cache:
        return result
    object.__setattr__(value, "_cached_dump", result)
    object.__setattr__(value, "_cached_dump_len", length)
    return result


def _dump_sync(value: Any) -> Any:
    # Fast exit for the most common types — no function call overhead
    if isinstance(value, _PASSTHROUGH_TYPES):
        return value

    if isinstance(value, float):
        # safe_is_nan inlined for hot path
        if value != value:  # NaN check: NaN != NaN
            return None
        if not value.is_integer():
            return round(value, 10)
        return value

    if isinstance(value, dict):
        return {k: _dump_sync(v) for k, v in value.items()}

    if isinstance(value, list):
        first = type(value[0]) if type(value) is list and value else None
        if first is not None and first is _Message:
            # As for a single Message, reuse only complete, current snapshots. A cold entry
            # or a mixed list still uses normal dispatch, including asynchronous file I/O.
            return [
                m._cached_dump
                if type(m) is _Message and m._cached_dump is not None and m._cached_dump_len == len(m.content)
                else _dump_sync(m)
                for m in value
            ]
        if first is not None and first is _Tool:
            if len(value) == 1:
                return [value[0].model_dump()]
            if _Tool.model_dump is BaseModel.model_dump:
                # Runnable.serialize returns the cached anthropic_schema. Copy the full list through Pydantic
                # in one pass so each span owns its nested data, without a Python callback per schema.
                try:
                    schemas = [
                        t.__dict__["anthropic_schema"]
                        for t in value
                        if type(t) is _Tool and "model_dump" not in t.__dict__
                    ]
                except KeyError:
                    # At least one schema is still lazy. Let Pydantic build it and handle serialization errors.
                    if all(type(t) is _Tool and "model_dump" not in t.__dict__ for t in value):
                        return _tool_list_adapter().dump_python(value)
                else:
                    if len(schemas) == len(value):
                        return _tool_schema_adapter().dump_python(schemas)
        # A one-block message or tool result needs exactly one list slot in the saved trace.
        return [_dump_sync(value[0])] if first is not None and len(value) == 1 else [_dump_sync(v) for v in value]

    _ensure_types()

    if isinstance(value, _File) or isinstance(value, _FileContent):
        raise _NeedsAsync

    if isinstance(value, _Message):
        # Per-message dump cache: long conversations re-dump the same Message
        # objects several times per turn. Messages are immutable after
        # construction except for in-place content appends, so validate the
        # cache against len(content). The returned dict is a shared read-only
        # snapshot — dump consumers never mutate the inner dicts.
        content = value.content
        if value._cached_dump is not None and value._cached_dump_len == len(content):
            return value._cached_dump
        if type(content) is list and len(content) == 1:
            blocks = [_dump_sync(content[0])]
        else:
            blocks = [_dump_sync(c) for c in content]
        result = {"role": value.role, "content": blocks}
        return _cache_message(value, result, len(content))

    # BaseModel branch comes before the marker probes: failed getattr on a
    # pydantic model raises AttributeError inside pydantic's __getattr__, which
    # is expensive when probing thousands of content items per dump.
    if isinstance(value, BaseModel):
        if isinstance(value, _Runnable):
            return value.model_dump()
        return {k: v if v is None or type(v) is str else _dump_sync(v) for k, v in value.__dict__.items()}

    # Slotted timbal models (events, Span, RunStatus) — plain classes with a
    # class-attribute marker (cheap getattr); no __dict__; use model_dump()
    if getattr(value, "__timbal_serializable__", False):
        return _dump_sync(value.model_dump())

    if isinstance(value, tuple):
        return tuple(_dump_sync(v) for v in value)

    if isinstance(value, Path):
        return value.as_posix()

    if isinstance(value, Exception):
        return {"error_type": type(value).__name__, "message": str(value)}

    # NaN/NA check for non-float types (NA sentinels, np.nan boxed in object, etc.)
    if safe_is_nan(value):
        return None

    return str(value)


# ---------------------------------------------------------------------------
# Async path — only entered when a File object exists in the value tree
# ---------------------------------------------------------------------------


async def _dump_async(value: Any, persist: bool = True) -> Any:
    _ensure_types()

    if isinstance(value, _PASSTHROUGH_TYPES):
        return value

    if isinstance(value, dict):
        keys = list(value)
        items = await asyncio.gather(*(_dump_async(value[k], persist) for k in keys))
        return dict(zip(keys, items, strict=True))

    if isinstance(value, (list, tuple)):  # noqa: UP038
        dumped_items = await asyncio.gather(*[_dump_async(v, persist) for v in value])
        return dumped_items if isinstance(value, list) else tuple(dumped_items)

    if isinstance(value, _File):
        return await value.persist() if persist else value.persisted or str(value)

    if isinstance(value, _FileContent):
        result: dict[str, Any] = {
            "type": value.type,
            "file": await _dump_async(value.file, persist),
        }
        if metadata := getattr(value, "image_generation_call", None):
            result["image_generation_call"] = metadata
        if value.name is not None:
            result["name"] = value.name
        return result

    if isinstance(value, _Message):
        # See _dump_sync: cached, len-validated snapshot. Also caches messages
        # with File content after their (potentially expensive) persist step.
        content = value.content
        if value._cached_dump is not None and value._cached_dump_len == len(content):
            return value._cached_dump
        result = {
            "role": value.role,
            "content": await asyncio.gather(*[_dump_async(c, persist) for c in content]),
        }
        return _cache_message(value, result, len(content), persist)

    # BaseModel before marker probes — see _dump_sync.
    if isinstance(value, BaseModel):
        if isinstance(value, _Runnable):
            return value.model_dump()
        return await _dump_async(value.__dict__, persist)

    # Slotted timbal models (events, Span, RunStatus) — no __dict__; use model_dump()
    if getattr(value, "__timbal_serializable__", False):
        return await _dump_async(value.model_dump(), persist)

    # All remaining leaves use exactly the synchronous representation.
    return _dump_sync(value)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def invalidate_message_dump_caches(value: Any) -> None:
    """Reset the cached dump on any Message reachable in *value* (shallow containers).

    Hooks are allowed to mutate message content in place (e.g. a post_hook
    rewriting the output text); the framework re-dumps afterwards and must not
    serve the pre-mutation cache. Called after post_hook execution.
    """
    _ensure_types()
    if isinstance(value, _Message):
        object.__setattr__(value, "_cached_dump", None)
        object.__setattr__(value, "_cached_dump_len", -1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            invalidate_message_dump_caches(item)
    elif isinstance(value, dict):
        for item in value.values():
            invalidate_message_dump_caches(item)


async def dump(value: Any) -> Any:
    """Dumps all models that live within a nested structure of arbitrary depth.

    Uses a sync fast path for value trees without File objects (zero asyncio overhead).
    Falls back to the async path only when a File requiring I/O is present.
    """
    try:
        return _dump_sync(value)
    except _NeedsAsync:
        pass
    return await _dump_async(value)


async def dump_trace(value: Any) -> Any:
    """Snapshot an input or memory for the trace. Only outputs always need durable file references."""
    try:
        return _dump_sync(value)
    except _NeedsAsync:
        pass
    from ..state import get_run_context

    ctx = get_run_context()
    return await _dump_async(value, persist=ctx is None or ctx._tracing_provider is not None)


class _NotPlainJSON(Exception):
    """The ordinary trace serializer must handle this value."""


def _copy_workflow_json(value: Any) -> Any:
    # Copy exact builtins only. A Counter compares equal to a dict but has different missing-key behavior.
    kind = type(value)
    if kind is str or kind is int or value is None or kind is bool:
        return value
    if kind is dict:
        return {key: _copy_workflow_json(item) for key, item in value.items()}
    if kind is list:
        # Match the single-slot allocation in _dump_sync for one-item lists.
        if len(value) == 1:
            return [_copy_workflow_json(value[0])]
        return [_copy_workflow_json(item) for item in value]
    if kind is float and _dump_sync(value) == value:
        return value
    raise _NotPlainJSON


async def dump_workflow(value: Any, span: "Span", *, output: bool = False) -> Any:
    """Snapshot workflow containers before handlers can mutate them. Keep lossy values traceable."""
    try:
        return _copy_workflow_json(value)
    except _NotPlainJSON:
        span._workflow_lossy = True
    # Preserve the normal file persistence policy and the audit representation on fallback.
    return await (dump(value) if output else dump_trace(value))


def _same_dump(previous: Any, fresh: Any) -> bool:
    """Compare snapshot values, preserving field order and scalar types (e.g. True versus 1 in tool inputs)."""
    # Tool arguments can be deeply nested, and metadata can contain shared containers.
    pending = [(previous, fresh)]
    seen = set()
    while pending:
        old, new = pending.pop()
        if old is new:
            continue
        kind = type(old)
        if kind is not type(new):
            return False
        if kind in (dict, list, tuple):
            if len(old) != len(new):
                return False
            pair = (id(old), id(new))
            if pair in seen:
                continue
            seen.add(pair)
            if kind is dict:
                pending.extend(zip(old.keys(), new.keys(), strict=True))
                old, new = old.values(), new.values()
            pending.extend(zip(old, new, strict=True))
        elif kind is float:
            if old.hex() != new.hex():
                return False
        elif kind not in (str, int) or old != new:
            return False
    return True


async def refresh_message_dumps(messages: list["Message"], previous: Sequence[dict]) -> list[dict]:
    """Serialize possibly edited messages and share unchanged snapshots across turns and child spans."""
    cached = [(message, message._cached_dump) for message in messages]
    invalidate_message_dump_caches(messages)
    refreshed = await dump_trace(messages)
    for i, ((message, old_cache), fresh) in enumerate(zip(cached, refreshed, strict=True)):
        # A replacement may have no cache. A message that moved may still have its own.
        same_position = previous[i] if i < len(previous) else None
        for snapshot in (same_position, old_cache):
            if snapshot is not None and _same_dump(snapshot, fresh):
                refreshed[i] = snapshot
                if message._cached_dump is fresh:
                    message._cached_dump = snapshot
                break
    return refreshed


_GEN_DONE = object()
"""Unique end-of-generator sentinel for sync_to_async_gen. Using None would
silently truncate sync generators that legitimately yield None."""


async def sync_to_async_gen(
    gen: Generator[Any, None, None],
    loop: asyncio.AbstractEventLoop,
    ctx: contextvars.Context,
) -> AsyncGenerator[Any, None]:
    """Auxiliary function to convert a sync generator to an async generator.
    This function also shares the context of the caller to the executor.
    """

    # StopIteration is special in Python. It's used to implement generator protocol and can't
    # be pickled/transferred across threads properly. By catching it explicitly in the executor
    # function and converting it to a sentinel value, we avoid problematic exception propagation.
    def _next():
        try:
            return next(gen)
        except StopIteration:
            return _GEN_DONE

    def _next_with_ctx():
        return ctx.run(_next)

    while True:
        value = await loop.run_in_executor(None, _next_with_ctx)
        if value is _GEN_DONE:
            break
        yield value


def coerce_to_dict(v: Any) -> dict[str, Any]:
    """Utility function to convert LLM outputs into python objects.

    Providers often emit ``null`` / ``"null"`` / ``None`` for tools with no
    parameters (Groq + OpenAI-compatible chat completions). Treat those as ``{}``.
    """
    if v is None:
        return {}
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        stripped = v.strip()
        if not stripped or stripped.lower() in ("null", "none"):
            return {}
        try:
            parsed = json.loads(stripped)
        except Exception:
            try:
                parsed = literal_eval(stripped)
            except Exception as e:
                raise ValueError(f"Cannot coerce value to dict: {v}") from e
        if parsed is None:
            return {}
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"Cannot coerce value to dict: {v}")
    raise ValueError(f"Cannot coerce value to dict: {v}")
