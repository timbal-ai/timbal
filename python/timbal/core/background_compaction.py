"""Ownership of background history compaction.

At each turn boundary check for an existing result before starting work. A task owns the working
copy and any synchronous workers it started. Cancelling the task does not stop a running thread.
The run keeps its place in the session until that thread returns.

A successor can take the result as soon as it exists, even during the final trace write.
The session carries the same record across processes. Only the successor's copy is consumed.
"""

import asyncio
import contextlib
import copy
import hashlib
import json
import marshal
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog

from ..types.content import FileContent, TextContent, ToolResultContent, ToolUseContent
from ..types.message import Message
from ..utils.serialization import _same_dump, dump, invalidate_message_dump_caches
from .attachment_limit import copy_history_files, track_history_file

if TYPE_CHECKING:
    from .agent import Agent

logger = structlog.get_logger("timbal.core.agent")

# Session data key: per agent path, the compaction a turn prepared for the next one (memory_compaction_prepare_ratio).
_PREPARED_KEY = "__prepared_compaction"
# (run_id, agent path) -> the compaction that run prepares for the next turn, until the run is stored again with it.
_PREPARING: "dict[tuple[str, str], _Handoff]" = {}


@dataclass(eq=False)
class _Handoff:
    """A turn's compaction for the next one, on its way.

    ``record`` resolves as soon as the result exists (None: nothing to hand on): what a turn in this process
    takes, whatever the store is doing. ``stored`` ends once the run was stored again with it: what a turn that
    reads the trace finds. The entry stays in ``_PREPARING`` until then."""

    record: "asyncio.Future"
    stored: "asyncio.Future | None" = None
    # True for one that hands on nothing by construction: it only says a strategy of a dropped compaction is
    # still on its worker thread. It keeps another background compaction from starting; nothing waits for it.
    nothing: bool = False

    # Only for a direct, in-process handoff. A provider returning another history (including
    # a redacted copy) always goes through the stored fingerprint.
    local: tuple[list[Message], list, str] | None = field(default=None, repr=False)

    async def claim(self, run_context: Any, path: str) -> dict | None:
        """Wait for the result, not the write. A cancelled waiter leaves the producer alone."""
        record = None
        with contextlib.suppress(Exception):
            record = await asyncio.shield(self.record)
        # Another reader can finish during the wait. Claim once per successor and agent path.
        taken = run_context.__dict__.setdefault("_taken_handoffs", set())
        if path in taken:
            return None
        taken.add(path)
        run_context.__dict__.get("_unwaited_handoffs", {}).pop(path, None)
        return record


async def covers(memory: list, record: dict, handoff: _Handoff | None) -> bool:
    """Check the live prefix when available. Otherwise verify the serialized history from the store."""
    if handoff is not None and handoff.local is not None and handoff.local[0] is memory:
        _, saved, digest = handoff.local
        if record.get("covered") != len(saved) or record.get("fingerprint") != digest:
            return False
        if matches_prefix(memory, saved):
            return True
        invalidate_message_dump_caches(memory)
        return False

    covered = record.get("covered", 0)
    if len(memory) < covered:
        return False
    prefix = memory[:covered]
    # A provider may mix stored dictionaries and live messages. Hash the current fields of
    # every live entry, avoiding two extra encodings of the same tool arguments and results.
    digest = record.get("fingerprint")
    for i, message in enumerate(prefix):
        prefix[i] = _live_fields(message) if isinstance(message, Message) else await dump(message)
    try:
        if _fingerprint(prefix, default=None) == digest:
            return True
    except (TypeError, ValueError):
        pass
    # Attachments need asynchronous I/O. Normalization (e.g. float rounding) can also make
    # the stored form differ. A stale cache must not mask an edit when we check that form.
    original = memory[:covered]
    invalidate_message_dump_caches(original)
    return _fingerprint(await dump(original)) == digest


def _live_fields(message: Message) -> dict:
    blocks = message.content
    cached = message._cached_dump
    if (
        cached is not None
        and len(blocks) == 1
        and message._cached_dump_len == 1
        and type(blocks[0]) is TextContent
        and message._metadata is None
        and cached["content"][0] == blocks[0].__dict__
    ):
        return cached
    data = {"role": message.role, "content": _blocks(blocks)}
    if message.stop_reason is not None:
        data["stop_reason"] = message.stop_reason
    if message.metadata:
        data["metadata"] = dict(message.metadata)
    return data


def _blocks(blocks: list) -> list:
    return [
        {**vars(block), "content": [vars(item) for item in block.content]}
        if isinstance(block, ToolResultContent)
        else vars(block)
        for block in blocks
    ]


def _freeze(fields: list) -> bytes | list:
    """Compare local values only. Format 2 preserves scalar types without tracking shared references.
    These bytes never enter a trace and are never decoded. Files and other objects stay structural."""
    try:
        return marshal.dumps(fields, 2)
    except (ValueError, TypeError, RecursionError):
        return fields


def _state(message: Message) -> tuple | bytes | list:
    """Read live fields without using a cached dump or serializing an attachment."""
    blocks = message.content
    if len(blocks) == 1 and type(blocks[0]) is TextContent and not message.metadata:
        text = blocks[0]
        return message.role, message.stop_reason, text.type, text.text, text.phase
    return _freeze([message.role, message.stop_reason, _blocks(blocks), dict(message.metadata)])


def remember(message: Message) -> tuple[Message, tuple | bytes | list]:
    """The original message and its values before the compactor or a hook can edit either copy."""
    state = _state(message)
    return message, copy.deepcopy(state) if isinstance(state, list) else state


def matches_prefix(memory: list[Message], saved: list) -> bool:
    """Check identity and content. Tool inputs distinguish scalar types such as True and 1."""
    if len(memory) < len(saved):
        return False
    for message, (original, state) in zip(memory, saved, strict=False):
        if message is not original:
            return False
        current = _state(message)
        if not isinstance(state, list):
            if current != state:
                return False
        elif not _same_dump(state, current):
            return False
    return True


@dataclass(eq=False)
class _Prepared:
    """Compaction running in the background on a prefix of the history: the messages themselves, so a history
    that changed under it (cut, steered, compacted) is told apart."""

    task: "asyncio.Task"
    prefix: list
    utilization: float | None
    # Finished with nothing to swap in: kept so the same prefix is not compacted again until the history grows.
    futile: bool = False
    # One per plain-function strategy sent to a worker thread: done when that call has returned. Cancelling
    # ``task`` does not stop a thread, so these say whether the compaction is really over.
    workers: list = field(default_factory=list)

    _source: list = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self._source:
            self._source = [remember(message) for message in self.prefix]

    def intact(self, memory: list) -> bool:
        return matches_prefix(memory, self._source)

    @classmethod
    def start(
        cls, run_compactors: Callable[..., Any], model: str, prefix: list[Message], utilization: float
    ) -> "_Prepared":
        """Give the task its own history. Keep the originals to identify the prefix it covers."""
        source = [remember(message) for message in prefix]
        workers: list = []
        task = asyncio.get_running_loop().create_task(
            run_compactors([_isolated(message) for message in prefix], model, workers=workers)
        )
        task.add_done_callback(_retrieve_result)
        return cls(task=task, prefix=list(prefix), utilization=utilization, workers=workers, _source=source)

    async def record_for(self, current_span: Any, dumped: list, handoff: _Handoff) -> dict | None:
        """Publish only a summary that still covers the messages we gave the worker."""
        await asyncio.wait([self.task])
        if self.task.cancelled() or self.task.exception() is not None:
            return None  # it came to nothing: there is nothing to hand on
        compacted, steps = self.task.result()
        if not _compaction_changed(self.prefix, compacted):
            return None
        summary = await dump(compacted)
        if not self.intact(current_span.memory):
            return None
        digest = _fingerprint(dumped)
        handoff.local = (current_span.memory, self._source, digest)
        return {
            "covered": len(self.prefix),
            "fingerprint": digest,
            "memory": summary,
            "steps": steps,
            "utilization": round(self.utilization, 4),
        }

    def drop(self, run_context: Any, path: str) -> bool:
        """Cancel a prepared compaction that will not be used. True when a strategy of it is still running on a
        worker thread: cancelling does not reach it, so until it returns it is still this session's background
        compaction, and neither this turn nor the one that continues it starts another next to it."""
        self.task.cancel()
        running = [worker for worker in self.workers if not worker.done()]
        if not running:
            return False
        hold_worker(run_context, path, asyncio.gather(*running))
        return True

    def result_for(self, memory: list[Message], run_context: Any, path: str) -> tuple[list[Message], list[dict]] | None:
        """Return a finished compaction joined to the live tail if the prefix still matches."""
        if self.task.cancelled() or self.task.exception() is not None:
            if not self.task.cancelled():
                logger.warning(
                    "Background compaction failed; compacting inline when needed.",
                    path=path,
                    error=str(self.task.exception()),
                )
            return None
        compacted, steps = self.task.result()
        if not self.intact(memory):
            run_context.update_usage("compaction:prepared_stale", 1)
            return None
        if not _compaction_changed(self.prefix, compacted):
            self.futile = True
            return None
        return _join(compacted, memory[len(self.prefix) :]), steps


async def _on_worker_thread(compactor: Any, memory: list, workers: list) -> list:
    """``compactor(memory)`` on a worker thread, for a strategy that is a plain function.

    ``workers`` gets a future that is done once the call has returned. A thread cannot be stopped: when the task
    waiting here is cancelled (the turn pauses, is cut, fails) a call that has begun goes on to its end, and the
    future says when that is. One that had not begun is dropped, and never runs.
    """
    loop = asyncio.get_running_loop()
    returned = loop.create_future()
    lock = threading.Lock()
    began = dropped = False

    def settle() -> None:
        if not returned.done():
            returned.set_result(None)

    def call() -> list:
        nonlocal began
        with lock:
            if dropped:
                return memory
            began = True
        try:
            return compactor(memory)
        finally:
            with contextlib.suppress(RuntimeError):  # the loop is gone: nobody is left to tell
                loop.call_soon_threadsafe(settle)

    workers.append(returned)
    try:
        return await asyncio.to_thread(call)
    except asyncio.CancelledError:
        with lock:
            if not began:
                dropped = True
                settle()
        raise


def _compaction_changed(prefix: list, compacted: list) -> bool:
    """Whether the strategies changed the history: fewer messages, or the same number with different content (a
    strategy such as ``compact_tool_results`` shrinks results in place and rebuilds the messages it keeps).

    Compared structurally, never dumped: dumping a file needs async I/O. Kept content blocks are passed through by
    reference; a block equal in fields but not identical counts as unchanged.
    """
    if len(compacted) != len(prefix):
        return True
    for new, old in zip(compacted, prefix, strict=True):
        if new is old:
            continue
        if new.role != old.role or new.stop_reason != old.stop_reason or dict(new.metadata) != dict(old.metadata):
            return True
        if len(new.content) != len(old.content):
            return True
        if any(x is not y and x != y for x, y in zip(new.content, old.content, strict=True)):
            return True
    return False


def _copy_block(block: Any) -> Any:
    """Copy the mutable fields of common blocks. Subclasses can have more fields to isolate."""
    if type(block) is TextContent:
        return block.model_copy()
    if type(block) is ToolResultContent:
        return block.model_copy(update={"content": [_copy_block(item) for item in block.content]})
    if type(block) is ToolUseContent:
        return block.model_copy(update={"input": copy.deepcopy(block.input)})
    return block.model_copy(deep=True)


def _isolated(message: Message) -> Message:
    """A copy a background compaction can change freely: its blocks are copied too (a strategy that edits one in
    place and then fails must not leave the edit in the live history). Files stay shared: copying one keeps it."""
    child = Message(
        role=message.role,
        content=[],
        stop_reason=message.stop_reason,
        metadata=copy.deepcopy(dict(message.metadata)) if message.metadata else None,
    )
    for block in message.content:
        child.content.append(_copy_block(block))
        if isinstance(block, FileContent):
            copy_history_files(message, child)
    return child


def isolated_history(message: Message) -> Message:
    """Only the immutable serialized snapshot is shared. A resolver or compactor can edit the live copy."""
    child = _isolated(message)
    child._cached_dump, child._cached_dump_len = message._cached_dump, message._cached_dump_len
    return child


def _predecessors_handoff(run_context: Any, path: str) -> "_Handoff | None":
    """The compaction the turn this one continues prepared for it, while this turn can still use it: on its way
    in this process (running, or there and not stored yet), or held by this turn since it started without
    waiting for it (its run may be stored and gone from ``_PREPARING`` by now). None once this turn took it, or
    once it came to nothing. One background compaction per session: nothing starts another next to it, and a
    turn that ends first takes it on for the next."""
    parent_id = getattr(run_context, "parent_id", None)
    if not parent_id or path in run_context.__dict__.get("_taken_handoffs", ()):
        return None
    handoff = _PREPARING.get((parent_id, path))
    if handoff is None:
        unwaited = deferred(run_context, path)
        handoff = unwaited.handoff if unwaited is not None else None
    if handoff is not None and handoff.record.done():
        record = handoff.record
        if record.cancelled() or record.exception() is not None or not isinstance(record.result(), dict):
            return None  # it produced nothing to take
    return handoff


def _retrieve_result(task: "asyncio.Task") -> None:
    if not task.cancelled():
        task.exception()


def _fingerprint(dumped: list, *, default: Any = str) -> str:
    """The stored form of a history prefix, hashed: the turn after reads it back from the trace and compares."""
    raw = json.dumps(dumped, sort_keys=True, default=default, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _join(head: list, tail: list) -> list:
    """``head + tail``, folding two assistant messages at the seam into one (providers want alternation)."""
    if head and tail and head[-1].role == "assistant" and tail[0].role == "assistant":
        merged = Message(
            role="assistant", content=[*head[-1].content, *tail[0].content], stop_reason=tail[0].stop_reason
        )
        return [*head[:-1], merged, *tail[1:]]
    return [*head, *tail]


def hold_worker(run_context: Any, path: str, until: "asyncio.Future") -> None:
    """Keep an entry under this run until ``until`` is done, as a handoff that hands on nothing
    (``_Handoff.nothing``): the turn continuing this one sees a background compaction on its way and starts
    none, but does not wait for it, since no result will come of it."""
    key = (run_context.id, path)
    previous = _PREPARING.get(key)
    if previous is not None and previous.record is until:
        return
    handoff = _Handoff(record=until, stored=until, nothing=True)

    def over(_until: Any) -> None:
        if _PREPARING.get(key) is handoff:
            del _PREPARING[key]

    until.add_done_callback(over)
    _PREPARING[key] = handoff


@dataclass
class _Deferred:
    """A turn that could start without waiting may need its predecessor's summary later."""

    handoff: _Handoff
    stored_memory: list
    loaded: list[Message]
    # Repair can insert messages and cleaning can replace or drop them. Only replace what
    # the turn still holds of the original prefix, and only if it has not changed since.
    cleaned: dict[int, tuple] = field(default_factory=dict)

    def track(self, original: Message, cleaned: Message) -> None:
        self.cleaned[id(original)] = remember(cleaned)

    async def take(self, run_context: Any, path: str, span: Any) -> tuple[list[Message], dict | None]:
        record = await self.handoff.claim(run_context, path)
        # Read the current history after waiting. Only the cleaned part of the prefix is still here.
        memory = span.memory
        covered = record.get("covered", 0) if isinstance(record, dict) else 0
        if not covered:
            return memory, None
        held = [self.cleaned[id(m)] for m in self.loaded[:covered] if id(m) in self.cleaned]
        if len(self.loaded) < covered or not matches_prefix(memory, held):
            run_context.update_usage("compaction:prepared_stale", 1)
            return memory, None
        return await _adopt(run_context, self.stored_memory, memory, record, self.handoff, len(held))


def deferred(run_context: Any, path: str) -> _Deferred | None:
    return run_context.__dict__.get("_unwaited_handoffs", {}).get(path)


def defer(run_context: Any, path: str, handoff: _Handoff, stored: list, loaded: list[Message]) -> None:
    run_context.__dict__.setdefault("_unwaited_handoffs", {})[path] = _Deferred(handoff, stored, list(loaded))


def _pop_record(session: dict, path: str) -> dict | None:
    """Remove just this path, even on a direct handoff. Nested session values may be shared."""
    records = session.get(_PREPARED_KEY)
    if not isinstance(records, dict):
        return None
    remaining = dict(records)
    record = remaining.pop(path, None)
    if remaining:
        session[_PREPARED_KEY] = remaining
    else:
        session.pop(_PREPARED_KEY, None)
    return record


async def take(
    run_context: Any, path: str, source: Any, memory: list[Message], handoff: _Handoff | None
) -> tuple[list[Message], dict | None]:
    """Take a result on load. A direct handoff has priority over the record in session data."""
    record = await handoff.claim(run_context, path) if handoff is not None else None
    stored = _pop_record(await run_context.get_session(), path)
    record = record or stored
    if not isinstance(record, dict) or not isinstance(source.memory, list):
        return memory, None
    return await _adopt(run_context, source.memory, memory, record, handoff, record.get("covered", 0))


async def _adopt(
    run_context: Any, stored: list, memory: list[Message], record: dict, handoff: _Handoff | None, replace: int
) -> tuple[list[Message], dict | None]:
    """Validate the stored prefix and keep the live tail the model has yet to see."""
    if not await covers(stored, record, handoff):
        run_context.update_usage("compaction:prepared_stale", 1)
        return memory, None
    compacted = [Message.validate(message, from_history=True) for message in record["memory"]]
    # A deferred handoff can replace history after the turn has already assembled its first request.
    for message in compacted:
        for part in message.content:
            if isinstance(part, FileContent):
                track_history_file(run_context, message, part.file)
    return _join(compacted, memory[replace:]), record


def publish(run_context: Any, path: str, span: Any, prepared: _Prepared) -> None:
    """Save a new summary against the serialized prefix captured at the end of the turn."""
    dumped = (getattr(span, "_memory_dump", None) or [])[: len(prepared.prefix)]
    if len(dumped) != len(prepared.prefix):
        prepared.drop(run_context, path)
        return
    _schedule(run_context, path, lambda handoff: prepared.record_for(span, dumped, handoff))


def forward(run_context: Any, path: str, span: Any) -> bool:
    """Continue an earlier preparation instead of starting another for nearly the same history."""
    predecessor = _predecessors_handoff(run_context, path)
    if predecessor is None:
        return False
    if predecessor.nothing:
        hold_worker(run_context, path, predecessor.record)
        return True

    dumped = list(getattr(span, "_memory_dump", None) or [])

    def matching(record: dict | None) -> dict | None:
        covered = record.get("covered", 0) if isinstance(record, dict) else 0
        if not covered or len(dumped) < covered or _fingerprint(dumped[:covered]) != record.get("fingerprint"):
            return None
        return record

    # If already stale, give the caller a chance to start its own preparation.
    if predecessor.record.done() and matching(predecessor.record.result()) is None:
        return False

    async def inherited(_handoff: _Handoff) -> dict | None:
        return matching(await asyncio.shield(predecessor.record))

    _schedule(run_context, path, inherited)
    return True


def _schedule(run_context: Any, path: str, produce: Callable[[_Handoff], Awaitable[dict | None]]) -> None:
    """Make the result available before the final trace write. Keep the entry until that write ends."""
    key = (run_context.id, path)
    run_context._live_background += 1
    handoff = _Handoff(record=asyncio.get_running_loop().create_future())

    async def finish() -> None:
        record = None
        try:
            record = await produce(handoff)
            if record is not None:
                session = await run_context.get_session()
                session[_PREPARED_KEY] = {**(session.get(_PREPARED_KEY) or {}), path: record}
                run_context.update_usage("compaction:prepared", 1)
        except Exception as e:
            record = None
            logger.warning("Background compaction for the next turn failed.", path=path, error=str(e))
        finally:
            if not handoff.record.done():
                handoff.record.set_result(record)
            try:
                await run_context._end_background_work()
            finally:
                if _PREPARING.get(key) is handoff:
                    del _PREPARING[key]

    handoff.stored = asyncio.get_running_loop().create_task(finish())
    _PREPARING[key] = handoff


def swap_prepared(agent: "Agent", current_span: Any, prepared: "_Prepared", run_context: Any) -> bool:
    result = prepared.result_for(current_span.memory, run_context, agent._path)
    if result is None:
        return False
    current_span.memory, steps = result
    agent._record_compaction(current_span, prepared.utilization, steps, background=True)
    run_context.update_usage("compaction:background", 1)
    return True


async def take_prepared(
    agent: "Agent", run_context: Any, source: Any, memory: list[Message], model: str, incoming: list[Message]
) -> tuple[list[Message], dict | None]:
    """Take a matching record at turn start. Include the prompt when deciding whether to wait.

    Below the hard limit a pending result can be deferred until a later step.
    """
    handoff = _PREPARING.get((run_context.parent_id, agent._path))
    if handoff is not None and handoff.nothing:
        handoff = None
    if handoff is not None and not handoff.record.done():
        measurement = (source.metadata or {}).get("context_measurement") if source is not None else None
        utilization = agent._context_utilization(model, [*memory, *incoming], measurement)
        if utilization is not None and utilization < agent.memory_compaction_ratio:
            if isinstance(source.memory, list):
                defer(run_context, agent._path, handoff, source.memory, memory)
            handoff = None
    memory, record = await take(run_context, agent._path, source, memory, handoff)
    if record is not None:
        run_context.update_usage("compaction:background", 1)
    return memory, record


def prepare_for_next_turn(agent: "Agent", current_span: Any, run_context: Any, prepared: "_Prepared | None") -> None:
    """At turn end, publish the current task, forward an earlier one or start one if needed."""
    memory = current_span.memory
    if prepared is not None and not prepared.intact(memory):
        if prepared.drop(run_context, agent._path):
            return  # its strategy is still running on a thread: nothing new until it is back
        prepared = None
    if prepared is not None and prepared.futile:
        if len(memory) <= len(prepared.prefix):
            return  # the whole history compacts to nothing
        prepared = None
    if prepared is None:
        utilization = agent._context_utilization(
            agent._span_model(current_span), memory, current_span.metadata.get("context_measurement")
        )
        if utilization is None or utilization < agent.memory_compaction_prepare_ratio:
            return
        # At the hard limit a successor still waits for an existing summary. Without one it compacts inline.
        if forward(run_context, agent._path, current_span):
            return
        if utilization >= agent.memory_compaction_ratio:
            return
        prepared = agent._prepare_compaction(current_span, memory, utilization)
    publish(run_context, agent._path, current_span, prepared)


async def take_predecessors(agent: "Agent", span: Any, run_context: Any, measurement: dict | None) -> bool:
    """Take a deferred result only at the hard limit, including an unknown window."""
    pending = deferred(run_context, agent._path)
    if pending is None:
        return False
    if agent.memory_compaction_ratio > 0.0:
        utilization = agent._context_utilization(agent._span_model(span), span.memory, measurement)
        if utilization is not None and utilization < agent.memory_compaction_ratio:
            return False
    memory, record = await pending.take(run_context, agent._path, span)
    if record is None:
        return False
    span.memory = memory
    record_prepared(agent, span, run_context, record)
    run_context.update_usage("compaction:background", 1)
    return True


def record_prepared(agent: "Agent", span: Any, run_context: Any, record: dict) -> None:
    """Credit the same producing turn whether the summary was taken on load or between steps."""
    agent._record_compaction(
        span,
        record.get("utilization"),
        record.get("steps") or [],
        background=True,
        prepared_by=run_context.parent_id,
    )
