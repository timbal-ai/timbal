"""The calls a paused turn left waiting, as the agent made them, and what a stored copy of the turn says of them.

A run that resumes a paused turn (an approval, a question, a slash command that asks) runs the turn's waiting tool
calls with the arguments it reads back from the tracing provider. A provider with a ``_trace_redactor`` stores them
redacted: run as stored, a call would be asked about again (its approval id hashes its arguments) and, approved
there, run on the placeholder. Three pieces, each with one owner:

- **What the agent made** (:func:`hold`, called by ``Agent._note_pause`` and by nothing else, and only for a run
  whose provider redacts or exports): the calls a pause leaves waiting, as made, by the agent span they were made
  in. In this process only: never stored, never exported. The latest ``_MAX_TURNS`` paused turns, at most
  ``_MAX_BYTES`` of inputs in all, each until a resume has used it (:func:`release`). Emptied in a forked child,
  which then refuses them like any other process. The record says where they are held (``made_in``, the span that
  paused with them), which a record carried onto a later turn keeps.
- **What a store holds** (:func:`mark_stored`, where a provider redacts its copy of a run): the ``as_stored``
  section of the copy's ``paused_calls`` record. For each waiting call, by id and by its place among the calls of
  that id (``calls``): ``None`` where the copy holds it as made (as the resume will read it back), ``True`` where it
  holds another input; and a count of the calls the copy lost (an id or a name changed, a call gone). Ids only, as
  the copy holds them, and written after the copy's redactor ran: nothing it took out comes back. Compared with the
  span as the agent made it, which a provider reads and never writes, also for a provider fed by an exporter (the
  copy it is given is not the baseline). A section the span's own record carries (a record carried onto a later
  turn) is carried on: changed stays changed, lost stays lost. No section when nothing changed: a record is then
  what it always was.
- **What a resume runs** (:func:`stored_as`, :func:`stored_call`, read by the agent's resume, from the record of the
  span whose history it continues and the record its calls are bound by): a call whose input is not the one the
  stored history holds (a caller's own history), or that the copy holds as made, runs as given, through the usual
  checks; one the copy changed is given back as made where this process holds it (to a resume that answers the
  turn), and is not run anywhere else; one the record cannot place is not run. The stored history is read as the
  resume reads it (:func:`stored_inputs`), so a value its loading turns into another (``null`` into ``{}``) is
  still the store's.

Inputs are compared as JSON, the way an approval id hashes them (sorted keys): ``1`` and ``true`` differ.
"""

import copy
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import structlog

from ..utils.serialization import coerce_to_dict

logger = structlog.get_logger("timbal.state.waiting_calls")

# Agent span metadata: what a paused turn leaves for the run that resumes it (Agent._note_pause).
PAUSED_CALLS_KEY = "paused_calls"
# In that record: the call id of the agent span that paused with the calls and holds them (hold). Written only where
# they are held; its absence on a record with no section says the record is as a version before this wrote it
# (Agent's command resume reads the typed text again, as that version did).
MADE_IN_KEY = "made_in"
# In that record, on a stored copy only: what the copy holds of the calls that wait (mark_stored).
AS_STORED_KEY = "as_stored"
# The paused turns held, the latest ones (by when they paused or were last read back), and how much of their inputs
# (their JSON's length) in all. A turn larger than that alone is not held: its changed calls are refused everywhere.
_MAX_TURNS = 1024
_MAX_BYTES = 64 * 1024 * 1024

_LOCK = threading.Lock()
# made_in -> (bytes, call id -> one entry per call of that id, in the order of the turn's last assistant message:
# (tool name, input as made), or None for one that could not be held).
_HELD: OrderedDict[str, tuple[int, dict[str, list[tuple[str, dict] | None]]]] = OrderedDict()
_held_bytes = 0


def _forget_after_fork() -> None:
    """A forked child holds nothing of its parent's: its resumes refuse what they cannot give back, as any other
    process's do (the lock is replaced too, as another thread may have held it at the fork)."""
    global _LOCK, _HELD, _held_bytes
    _LOCK = threading.Lock()
    _HELD = OrderedDict()
    _held_bytes = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_after_fork)


def _drop(made_in: str) -> None:
    """Under ``_LOCK``."""
    global _held_bytes
    dropped = _HELD.pop(made_in, None)
    if dropped is not None:
        _held_bytes -= dropped[0]


def hold(made_in: str, calls: Iterable[Any]) -> None:
    """Hold ``calls`` (``ToolUseContent``), the ones a pause leaves waiting, as made, under the call id of the agent
    span they were made in (``made_in``): written whole, as each note of the pause is. Deep copies: nothing that
    later changes the turn's memory changes what is held."""
    global _held_bytes
    entry: dict[str, list[tuple[str, dict] | None]] = {}
    size = 0
    for call in calls:
        call_id, name, made = getattr(call, "id", None), getattr(call, "name", None), getattr(call, "input", None)
        if not isinstance(call_id, str):
            continue
        try:
            held_as = (name, copy.deepcopy(made)) if isinstance(name, str) and isinstance(made, dict) else None
        except Exception:
            held_as = None  # not copyable: never given back
        if held_as is not None:
            size += len(_canonical(made) or "")
        entry.setdefault(call_id, []).append(held_as)
    too_large = size > _MAX_BYTES
    with _LOCK:
        _drop(made_in)
        if entry and not too_large:
            _HELD[made_in] = (size, entry)
            _held_bytes += size
            while len(_HELD) > _MAX_TURNS or _held_bytes > _MAX_BYTES:
                _drop(next(iter(_HELD)))
    if too_large:
        logger.warning(
            "A paused turn's waiting calls are too large to hold; where the store changes them, they will not run.",
            size=size,
            limit=_MAX_BYTES,
        )


def held(made_in: str | None, call_id: str, occurrence: int, name: str) -> dict | None:
    """A copy of the input the call ``call_id`` (the ``occurrence``-th of that id in its message) was made with,
    when this process holds it and it was made for the tool ``name``; else None."""
    if not isinstance(made_in, str):
        return None
    with _LOCK:
        turn = _HELD.get(made_in)
        if turn is None:
            return None
        _HELD.move_to_end(made_in)
        entries = turn[1].get(call_id) or ()
        entry = entries[occurrence] if 0 <= occurrence < len(entries) else None
    if entry is None or entry[0] != name:
        return None
    return copy.deepcopy(entry[1])


def release(made_in: str | None, places: Iterable[tuple[str, int]] | None = None) -> None:
    """Drop what is held of a paused turn's calls a resume gave back and ran: those at ``places`` (``(call id,
    occurrence)``), or all of them. A call of the turn not among them still waits in it (a partial resume asked about
    it again), and a resume of the turn gives it back; the turn goes once nothing of it is held. A turn that pauses
    again holds what still waits under its own span."""
    global _held_bytes
    if not isinstance(made_in, str):
        return
    with _LOCK:
        if places is None:
            _drop(made_in)
            return
        turn = _HELD.get(made_in)
        if turn is None:
            return
        size, entry = turn
        for call_id, occurrence in places:
            entries = entry.get(call_id)
            if entries is None or not 0 <= occurrence < len(entries) or entries[occurrence] is None:
                continue
            freed = len(_canonical(entries[occurrence][1]) or "")
            entries[occurrence] = None
            size -= freed
            _held_bytes -= freed
        if any(made is not None for entries in entry.values() for made in entries):
            _HELD[made_in] = (size, entry)
        else:
            _HELD.pop(made_in)  # its bytes are counted out above


def _canonical(value: Any) -> str | None:
    """An input as an approval id hashes it (``runnable._approval_id_for``): JSON with sorted keys. None when it is
    not JSON."""
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return None


def held_in(record: Any) -> str | None:
    """Where a paused turn's waiting calls are held (:func:`hold`): the span its record names."""
    value = record.get(MADE_IN_KEY) if isinstance(record, Mapping) else None
    return value if isinstance(value, str) else None


class StoredAs(NamedTuple):
    """The ``as_stored`` section of a paused turn's record, read."""

    calls: Mapping[str, tuple[bool, ...]]  # call id -> per call of that id: whether the copy changed it
    lost: int  # calls the copy lost


# A section that cannot be read: nothing in it can be trusted, so every waiting call is refused.
_UNREADABLE = StoredAs({}, 1)


def _section(value: Any) -> StoredAs | None:
    if not isinstance(value, Mapping):
        return None
    calls, lost = value.get("calls"), value.get("lost")
    if not isinstance(calls, Mapping):
        return None
    if isinstance(lost, bool) or not isinstance(lost, int) or lost < 0:
        return None
    read: dict[str, tuple[bool, ...]] = {}
    for call_id, entries in calls.items():
        if not isinstance(call_id, str) or not isinstance(entries, list | tuple):
            return None
        if not all(entry is None or entry is True for entry in entries):
            return None
        read[call_id] = tuple(entry is True for entry in entries)
    return StoredAs(read, lost)


def stored_as(record: Any) -> StoredAs | None:
    """The section of a paused turn's record, or None when it has none (a store that keeps every waiting call as
    made, or a record from before sections). One that is there but cannot be read refuses every call."""
    if not isinstance(record, Mapping) or AS_STORED_KEY not in record:
        return None
    return _section(record[AS_STORED_KEY]) or _UNREADABLE


def stored_inputs(memory: Any) -> dict[str, tuple[str | None, ...]] | None:
    """The inputs of a stored history's last assistant message's client tool calls, by id and in order, read as a
    resume reads them (each message validated, so a value its loading turns into another is what the resume gets),
    each as its JSON (:func:`_canonical`). None when the history cannot be read so."""
    if not isinstance(memory, list):
        return None
    from ..types.content import ToolUseContent
    from ..types.message import Message

    for item in reversed(memory):
        try:
            message = Message.validate(item)
        except Exception:
            return None
        if message.role != "assistant":
            continue
        inputs: dict[str, list[str | None]] = {}
        for block in message.content:
            if isinstance(block, ToolUseContent) and not block.is_server_tool_use and isinstance(block.id, str):
                inputs.setdefault(block.id, []).append(_canonical(block.input))
        return {call_id: tuple(texts) for call_id, texts in inputs.items()}
    return None


# The stored history a resume would check a call against could not be read (stored_call).
NOT_READ: Mapping[str, tuple[str | None, ...]] = MappingProxyType({})


def stored_call(
    sections: Iterable[StoredAs],
    call_id: str,
    occurrence: int,
    given: Any,
    stored: Mapping[str, tuple[str | None, ...]] | None = None,
) -> Literal["given", "changed", "unplaced"]:
    """What a resume does with a waiting call, by what the stored copies hold of it (``sections``: of the history the
    resume continues, and of the record its calls are bound by, when that is another turn's) and what the stored
    history holds (``stored``, :func:`stored_inputs`; None when the calls are the stored history's own; ``NOT_READ``
    when it could not be read).

    ``"given"``: run as given, through the usual checks (the copy holds it as made; or it is not the call the stored
    history holds at its place, so not the redactor's: a caller's own history). ``"changed"``: it is the call a copy
    holds in place of the one made: run as made where this process holds it, else not at all. ``"unplaced"``: a
    record cannot place it (a call a copy lost may be this one): not run. Without ``stored``, every call at a place
    a section marks is taken for the store's; with ``NOT_READ``, nothing tells it from a caller's own call, and it
    is not run (``"unplaced"``).
    """
    if stored is not None and stored is not NOT_READ:
        texts = stored.get(call_id) or ()
        text = texts[occurrence] if 0 <= occurrence < len(texts) else None
        if text is None or text != _canonical(given):
            return "given"
    how = "given"
    for section in sections:
        one = _stored_call(section, call_id, occurrence)
        if one == "changed":
            return "unplaced" if stored is NOT_READ else one
        if one == "unplaced":
            how = one
    return how


def _stored_call(section: StoredAs, call_id: str, occurrence: int) -> str:
    entries = section.calls.get(call_id)
    if entries is None:
        return "unplaced" if section.lost else "given"
    if not 0 <= occurrence < len(entries):
        return "unplaced"
    return "changed" if entries[occurrence] else "given"


def _blocks(message: Any) -> list:
    content = message.get("content") if isinstance(message, Mapping) else None
    return [block for block in content if isinstance(block, Mapping)] if isinstance(content, list) else []


def _calls_of_last_assistant(dump: Any) -> tuple[int | None, dict[str, list[tuple[Any, Any]]]]:
    """Where a history's last assistant message is, and its client tool calls by id, each id's in order:
    ``(name, input)``."""
    if not isinstance(dump, list):
        return None, {}
    for at in range(len(dump) - 1, -1, -1):
        message = dump[at]
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls: dict[str, list[tuple[Any, Any]]] = {}
        for block in _blocks(message):
            if block.get("type") != "tool_use" or block.get("is_server_tool_use"):
                continue
            call_id = block.get("id")
            if isinstance(call_id, str):
                calls.setdefault(call_id, []).append((block.get("name"), block.get("input")))
        return at, calls
    return None, {}


def _waiting(dump: Any) -> dict[str, list[tuple[Any, Any]]]:
    """The calls a history leaves waiting: its last assistant message's, with no result after it (any result of an
    id answers every call of it, as the resume reads it)."""
    at, calls = _calls_of_last_assistant(dump)
    if at is None:
        return {}
    answered = set()
    for message in dump[at + 1 :]:
        for block in _blocks(message):
            if block.get("type") == "tool_result" and isinstance(block.get("id"), str):
                answered.add(block["id"])
    return {call_id: made for call_id, made in calls.items() if call_id not in answered}


def _as_made(stored: Any, made: Any) -> bool:
    """Whether the input a copy holds reads back as the one made: loaded as the resume loads it (``null`` is
    ``{}``), and the same plain JSON (``1`` is not ``true``; a value that is not plain JSON may not read back as
    itself, so it is taken for a change)."""
    try:
        return json.dumps(coerce_to_dict(stored), sort_keys=True) == json.dumps(made, sort_keys=True)
    except Exception:
        return False


def _own_record(span: Any) -> Mapping | None:
    metadata = getattr(span, "metadata", None)
    record = metadata.get(PAUSED_CALLS_KEY) if isinstance(metadata, Mapping) else None
    if isinstance(record, Mapping) and record.get("call_id") == getattr(span, "call_id", None):
        return record
    return None


def _write(live: Any, stored: Any, section: dict) -> None:
    """Put ``section`` on the copy's record: its own when it kept it, else one that holds the span's call id and the
    section alone (a redactor that dropped or rewrote the record: nothing it held is put back, ``made_in`` neither,
    so a call it changed is refused everywhere)."""
    metadata = stored.metadata if isinstance(stored.metadata, Mapping) else {}
    record = metadata.get(PAUSED_CALLS_KEY)
    if isinstance(record, Mapping) and record.get("call_id") == live.call_id:
        record = {**record, AS_STORED_KEY: section}
    else:
        record = {"call_id": live.call_id, AS_STORED_KEY: section}
    stored.metadata = {**metadata, PAUSED_CALLS_KEY: record}


def _mark(live: Any, stored: Any) -> None:
    waiting = _waiting(getattr(live, "_memory_dump", None))
    if not waiting:
        return  # nothing waits in a history of its own (a turn that paused before it had one): its record stays
    # A section the span's own record carries (a record carried onto a later turn; or, where the span is a copy, the
    # copy's): what it says changed stays changed, what it says was lost stays lost.
    base = stored_as(_own_record(live))
    if base is _UNREADABLE:
        _write(live, stored, {"calls": {}, "lost": 1})
        return
    _, kept = _calls_of_last_assistant(getattr(stored, "_memory_dump", None))
    calls: dict[str, list[bool | None]] = {}
    lost = base.lost if base is not None else 0
    # Ids only as the copy holds them (its history): nothing its redactor took out is written back.
    for call_id, made in waiting.items():
        before = base.calls.get(call_id) if base is not None else None
        if base is not None and before is None:
            continue  # a call the carried section has lost (counted there): it stays lost
        held_as = kept.get(call_id)
        if (
            held_as is None
            or len(held_as) != len(made)
            or (before is not None and len(before) != len(made))
            or any(h[0] != m[0] for h, m in zip(held_as, made, strict=True))
        ):
            lost += len(made)
            continue
        calls[call_id] = [
            None if not (before is not None and before[k]) and _as_made(h[1], m[1]) else True
            for k, (h, m) in enumerate(zip(held_as, made, strict=True))
        ]
    if base is not None:
        lost += sum(len(entries) for call_id, entries in base.calls.items() if call_id not in waiting)
    elif not lost and all(entry is None for entries in calls.values() for entry in entries):
        return  # held as made, all of it: the record stays what it always was
    _write(live, stored, {"calls": calls, "lost": lost})


def mark_stored(live: Any, stored: Any) -> None:
    """Say on ``stored`` (a provider's redacted copy of the span ``live``, the span as the agent made it where it can
    be reached) which of the calls the paused turn leaves waiting the copy no longer holds as made. Only for a span
    with its own ``paused_calls`` record (a paused agent's); reads ``live`` and never writes it.

    Never fails the save: a history it cannot read marks every waiting call as lost, which refuses them all."""
    if _own_record(live) is None:
        return
    try:
        _mark(live, stored)
    except Exception as e:
        logger.warning(
            "Could not compare a paused turn's stored calls; none of them will run on a resume.",
            error_type=type(e).__name__,
        )
        try:
            _write(live, stored, {"calls": {}, "lost": 1})
        except Exception:
            pass
