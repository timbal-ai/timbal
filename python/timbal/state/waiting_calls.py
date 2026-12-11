"""The calls a paused turn left waiting, as the agent made them, and what a stored copy of the turn says of them.

A run that resumes a paused turn (an approval, a question, a slash command that asks) runs the turn's waiting tool
calls with the arguments it reads back from the tracing provider. A provider with a ``_trace_redactor`` stores them
redacted: run as stored, a call would be asked about again (its approval id hashes its arguments) and, approved
there, run on the placeholder. Three pieces, each with one owner:

- **What the agent made** (:func:`hold`, called by ``Agent._note_pause`` and by nothing else, and only for a run
  whose provider redacts): the calls a pause leaves waiting, as made, by the agent span they were made in. In this
  process only: never stored, never exported. The latest ``_MAX_TURNS`` paused turns, each until a resume has used
  it (:func:`release`). Emptied in a forked child, which then refuses them like any other process.
  The record says where they are held (``made_in``, the span that paused with them), which a record carried onto a
  later turn keeps.
- **What a store holds** (:func:`mark_stored`, where a provider redacts its copy of a run): the ``as_stored`` section
  of the copy's ``paused_calls`` record. For each waiting call, by id and by its place among the calls of that id
  (``calls``): ``None`` where the copy holds it as made, else a digest of the input the copy holds instead; and a
  count of the calls the copy lost (an id or a name changed, a call gone). Ids and digests of stored values only:
  never a value as made. Compared with the live span's own history, which a provider reads and never writes, so a
  second provider fed by an exporter, or a turn no longer held, never leaves a stored copy unmarked; and written
  after the copy's redactor ran, from what the copy holds, so nothing it took out comes back. No section when
  nothing changed: a record is then what it always was.
- **What a resume runs** (:func:`stored_as`, :func:`stored_call`, read by the agent's resume, from the record of the
  span whose history it continues and the record its calls are bound by): a call the copy holds as made, or whose
  input is not the one the copy holds (a caller's own history), runs as given, through the usual checks; one whose
  input is the copy's changed one is given back as made where this process holds it (to a resume that answers the
  turn), and is not run anywhere else; one the record cannot place is not run.

Inputs are compared as JSON, the way an approval id hashes them (sorted keys): ``1`` and ``true`` differ.
"""

import copy
import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any, Literal, NamedTuple

import structlog

logger = structlog.get_logger("timbal.state.waiting_calls")

# Agent span metadata: what a paused turn leaves for the run that resumes it (Agent._note_pause).
PAUSED_CALLS_KEY = "paused_calls"
# In that record: the call id of the agent span that paused with the calls and holds them (hold). Its absence says
# the record is older than this module (Agent._recorded_command_input).
MADE_IN_KEY = "made_in"
# In that record, on a stored copy only: what the copy holds of the calls that wait (mark_stored).
AS_STORED_KEY = "as_stored"
# The paused turns held, the latest ones (by when they paused or were last read back).
_MAX_TURNS = 1024

_LOCK = threading.Lock()
# made_in -> call id -> one entry per call of that id, in the order of the turn's last assistant message:
# (tool name, input as made), or None for one that could not be held.
_HELD: OrderedDict[str, dict[str, list[tuple[str, dict] | None]]] = OrderedDict()


def _forget_after_fork() -> None:
    """A forked child holds nothing of its parent's: its resumes refuse what they cannot give back, as any other
    process's do (the lock is replaced too, as another thread may have held it at the fork)."""
    global _LOCK, _HELD
    _LOCK = threading.Lock()
    _HELD = OrderedDict()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_after_fork)


def hold(made_in: str, calls: Iterable[Any]) -> None:
    """Hold ``calls`` (``ToolUseContent``), the ones a pause leaves waiting, as made, under the call id of the agent
    span they were made in (``made_in``): written whole, as each note of the pause is. Deep copies: nothing that
    later changes the turn's memory changes what is held."""
    entry: dict[str, list[tuple[str, dict] | None]] = {}
    for call in calls:
        call_id, name, made = getattr(call, "id", None), getattr(call, "name", None), getattr(call, "input", None)
        if not isinstance(call_id, str):
            continue
        try:
            held_as = (name, copy.deepcopy(made)) if isinstance(name, str) and isinstance(made, dict) else None
        except Exception:
            held_as = None  # not copyable: never given back
        entry.setdefault(call_id, []).append(held_as)
    with _LOCK:
        if entry:
            _HELD[made_in] = entry
            _HELD.move_to_end(made_in)
            while len(_HELD) > _MAX_TURNS:
                _HELD.popitem(last=False)
        else:
            _HELD.pop(made_in, None)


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
        entries = turn.get(call_id) or ()
        entry = entries[occurrence] if 0 <= occurrence < len(entries) else None
    if entry is None or entry[0] != name:
        return None
    return copy.deepcopy(entry[1])


def release(made_in: str | None) -> None:
    """Drop what is held of a paused turn: a resume gave it back and ran it. A turn that pauses again holds what
    still waits under its own span."""
    if isinstance(made_in, str):
        with _LOCK:
            _HELD.pop(made_in, None)


def _canonical(value: Any) -> str | None:
    """An input as an approval id hashes it (``runnable._approval_id_for``): JSON with sorted keys. None when it is
    not JSON."""
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return None


def digest(value: Any) -> str:
    """What a section records of an input a stored copy holds in place of the one made: a digest of its JSON (the
    stored value, already redacted), so the resume can tell that input from one the caller supplied. ``""`` when
    it cannot be taken, which matches any input."""
    text = _canonical(value)
    return "" if text is None else hashlib.sha256(text.encode()).hexdigest()[:16]


def held_in(record: Any) -> str | None:
    """Where a paused turn's waiting calls are held (:func:`hold`): the span its record names."""
    value = record.get(MADE_IN_KEY) if isinstance(record, Mapping) else None
    return value if isinstance(value, str) else None


class StoredAs(NamedTuple):
    """The ``as_stored`` section of a paused turn's record, read."""

    calls: Mapping[str, tuple[str | None, ...]]  # call id -> per call of that id: None (as made) or a digest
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
    read: dict[str, tuple[str | None, ...]] = {}
    for call_id, entries in calls.items():
        if not isinstance(call_id, str) or not isinstance(entries, list | tuple):
            return None
        if not all(entry is None or isinstance(entry, str) for entry in entries):
            return None
        read[call_id] = tuple(entries)
    return StoredAs(read, lost)


def stored_as(record: Any) -> StoredAs | None:
    """The section of a paused turn's record, or None when it has none (a store that keeps every waiting call as
    made, or a record from before sections). One that is there but cannot be read refuses every call."""
    if not isinstance(record, Mapping) or AS_STORED_KEY not in record:
        return None
    return _section(record[AS_STORED_KEY]) or _UNREADABLE


def stored_call(
    sections: Iterable[StoredAs], call_id: str, occurrence: int, given: Any
) -> Literal["given", "changed", "unplaced"]:
    """What a resume does with a waiting call, by what the stored copies hold of it (``sections``: of the history the
    resume continues, and of the record its calls are bound by, when that is another turn's).

    ``"given"``: run as given, through the usual checks (the copy holds it as made; or its input is not the one the
    copy holds, so not the redactor's: a caller's own history). ``"changed"``: its input is the one a copy holds in
    place of the one made: run as made where this process holds it, else not at all. ``"unplaced"``: a record cannot
    place it (a call a copy lost may be this one): not run.
    """
    how = "given"
    for section in sections:
        one = _stored_call(section, call_id, occurrence, given)
        if one == "changed":
            return one
        if one == "unplaced":
            how = one
    return how


def _stored_call(section: StoredAs, call_id: str, occurrence: int, given: Any) -> str:
    entries = section.calls.get(call_id)
    if entries is None:
        return "unplaced" if section.lost else "given"
    if not 0 <= occurrence < len(entries):
        return "unplaced"
    entry = entries[occurrence]
    if entry is None:
        return "given"
    return "changed" if entry == "" or digest(given) == entry else "given"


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


def _same(a: Any, b: Any) -> bool:
    """Whether two inputs are the same JSON (``1`` is not ``true``, ``1`` is not ``1.0``): what the approval id
    tells apart."""
    text = _canonical(a)
    return text is not None and text == _canonical(b)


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
        return
    _, kept = _calls_of_last_assistant(getattr(stored, "_memory_dump", None))
    copy_record = _own_record(stored)
    previous = stored_as(copy_record) if copy_record is not None else None
    if previous is _UNREADABLE:
        return  # a section that cannot be read refuses every call already
    calls: dict[str, list[str | None]] = {}
    lost = previous.lost if previous is not None else 0
    # Ids only from what the copy holds (its history, its own section): nothing its redactor took out is written back.
    for call_id, made in waiting.items():
        before = previous.calls.get(call_id) if previous is not None else None
        if previous is not None and before is None:
            continue  # a call an earlier copy lost (here under another id): it stays lost, and counted once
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
            None if (before is None or before[k] is None) and _same(h[1], m[1]) else digest(h[1])
            for k, (h, m) in enumerate(zip(held_as, made, strict=True))
        ]
    if previous is not None:
        lost += sum(len(entries) for call_id, entries in previous.calls.items() if call_id not in waiting)
    elif not lost and all(entry is None for entries in calls.values() for entry in entries):
        return  # held as made, all of it: the record stays what it always was
    _write(live, stored, {"calls": calls, "lost": lost})


def mark_stored(live: Any, stored: Any) -> None:
    """Say on ``stored`` (a provider's redacted copy of the span ``live``) which of the calls the paused turn leaves
    waiting the copy no longer holds as made. Only for a span with its own ``paused_calls`` record (a paused
    agent's); reads ``live`` and never writes it. A copy of a copy (a provider fed by an exporter) carries the
    earlier section on: a call it changed stays changed, one it lost stays lost.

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
