"""The calls a paused turn left waiting, as the agent made them, and what a stored copy of the turn says of them.

A run that resumes a paused turn (an approval, a question, a slash command that asks) runs the turn's waiting tool
calls with the arguments it reads back from the tracing provider. A provider with a ``_trace_redactor`` stores them
redacted: run as stored, a call would be asked about again (its approval id hashes its arguments) and, approved
there, run on the placeholder. Three pieces, each with one owner:

- **What the agent made** (:func:`hold`, called by ``Agent._note_pause`` and by nothing else): the calls a pause
  leaves waiting, as made, by the agent span they were made in. In this process only: never stored, never exported.
  The latest ``_MAX_TURNS`` paused turns. Emptied in a forked child, which then refuses them like any other process.
- **What a store holds** (:func:`mark_stored`, where a provider redacts its copy of a run): the ``as_stored`` section
  of the copy's ``paused_calls`` record. It names, by id, the waiting calls the copy holds as made (``intact``) and
  those whose arguments the redactor changed (``changed``), and counts the calls it lost (an id or a name changed, a
  call gone or repeated). Ids only, each one already in the stored history: never a value. Compared with the live
  span's own history, which a provider reads and never writes, so a second provider fed by an exporter, or a turn
  pushed out of what is held, never leaves a stored copy unmarked. No section when nothing changed: a record is
  then what it always was.
- **What a resume runs** (:func:`stored_as`, :func:`as_made`, read by the agent's resume): a call listed ``intact``
  runs as stored; one listed ``changed`` runs as made where this process holds it under that id and name; any other
  call of a record with a section is not run (``arguments_redacted``).
"""

import copy
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

# Agent span metadata: what a paused turn leaves for the run that resumes it (Agent._note_pause).
PAUSED_CALLS_KEY = "paused_calls"
# In that record, on a stored copy only: what the copy holds of the calls that wait (mark_stored).
AS_STORED_KEY = "as_stored"
# The paused turns held, the latest ones (by when they paused or were last read back).
_MAX_TURNS = 1024
# A call that could not be held as made (not copyable): its id is never given back.
_UNHELD = None

_LOCK = threading.Lock()
_HELD: OrderedDict[str, dict[str, tuple[tuple[str, Any] | None, ...]]] = OrderedDict()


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
    entry: dict[str, list[tuple[str, Any] | None]] = {}
    for call in calls:
        try:
            made: tuple[str, Any] | None = (call.name, copy.deepcopy(call.input))
        except Exception:
            made = _UNHELD
        entry.setdefault(call.id, []).append(made)
    frozen = {call_id: tuple(made) for call_id, made in entry.items()}
    with _LOCK:
        _HELD[made_in] = frozen
        _HELD.move_to_end(made_in)
        while len(_HELD) > _MAX_TURNS:
            _HELD.popitem(last=False)


def held(made_in: Any, call_id: str, name: str) -> dict[str, Any] | None:
    """The input the call ``call_id`` of ``name`` was made with, in the agent span ``made_in`` (a copy), or None: not
    held here (another process, a fork, a turn pushed out), held under another name, or under an id two calls of
    the batch shared."""
    if not isinstance(made_in, str):
        return None
    with _LOCK:
        entry = _HELD.get(made_in)
        if entry is not None:
            _HELD.move_to_end(made_in)
    made = entry.get(call_id) if entry is not None else None
    if not made or len(made) != 1 or made[0] is _UNHELD or made[0][0] != name or not isinstance(made[0][1], dict):
        return None
    return copy.deepcopy(made[0][1])


class StoredAs(NamedTuple):
    """The ``as_stored`` section of a paused turn's record (:func:`mark_stored`)."""

    made_in: str | None
    intact: frozenset[str]
    changed: frozenset[str]
    lost: int


# A section that cannot be read: nothing in it runs (no call is listed intact, none can be given back).
_UNREADABLE = StoredAs(None, frozenset(), frozenset(), 0)


def _ids(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return value


def _section(value: Any) -> StoredAs | None:
    """A section as :func:`mark_stored` writes it, or None."""
    if not isinstance(value, Mapping):
        return None
    made_in, intact, changed, lost = (value.get(key) for key in ("made_in", "intact", "changed", "lost"))
    intact, changed = _ids(intact), _ids(changed)
    if not isinstance(made_in, str) or intact is None or changed is None:
        return None
    if not isinstance(lost, int) or isinstance(lost, bool) or lost < 0:
        return None
    return StoredAs(made_in, frozenset(intact), frozenset(changed), lost)


def stored_as(record: Any) -> StoredAs | None:
    """The ``as_stored`` section of a paused turn's record (None for none: the store holds every waiting call as
    made). One that cannot be read lists no call: none of them runs."""
    if not isinstance(record, Mapping) or AS_STORED_KEY not in record:
        return None
    return _section(record[AS_STORED_KEY]) or _UNREADABLE


def as_made(section: StoredAs, call_id: str, name: str, stored_input: Any) -> Any:
    """The input to run a waiting call with, read back as ``stored_input``: as stored when its record lists it
    ``intact`` (``stored_input`` itself), as made when it lists it ``changed`` and this process holds it, else None
    (not run)."""
    if call_id in section.intact:
        return stored_input
    if call_id in section.changed:
        return held(section.made_in, call_id, name)
    return None


def _blocks(message: Any) -> list:
    content = message.get("content") if isinstance(message, Mapping) else None
    return [block for block in content if isinstance(block, Mapping)] if isinstance(content, list) else []


def _calls_of_last_assistant(dump: Any) -> tuple[int | None, dict[str, list[tuple[Any, Any]]]]:
    """The tool calls of the last assistant message of a dumped history (as ``Agent._find_pending_tool_uses`` reads
    the history), by id, each id with every call made under it, in order; and where that message is."""
    if not isinstance(dump, list):
        return None, {}
    for at in range(len(dump) - 1, -1, -1):
        message = dump[at]
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls: dict[str, list[tuple[Any, Any]]] = {}
        for block in _blocks(message):
            if block.get("type") == "tool_use" and not block.get("is_server_tool_use"):
                calls.setdefault(block.get("id"), []).append((block.get("name"), block.get("input")))
        return at, calls
    return None, {}


def _waiting(dump: Any) -> dict[str, list[tuple[Any, Any]]]:
    """The calls of a dumped history that wait: those of its last assistant message with no result after it."""
    at, calls = _calls_of_last_assistant(dump)
    if at is None:
        return {}
    answered = {
        block.get("id")
        for message in dump[at + 1 :]
        for block in _blocks(message)
        if block.get("type") == "tool_result"
    }
    return {call_id: made for call_id, made in calls.items() if call_id not in answered}


def mark_stored(live: Any, stored: Any) -> None:
    """Where a provider redacts its copy of a span (``stored``, of the span ``live``): when the span has its own
    ``paused_calls`` record and the redactor changed a call that waits, give the copy's record an ``as_stored``
    section (see the module's docstring). ``live`` is read, never written; so is a section its record already has
    (one an exporter's second provider gets, or a record carried onto a later span): its ``made_in`` is kept, a call
    it did not list stays unlisted, and one this copy changes or loses leaves ``intact``."""
    metadata = live.metadata
    record = metadata.get(PAUSED_CALLS_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(record, Mapping) or record.get("call_id") != live.call_id:
        return
    previous = None
    if AS_STORED_KEY in record:
        previous = _section(record[AS_STORED_KEY])
        if previous is None:
            return  # Not one of ours: the copy keeps what the redactor made of it, which runs nothing.
    waiting = _waiting(getattr(live, "_memory_dump", None))
    if not waiting and previous is None:
        return
    _, kept = _calls_of_last_assistant(getattr(stored, "_memory_dump", None))
    intact: list[str] = []
    changed: list[str] = []
    lost: list[str] = []
    for call_id, made in waiting.items():
        copied = kept.get(call_id, [])
        if copied == made:
            intact.append(call_id)
        elif len(made) == 1 and len(copied) == 1 and copied[0][0] == made[0][0]:
            changed.append(call_id)
        else:
            lost.append(call_id)
    if previous is not None:
        made_in = previous.made_in
        newly = [call_id for call_id in changed if call_id in previous.intact]
        changed = [call_id for call_id in dict.fromkeys([*sorted(previous.changed), *newly]) if call_id not in lost]
        intact = [call_id for call_id in sorted(previous.intact) if call_id not in changed and call_id not in lost]
        count = previous.lost + len(lost)
    elif changed or lost:
        made_in, count = live.call_id, len(lost)
    else:
        return
    stored_record = stored.metadata.get(PAUSED_CALLS_KEY) if isinstance(stored.metadata, Mapping) else None
    if not isinstance(stored_record, Mapping):
        return  # The redactor took the record out: nothing of the turn is checked at its resume (as without this).
    section = {"made_in": made_in, "intact": intact, "changed": changed, "lost": count}
    stored.metadata = {**stored.metadata, PAUSED_CALLS_KEY: {**stored_record, AS_STORED_KEY: section}}
