"""Waiting tool calls whose arguments a trace redactor changed: marked where stored, kept as made in this process.

A turn that pauses (an approval, a question, a slash command that asks) is continued by a run that reads the paused
turn's history back from the tracing provider and runs its waiting calls with the arguments stored there
(``Agent._find_pending_tool_uses``). With a ``_trace_redactor`` those are the placeholders: the approval id (the
call's path and arguments, and the tool it is bound to) no longer matched the one the person answered, so the gate
asked again, and approved there, the tool ran on the placeholder (``card="[REDACTED]"``). What is stored stays
redacted, so:

- the stored copy of the message that holds the calls says which of them the redactor changed (its ``metadata``,
  :data:`REDACTED_INPUTS`: their places among the message's ``tool_use`` blocks, :func:`mark`), and a resume never
  runs a call on arguments that are not the ones it was made with;
- this process keeps the calls as they were made, for a turn left waiting, in memory only (never stored, never
  exported: :func:`held`), so a resume here runs them as made, with the same approval id and the same claim. A resume
  anywhere else (another worker, after a restart, a record pushed out) has none of it, and the call is answered as
  not run (``Agent._redacted_call_event``).
"""

import copy
import os
import threading
from collections import OrderedDict
from typing import Any

REDACTED_INPUTS = "redacted_inputs"
"""Message ``metadata`` key: the places, among the message's ``tool_use`` blocks, of the calls whose stored
arguments are not the ones they were made with (a trace redactor changed them)."""

RESTORED_INPUTS = "restored_inputs"
"""Message ``metadata`` key, on a slash command's call in a resumed run's memory (dropped from what is stored): this
process gave it back the arguments it was made with, and the command runs again from them, not from the user's
message, which is the stored (redacted) one."""

_HELD_MAX = 1024
"""Waiting turns whose calls this process keeps (one entry per agent span, each the calls its redactor changed).
One pushed out is answered as if resumed elsewhere."""

_HELD: "OrderedDict[str, dict[int, dict[str, Any]]]" = OrderedDict()
_LOCK = threading.Lock()  # saves run on the event loops of several threads


def _new_lock() -> None:
    global _LOCK
    _LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):  # (not on Windows)
    os.register_at_fork(after_in_child=_new_lock)  # held by another thread at the fork, it would never be let go

# Agent._PAUSE_REASONS and the record Agent._note_pause writes at a pause (stamped with its span's call id): a turn
# left waiting, or about to be (the record is written as the approval or the question goes out).
_PAUSE_REASONS = frozenset({"approval_required", "input_required"})
_PAUSED_CALLS_KEY = "paused_calls"


def _waiting(span: Any) -> bool:
    status = span.status
    if isinstance(status, dict):
        code, reason = status.get("code"), status.get("reason")
    elif status is not None:
        code, reason = getattr(status, "code", None), getattr(status, "reason", None)
    else:
        code = reason = None
    if code == "cancelled" and reason in _PAUSE_REASONS:
        return True
    record = span.metadata.get(_PAUSED_CALLS_KEY) if isinstance(span.metadata, dict) else None
    return isinstance(record, dict) and record.get("call_id") == span.call_id


def _tool_uses(message: Any) -> list[dict[str, Any]]:
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict) and block.get("type") == "tool_use"]


def places(value: Any) -> set[int]:
    """The places a :data:`REDACTED_INPUTS` / :data:`RESTORED_INPUTS` value lists (anything else in it ignored)."""
    return {place for place in value if type(place) is int and place >= 0} if isinstance(value, list) else set()


def mark(span: Any, stored: Any) -> Any:
    """The stored copy of ``span``'s memory (``stored``, what the redactor made of ``span._memory_dump``), its last
    assistant message saying which of its calls are not as made (:data:`REDACTED_INPUTS`); the rest as it is.

    The last assistant message only: it is the one a resume runs waiting calls of. Its calls are compared with the
    copy's, place by place (``id``, ``name``, ``input``); a copy of another shape (a redactor that drops messages
    or blocks) is left as it is. Marks the message had already (a resume that could not give a call back its
    arguments) stay. When ``span`` is waiting (:func:`_waiting`), the calls the redactor changed are kept as made
    in this process (:func:`held`). Never writes into ``stored`` or what it holds: a redactor may hand back the
    live dump's own objects."""
    memory = getattr(span, "_memory_dump", None)
    if not isinstance(memory, list) or not isinstance(stored, list) or len(memory) != len(stored):
        return stored
    at = next(
        (
            i
            for i in range(len(memory) - 1, -1, -1)
            if isinstance(memory[i], dict) and memory[i].get("role") == "assistant"
        ),
        None,
    )
    if at is None or not isinstance(stored[at], dict):
        return stored
    made, kept = _tool_uses(memory[at]), _tool_uses(stored[at])
    if not made or len(made) != len(kept):
        return stored
    changed = {
        place: call
        for place, (call, copied) in enumerate(zip(made, kept, strict=True))
        if any(call.get(key) != copied.get(key) for key in ("id", "name", "input"))
    }
    metadata = stored[at].get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    marked = set(changed) | places(metadata.get(REDACTED_INPUTS))
    if not marked and RESTORED_INPUTS not in metadata:
        return stored
    if changed and _waiting(span):
        hold(
            span.call_id,
            {
                place: {
                    "id": call.get("id"),
                    "name": call.get("name"),
                    "input": copy.deepcopy(call.get("input")),
                    "calls": len(made),
                }
                for place, call in changed.items()
            },
        )
    metadata = {key: value for key, value in metadata.items() if key not in (REDACTED_INPUTS, RESTORED_INPUTS)}
    if marked:
        metadata[REDACTED_INPUTS] = sorted(marked)
    message = {**stored[at], "metadata": metadata}
    if not metadata:
        del message["metadata"]
    return [*stored[:at], message, *stored[at + 1 :]]


def hold(span_call_id: str, calls: dict[int, dict[str, Any]]) -> None:
    """Keep, in this process, the calls of a waiting turn's last assistant message the redactor changed (by place),
    as they were made. The latest ``_HELD_MAX`` turns."""
    with _LOCK:
        _HELD[span_call_id] = calls
        _HELD.move_to_end(span_call_id)
        while len(_HELD) > _HELD_MAX:
            _HELD.popitem(last=False)


def held(span_call_id: Any) -> dict[int, dict[str, Any]] | None:
    """The calls :func:`hold` kept for the agent span ``span_call_id`` (by place), or None: none were, or another
    process paused that turn. Each is ``{id, name, input, calls}`` (``calls``: how many the message held). Not taken
    out: a second resume of the same turn must reach the same approval, to be stopped by its claim."""
    if not isinstance(span_call_id, str):
        return None
    with _LOCK:
        return _HELD.get(span_call_id)
