"""The stored forms of ChatSession prompts, wakes, turn settings and answers.

All codecs here work without a running session. Older snapshots can lack a policy on the turn,
an explicit answer format or the options on a message.
"""

import json
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import structlog
from uuid_extensions import uuid7

from ..state.background import MESSAGE_OPTIONS, check_message_options
from ..state.chat_store import storable
from ..types.approval import ApprovalResolution, Cancel
from ..types.message import Message
from .approval import _coerce_approval_resolution
from .runnable import ATTENDED_TRIGGER_KINDS
from .tool_policy import ReadOnlyWithin, describe_tool_policy, restore_tool_policy

logger = structlog.get_logger("timbal.core.chat_session")
WAKE_KIND = "wake"


@dataclass(eq=False, slots=True)
class _Wake:
    text: str
    key: str | None
    tool_policy: Any
    silent_ok: bool
    id: str = field(default_factory=lambda: uuid7(as_type="hex"))  # type: ignore[arg-type]
    kind: str = WAKE_KIND
    trigger: dict[str, Any] | None = None
    # What the turn runs with (message options: model=, ...). Only a recovery turn has them: the dead turn's.
    options: dict[str, Any] | None = None
    # The pending wakes of the same key this one replaced: put back if it is withdrawn. Not stored. Kept
    # until this wake is itself stored (``mark``, see ChatSession.stored_since): from then on it is what
    # a withdrawn replacement of it puts back.
    replaced: list["_Wake"] = field(default_factory=list)
    mark: int = 0

    def make_trigger(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Only the kind and application fields can come from the sender."""
        return {
            "kind": WAKE_KIND,
            **(extra or {}),
            "wake_id": self.id,
            "key": self.key,
            "tool_policy": describe_tool_policy(self.tool_policy),
        }

    def to_dict(self) -> dict[str, Any]:
        data = {
            "text": self.text,
            "key": self.key,
            "tool_policy": describe_tool_policy(self.tool_policy),
            "silent_ok": self.silent_ok,
            "id": self.id,
            "kind": self.kind,
            "trigger": self.trigger,
        }
        if self.options is not None:
            data["options"] = self.options
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_Wake":
        return cls(
            text=data["text"],
            key=data.get("key"),
            tool_policy=load_policy(data.get("tool_policy")),
            silent_ok=bool(data.get("silent_ok", True)),
            id=data["id"],
            kind=data.get("kind", WAKE_KIND),
            trigger=data.get("trigger"),
            options=load_run_options(data.get("options")),
        )


@dataclass(frozen=True)
class _TurnOptions:
    """What a turn runs under; a resume of it runs under the same."""

    tool_policy: Any = None
    silence: bool = False
    # Takes the session's lane="next" messages between steps. A wake does not: a user message would be
    # answered under the wake's tool policy and silence, so it waits for a turn of its own.
    steer: bool = True
    # The message options it runs with (model=, ...: MESSAGE_OPTIONS), from the latest of its messages that set
    # any. A resume of it runs with them too: the same turn, after its pause.
    run_options: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        stored = {"tool_policy": describe_tool_policy(self.tool_policy), "silence": self.silence, "steer": self.steer}
        if self.run_options is not None:
            stored["run_options"] = self.run_options
        return stored

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, parked: bool, trace: Any) -> "_TurnOptions":
        # Only a parked turn can resume under its callable. Otherwise restore no tools, without a warning.
        policy = data.get("tool_policy")
        return cls(
            tool_policy=frozenset() if policy == "custom" and not parked else load_policy(policy, trace),
            silence=bool(data.get("silence")),
            steer=data.get("steer", True) is not False,
            run_options=load_run_options(data.get("run_options")),
        )


def load_run_options(stored: Any) -> dict[str, Any] | None:
    """Message options as a snapshot or a trace holds them, back. Only those this version knows: one stored by a
    later version may hold others, and the turn runs with the rest. None for anything it cannot run with."""
    if not isinstance(stored, dict) or not stored:
        return None
    try:
        return check_message_options({key: stored[key] for key in MESSAGE_OPTIONS if key in stored})
    except (TypeError, ValueError) as error:
        logger.warning("chat_session_options_dropped", detail=str(error))
        return None


def parked_message_options(root: Any) -> dict[str, Any] | None:
    """The message options the parked run ``root`` ran with, for its resume: the record the runtime wrote on its root
    (``record_message_options``), stamped with that root's own call id. Not its trigger, which a caller can set
    (``POST /run``'s ``context.trigger``), nor a ``message_options`` key an agent's own metadata brought."""
    record = (root.metadata or {}).get("message_options")
    if isinstance(record, dict) and record.get("call_id") == root.call_id:
        return load_run_options(record.get("options"))
    return None


def _check_tool_policy(policy: Any) -> Any:
    if policy is None or policy == "read_only" or callable(policy):
        return policy
    if isinstance(policy, str) or not isinstance(policy, Collection):
        raise ValueError("tool_policy must be 'read_only', a collection of tool names, a callable, or None.")
    names = frozenset(policy)
    if not all(isinstance(name, str) for name in names):
        raise ValueError("tool_policy names must be strings.")
    return names


def check_wake(
    text: Any, *, key: Any = None, tool_policy: Any = "read_only", trigger: Any = None, stored: bool = True
) -> tuple[str, str | None, Any, dict[str, Any] | None]:
    """:meth:`ChatSession.wake`'s checks, without a session: the text, key and policy as the wake keeps them, and,
    with ``stored`` (a durable session), the trigger as JSON gives it back. Raises what ``wake()`` raises
    (``ValueError``, ``TypeError``). A server checks a wake with it before queuing it for the worker that serves
    the session, so that what that worker refuses is refused to the sender instead."""
    text = text.strip() if isinstance(text, str) else ""
    if not text:
        raise ValueError("A wake needs non-empty text.")
    if key is not None and not isinstance(key, str):
        raise TypeError("key must be a string or None")
    policy = _check_tool_policy(tool_policy)
    key = (key or "").strip() or None
    if trigger is not None and not isinstance(trigger, dict):
        raise TypeError("trigger must be a dict")
    if trigger:
        reserved = [name for name in _RESERVED_TRIGGER_KEYS if name in trigger]
        if reserved:
            raise ValueError(f"A wake's trigger cannot set what the runtime says of the turn: {', '.join(reserved)}.")
        kind = trigger.get("kind", WAKE_KIND)
        if not isinstance(kind, str) or not _TRIGGER_KIND.fullmatch(kind) or kind in ATTENDED_TRIGGER_KINDS:
            # An approval reviewer reads it (Runnable._review_gate), and shows it to a model reviewer: a short
            # identifier of what started the turn, never a person's turn.
            raise ValueError(
                "A wake's trigger kind is a short lowercase identifier of what started the turn, not a user's turn "
                f"({_TRIGGER_KIND.pattern}): {repr(kind)[:80]}."
            )
    owned = None
    if trigger and stored:
        # Stored with the wake: one a snapshot cannot hold would fail every save from now on. Refused here,
        # to its caller, with nothing queued (as for resume()). Kept as JSON gave it back: the caller's dict
        # (and what is nested in it) may change after this returns, and the queued wake must not.
        try:
            owned = unchanged_by_json(trigger)
            json.dumps(owned, ensure_ascii=False).encode("utf-8")  # a lone surrogate is no UTF-8
        except (TypeError, UnicodeEncodeError) as error:
            raise TypeError(
                f"The wake's trigger cannot be stored ({error}): a durable session takes what JSON can carry."
            ) from None
    return text, key, policy, owned


def load_policy(stored: Any, trace: Any = None) -> Any:
    """A stored policy back. ``"custom"`` (a callable) never comes back wider than it was: with the trace of a
    run it governed, the tools its agents were offered there (by path); without one, no tools at all. Not
    ``"read_only"``: the callable may have denied read-only tools too."""
    if stored == "custom" and trace is None:
        logger.warning("chat_session_policy_restored_empty", detail="a callable tool_policy restores with no tools")
        return frozenset()
    if isinstance(stored, dict):
        # Even an incomplete stored restriction stays read-only and grants no extra tools.
        return ReadOnlyWithin.from_stored(stored)
    return restore_tool_policy(stored, trace)


def stored_turn_policy(in_flight: dict[str, Any], last_options: dict[str, Any] | None) -> Any:
    """The policy the turn in flight ran under, as stored (for :func:`load_policy`).

    Kept with the turn (``in_flight.tool_policy``). A snapshot written before it was holds the same policy
    in two other places: the wake the turn ran for, and the options saved for a resume of the turn
    (``last_options``, set and stored in the same step as the turn itself, so they are this turn's, also when
    it is the resume of a parked wake and has no wake of its own). Never "no policy" because the new field is
    missing: that would let the recovery turn reach every read-only tool, whatever the dead turn was allowed.
    """
    if "tool_policy" in in_flight:
        return in_flight["tool_policy"]
    wake = in_flight.get("wake")
    if isinstance(wake, dict) and "tool_policy" in wake:
        return wake["tool_policy"]
    return (last_options or {}).get("tool_policy")


def dump_prompt(prompt: Any) -> Any:
    """A turn's prompt as a snapshot holds it: always JSON. One that JSON cannot carry whole (files, metadata
    from a caller's own run) is kept as its text: a resume only needs the turn to have a prompt, and the agent
    drops it. Never a reason for a save to fail."""
    from ..utils.serialization import _dump_sync, _NeedsAsync

    if prompt is None or isinstance(prompt, str):
        return prompt
    try:
        dumped = _dump_sync(prompt)
    except (_NeedsAsync, TypeError, ValueError):
        dumped = None
    # `storable`: the snapshot's own encoder, so what passes here cannot fail the write (NaN in a caller's
    # metadata passes a plain json.dumps and would then fail every save of the session, not only this one).
    if dumped is not None and storable(dumped):
        return dumped
    if isinstance(prompt, Message):
        role, text = prompt.role, prompt.collect_text()
    elif isinstance(prompt, dict):
        role = prompt.get("role") if isinstance(prompt.get("role"), str) else "user"
        text = "".join(block["text"] for block in blocks(prompt, "text") if isinstance(block.get("text"), str))
    else:
        role, text = "user", str(prompt)
    return {"role": role, "content": [{"type": "text", "text": text}]}


def load_prompt(stored: Any) -> Any:
    return Message.validate(stored) if isinstance(stored, dict) else stored


def _stored_answer(value: Any) -> Any:
    """One resume value as a snapshot holds it: JSON that means the same to the gate that reads it back.

    ``Cancel`` and ``ApprovalResolution`` have a JSON form of their own (an approval's is the object the
    approval gate accepts over HTTP, every field kept: scope, input overrides, who decided and when). Anything
    else must be JSON already, and come back from it unchanged. TypeError otherwise: written as text (its
    ``str()``), an answer would come back from a restart as something the gate cannot read, and an approved
    call would silently not run.
    """
    if isinstance(value, Cancel):
        return {_CANCEL_KEY: value.reason}
    if isinstance(value, ApprovalResolution):
        # Its fields as they are, checked like any other answer below. Not pydantic's JSON mode: that writes
        # NaN and Infinity as null (an input override silently changed) and a set as a list.
        value = value.model_dump()
    stored = unchanged_by_json(value)
    if isinstance(stored, dict) and (_CANCEL_KEY in stored or _ANSWER_KEY in stored):
        # An answer shaped like the snapshot's own forms (a question may ask for any object): kept as itself,
        # never read back as a Cancel.
        return {_ANSWER_KEY: stored}
    return stored


# How a snapshot holds a Cancel, and an answer that has one of these keys itself (see _stored_answer).
_CANCEL_KEY = "$cancel"
_ANSWER_KEY = "$answer"
# The rules _stored_answer writes by (SessionSnapshot.answer_format): 2 wraps an answer shaped like a stored form.
ANSWER_FORMAT = 2


def _load_answer(value: Any, answer_format: int) -> Any:
    """One resume value as a snapshot gives it back (the inverse of :func:`_stored_answer`), by the rules of the
    format that wrote it: an older snapshot holds an answer with an ``$answer`` key of its own as it was."""
    if isinstance(value, dict):
        if _CANCEL_KEY in value:
            return Cancel(reason=value[_CANCEL_KEY])
        if answer_format >= 2 and len(value) == 1 and _ANSWER_KEY in value:
            return value[_ANSWER_KEY]
    return value


# A wake trigger's kind: what started the turn, shown to an approval reviewer (Runnable._review_gate).
_TRIGGER_KIND = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
# What the runtime writes on a turn's trigger (a wake's own fields, a session event's, a recovery's): an
# application's wake trigger may not say them (the playground reads event_ids to mark the messages a turn took).
_RESERVED_TRIGGER_KEYS = (
    "wake_id",
    "key",
    "tool_policy",
    "task_ids",
    "event_ids",
    "announce",
    "continuation_index",
    "dead_run_id",
    "cut",
)


def unchanged_by_json(value: Any) -> Any:
    """What JSON gives back of ``value`` (a copy), if it gives it back unchanged. TypeError otherwise."""
    try:
        # allow_nan=False: NaN and Infinity are not JSON (Python writes and reads them all the same).
        carried = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as error:
        raise TypeError(str(error) or type(error).__name__) from None
    if carried != value:
        # JSON takes it and hands back something else (a tuple as a list, a number key as text).
        raise TypeError(f"{type(value).__name__} does not come back from JSON as it went in")
    return carried  # equal, and the caller's no more: what is kept from here cannot be changed under it


def _dump_resume(values: dict[str, Any] | None) -> dict[str, Any] | None:
    """Answers to a parked turn as a snapshot holds them. TypeError for one it cannot hold."""
    if values is None:
        return None
    stored = {}
    for key, value in values.items():
        try:
            stored[key] = _stored_answer(value)
        except TypeError as error:
            raise TypeError(
                f"The answer to {key!r} cannot be stored ({error}): a durable session takes what JSON can "
                "carry, an ApprovalResolution or a Cancel."
            ) from None
    return stored


def _load_resume(stored: dict[str, Any] | None, answer_format: Any) -> dict[str, Any] | None:
    """Answers as a snapshot gives them back. ``answer_format``: the rules that wrote them (None, as in a snapshot
    or an ``in_flight`` from before the field: 1)."""
    if stored is None:
        return None
    answer_format = answer_format if isinstance(answer_format, int) else 1
    return {key: _load_answer(value, answer_format) for key, value in stored.items()}


def _same_answer(one: Any, other: Any) -> bool:
    """The same answer, also when one of the two has been through the store (a typed approval comes back as
    its JSON object)."""
    if one == other:
        return True
    try:
        return _stored_answer(one) == _stored_answer(other)
    except TypeError:
        return False


def approves(value: Any) -> bool:
    """Whether a resume value lets the gated call it answers run, as the approval gate reads it."""
    if Cancel.matches(value):
        return False
    try:
        return _coerce_approval_resolution(value).approved
    except ValueError:
        return False


def blocks(message: Any, kind: str) -> list[dict[str, Any]]:
    content = message.get("content") if isinstance(message, dict) else None
    return [block for block in content or [] if isinstance(block, dict) and block.get("type") == kind]


def split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Turn arguments as a snapshot can hold them, and the names of those it cannot (not JSON: a callable,
    a model class): :meth:`ChatSession.from_store` asks for these again."""
    stored = {key: value for key, value in kwargs.items() if storable(value)}
    unstored = kwargs.keys() - stored.keys()
    return stored, sorted(unstored)
