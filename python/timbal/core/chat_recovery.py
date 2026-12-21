"""Reconstruct the work of one interrupted chat turn from its trace and dispatch records.

The worker still owns the queue and lease. This module matches tool requests to their outcomes
and builds notices from the text the receiving model is allowed to see.
"""

import copy
import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import structlog

from ..state import RunContext
from ..state.background import MAX_SESSION_EVENT_CHARS, join_user_text
from ..types.message import Message
from . import chat_snapshot
from .chat_snapshot import blocks as _blocks

logger = structlog.get_logger("timbal.core.chat_session")

_RECOVERY_HEADER = "Your previous turn was cut off by a server restart (the user did not write this)."
_STOPPED_HEADER = "A turn of yours was stopped before it started (the user did not write this)."
_RECOVERY_ADVICE = (
    "Continue where you left off. Do not repeat completed actions. Before redoing one that is not confirmed, "
    "check whether it already happened, or ask the user."
)
# What a notice tells the next turn instead when its user had stopped the dead turn: live, the stop cut it, and nothing
# acted on its input again.
_STOPPED_ADVICE = (
    "The user stopped that turn {when}. Do not act on it: answer what they send next, and ask before doing any of it."
)
# Added to it where calls of the turn are listed (some may have run).
_STOPPED_REDO_ADVICE = (
    "If they still want it done, do not repeat completed actions, and before redoing one that is not confirmed, "
    "check whether it already happened."
)


def _status_dict(status: Any) -> dict[str, Any] | None:
    if status is None:
        return None
    if isinstance(status, dict):
        return {k: status.get(k) for k in ("code", "reason", "message")}
    return {"code": status.code, "reason": status.reason, "message": status.message}


def _shown_events(root: Any) -> set[str]:
    """The session events a stored run's memory shows it took, by id: every message built from events carries
    them (``metadata.event_ids``)."""
    memory = root.memory if isinstance(root.memory, list) else []
    return {
        event_id
        for message in memory
        if isinstance(message, dict)
        for event_id in (message.get("metadata") or {}).get("event_ids") or []
    }


def _acted_on(steered: dict[str, Any], in_flight: dict[str, Any]) -> bool:
    """Whether a dead turn ran tool calls after it took this steered event (``in_flight.events``): it says how many
    times the turn had dispatched calls then (``dispatched_before``), and ``in_flight.dispatches`` how many in all.
    Counted per dispatch, not per call id: a model may give a call the id of an earlier step's. A snapshot from
    before the count was kept does not say: read as it was then (no)."""
    before, total = steered.get("dispatched_before"), in_flight.get("dispatches")
    return type(before) is int and type(total) is int and total > before


def record_screened(
    context: RunContext | None,
    events: list[dict[str, Any]],
    redact: Callable[[Any], Any] | None,
    quotes_as_sent: Callable[[], bool],
) -> None:
    """What the turn had of the user messages it took, by event id (``in_flight.events``' ``screened``, recorded by
    ``ChatSession._note_dispatch``): from each user message the live run's memory holds, which its input guardrails
    screened (a redaction rewrote it; a message they blocked, or left nothing of, is not there: no record of it here,
    and we record None). A message is made of one event or, for the turn's prompt, of several
    (``format_user_message``): each event gets its own text where the message says what they sent, and otherwise
    the message's text goes on the first and None on the rest, so the text is stored once (a batch of messages has
    no length cap, and the snapshot is written again on every change). Only the user messages not recorded yet are
    looked for, from the newest message back (the turn's own are last), until each is found."""
    pending = [event for event in events if event.get("source") == "user" and "screened" not in event]
    if not pending:
        return
    root = context.root_span() if context is not None else None
    memory = root.memory if root is not None and isinstance(root.memory, list) else []
    sent = {event.get("id"): event for event in events}
    wanted = {event.get("id") for event in pending}
    records: dict[str, str | None] = {}
    for message in reversed(memory):
        if wanted <= records.keys():
            break
        if not isinstance(message, Message) or message.role != "user" or message.is_runtime():
            continue
        ids = list((message.metadata or {}).get("event_ids") or ())
        if wanted.isdisjoint(ids):
            continue
        text = message.collect_text()
        batch = [sent.get(event_id, {}) for event_id in ids]
        texts = [event.get("text") for event in batch]
        if all(isinstance(each, str) for each in texts) and text.strip() == join_user_text(texts).strip():
            found = (
                (event_id, event.get("quoted", event.get("text"))) for event_id, event in zip(ids, batch, strict=True)
            )
        else:
            quoted = _redacted_text(redact, text)
            found = ((event_id, quoted if index == 0 else None) for index, event_id in enumerate(ids))
        for event_id, record in found:
            records.setdefault(event_id, record)  # the newest message that holds it, as the turn last had it
    # Missing after compaction or filtering. Only quote the original if nothing could have rewritten it.
    as_sent = not wanted <= records.keys() and quotes_as_sent()
    for event in pending:
        original = event.get("quoted", event.get("text")) if as_sent else None
        event["screened"] = records.get(event.get("id"), original)


def _brief(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# What a record or a notice holds in place of a value the redactor raised on, or gave back in another shape: a trace
# save it fails stores nothing either.
_NOT_RECORDED = "(not shown: the trace redactor left nothing of it)"
# A call's arguments recorded before records were redacted (#361) and cut short there: what is left of a value may
# no longer be what the redactor recognises, so none of it is shown.
_ARGUMENTS_WITHHELD = "arguments not shown here"


def _redactor(provider: Any) -> Callable[[Any], Any] | None:
    """The redactor ``provider`` applies to what it stores (``TracingProvider._trace_redactor``), if it has one."""
    redact = getattr(provider, "_trace_redactor", None)
    return redact if callable(redact) else None


def _redacted(redact: Callable[[Any], Any] | None, value: Any) -> Any:
    """``value`` passed through the trace's redactor (#361). The redactor gets a copy: ``value`` can be the arguments
    the call is about to run with, which a redactor that scrubs in place would otherwise rewrite."""
    if redact is None:
        return value
    try:
        return redact(copy.deepcopy(value))
    except Exception as e:
        # The class alone: an exception's message can quote the value the redactor failed on.
        logger.warning("chat_session_redaction_failed", error=type(e).__name__)
        return _NOT_RECORDED


def _redacted_block(
    redact: Callable[[Any], Any], role: str, block: dict[str, Any], key: str, *, runtime: bool = False
) -> Any:
    """Read a field back in its message context. A redactor can remove the block or change its shape."""
    message: dict[str, Any] = {"role": role, "content": [block]}
    if runtime:
        message["metadata"] = {"source": "runtime"}
    masked = _redacted(redact, message)
    try:
        return masked["content"][0][key]
    except (LookupError, TypeError):
        return _NOT_RECORDED


def _redacted_text(redact: Callable[[Any], Any] | None, text: str) -> str:
    """Apply the trace policy to the prompt, then the user and runtime messages that could quote it."""
    if redact is None:
        return text
    text = _redacted(redact, text)
    for runtime in (False, True):
        if text is _NOT_RECORDED or not isinstance(text, str):
            return _NOT_RECORDED
        text = _redacted_block(redact, "user", {"type": "text", "text": text}, "text", runtime=runtime)
    return text if isinstance(text, str) else _NOT_RECORDED


def _redacted_call(redact: Callable[[Any], Any] | None, call_id: Any, name: str, arguments: Any) -> Any:
    """A tool call's arguments as the trace store would hold them, redacted in each place a trace holds them, one after
    the other: as the tool's input (its span) and in the assistant message that asked for the call (a model call's
    output, memory), where a redactor may decide by the block's tool or the message's role."""
    if redact is None:
        return arguments
    arguments = _redacted(redact, arguments)
    if arguments is _NOT_RECORDED:
        return _NOT_RECORDED
    block = {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
    return _redacted_block(redact, "assistant", block, "input")


def _redacted_quotes(
    redact: Callable[[Any], Any] | None, items: list[tuple[str | None, str | None]]
) -> list[tuple[str | None, str | None]]:
    """A notice's ``(label, text)`` items (:meth:`_named_for_recovery`) redacted, labels too (a label can
    name the agent that sent a message)."""
    if redact is None:
        return items
    return [
        (
            label if label is None else _redacted_text(redact, label),
            text if text is None else _redacted_text(redact, text),
        )
        for label, text in items
    ]


def _notice_cut(redact: Callable[[Any], Any] | None, value: Any, limit: int) -> str:
    """``value`` as a recovery notice shows it, cut to ``limit``: as text (:func:`_brief`'s), redacted whole in each
    place a trace holds a text (the notice is a runtime message, and the next run's trace holds it there), then cut.
    Cut first, a value split by the cut could escape the redactor (#361)."""
    return _brief(_redacted_text(redact, value if isinstance(value, str) else repr(value)), limit)


def _redacted_notice(redact: Callable[[Any], Any] | None, notice: dict[str, Any]) -> dict[str, Any]:
    """A recovery notice's parts (:func:`_recovery_notice`) redacted before they are put together, so a notice fitted
    to a session event is fitted on what it says. The records were redacted when they were written, and the trace
    was redacted as it was stored. This pass also covers what neither was: a message quoted from the snapshot, a
    wake's text, and records written before #361."""
    if redact is None:
        return notice
    redacted = {
        **notice,
        "completed": [_redacted_text(redact, line) for line in notice["completed"]],
        "unconfirmed": [_redacted_text(redact, line) for line in notice["unconfirmed"]],
    }
    for key in ("asked", "taken"):
        if key in notice:
            redacted[key] = _redacted_quotes(redact, notice[key])
    return redacted


def _prompt_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("source") == "user" and not event.get("steered")]


def _redact_collected(
    events: list[dict[str, Any]], redact: Callable[[Any], Any] | None, source: str, target: str
) -> None:
    """Keep one quote when redaction changes the user message assembled by format_user_message."""
    if redact is None:
        return
    batch = _prompt_events(events)
    texts = [event.get(source) for event in batch]
    if len(batch) < 2 or not all(isinstance(text, str) for text in texts):
        return
    joined = join_user_text(texts)
    quoted = _redacted_text(redact, joined)
    if joined != quoted:
        for index, event in enumerate(batch):
            event[target] = quoted if index == 0 else None


def record_prompt(flight: dict[str, Any], redact: Callable[[Any], Any] | None) -> None:
    """Save both individual and joined quotes under the writing process's trace policy."""
    flight["as_stored"] = True
    if redact is None:
        return
    _redact_collected(flight["events"], redact, "text", "quoted")
    for event in flight["events"]:
        _record_quotes(event, redact)
    text = (flight["wake"] or {}).get("text")
    if text and (quoted := _redacted_text(redact, text)) != text:
        flight["wake_quoted"] = quoted


def _record_quotes(data: dict[str, Any], redact: Callable[[Any], Any] | None) -> dict[str, Any]:
    """An event a turn takes (``in_flight.events``), with what a recovery notice may quote of it as the trace store of
    that turn holds it (#361): its text under ``quoted``, another agent's name under ``quoted_from``, each only where
    the redactor changes it (a text can be long, and the snapshot is written again on every change). The event's own
    fields stay as given: a restart may queue it again. A restore quotes these whatever redactor the process restoring
    the session has, so a restart with another redactor, or none, quotes no more than this turn's trace holds."""
    if redact is None:
        return data
    text = data.get("text")
    if "quoted" not in data and isinstance(text, str) and text and (quoted := _redacted_text(redact, text)) != text:
        data["quoted"] = quoted
    peer = data.get("peer")
    sender = peer.get("from") if isinstance(peer, dict) else None
    if isinstance(sender, str) and sender and (quoted := _redacted_text(redact, sender)) != sender:
        data["quoted_from"] = quoted
    return data


def _quotable(
    events: list[dict[str, Any]], as_stored: bool, redact: Callable[[Any], Any] | None = None
) -> list[dict[str, Any]]:
    """A dead turn's events as a recovery notice may quote them (:meth:`_named_for_recovery`), copies.
    ``as_stored``: the turn recorded its quotes (:func:`_record_quotes`, ``screened`` too), which stand for the text.
    Recorded before turns did that, the redaction the turn ran under is not known: nothing of a message is quoted,
    and a message from another agent is not named by its sender."""
    quotable = []
    for event in events:
        if as_stored:
            event = {**event, "text": event.get("quoted", event.get("text"))}
            if "quoted_from" in event and isinstance(event.get("peer"), dict):
                event["peer"] = {**event["peer"], "from": event["quoted_from"]}
        elif event.get("source") == "user":
            event = {**event, "text": "", "screened": None}  # named, as a message a guardrail left nothing of
        else:
            event = {**event, "text": "", "withheld": True}
        quotable.append(event)
    _redact_collected(quotable, redact, "text", "text")
    _redact_collected(quotable, redact, "screened", "screened")
    return quotable


def _wake_quote(in_flight: dict[str, Any]) -> tuple[str | None, str | None] | None:
    """How a recovery notice names the wake a dead turn ran (its application's prompt): as the turn's trace store
    holds it (``wake_quoted``, :func:`_record_quotes`), without its text when recorded before turns stored that."""
    text = (in_flight.get("wake") or {}).get("text")
    if not text:
        return None
    if not in_flight.get("as_stored"):
        return ("the application's prompt (not shown here)", None)
    return (None, in_flight.get("wake_quoted", text))


def _outcome(span: Any, redact: Callable[[Any], Any] | None = None) -> str:
    """A span's outcome as a notice quotes it: redacted whole by ``redact`` before it is cut short."""
    value = span.error.get("message") if isinstance(span.error, dict) else span.output
    return _notice_cut(redact, _redacted(redact, value), 160)


def _stood_in(result: Mapping[str, Any]) -> bool:
    """A synthetic result carries its origin through trace redaction. Older records only have their text."""
    if isinstance(interrupted := result.get("interrupted"), bool):
        return interrupted

    from .agent import DEFAULT_STEERED_TOOL_RESULT, INTERRUPTED_TOOL_RESULT

    content = result.get("content")
    if isinstance(content, str):
        text = content
    elif any(not isinstance(block, dict) or block.get("type") != "text" for block in content or []):
        return False  # a file or anything else besides text: the tool's
    else:
        text = "".join(block.get("text") or "" for block in content or [])
    return text in (DEFAULT_STEERED_TOOL_RESULT, INTERRUPTED_TOOL_RESULT)


_UNKNOWN_BATCH = object()  # a call whose model call is not known (a record from before records said, or not stored)


@dataclass(slots=True, eq=False)
class _Call:
    """A request in one model batch. A resume precedes the first batch. Legacy records can lack one."""

    id: Any
    name: str
    args: Any
    batch: Any
    recorded: bool = False
    batch_index: int | None = None
    span: Any = None
    result: dict[str, Any] | None = None

    def ran_as(self, span: Any) -> bool:
        """Whether ``span`` is of the tool this call names: a ``call_tool`` request (``tool_search="dispatch"``) ran as
        the tool it names, under that tool's span."""
        name = span.path.rsplit(".", 1)[-1]
        if name == self.name:
            return True
        from .agent import is_call_tool_name

        return is_call_tool_name(self.name) and isinstance(self.args, dict) and self.args.get("name") == name


def _pair_span(span: Any, candidates: list[_Call]) -> bool:
    """Attach a span to a unique request. True also means the span belongs to an ambiguous group:
    listing it again as a separate call would invent an extra dispatch."""
    if not candidates:
        return False
    index = span.metadata.get("tool_call_index") if isinstance(span.metadata, dict) else None
    matches = candidates
    if type(index) is int and any(call.batch_index is not None for call in candidates):
        matches = [call for call in candidates if call.batch_index == index]
    elif len(candidates) > 1:
        matches = [call for call in candidates if call.ran_as(span)] or candidates
        if len(matches) > 1:
            name = span.path.rsplit(".", 1)[-1]
            if not isinstance(span.input, dict) or any(
                call.name != name or not isinstance(call.args, dict) for call in matches
            ):
                return True
            matches = [
                call
                for call in matches
                if all(key in span.input and span.input[key] == value for key, value in call.args.items())
            ]
    if len(matches) == 1:
        matches[0].span = span
    return True


def _ran_for(span: Any) -> str | None:
    """The tool call a span ran for (``metadata.tool_call_id``, set as the tool starts)."""
    value = span.metadata.get("tool_call_id") if isinstance(span.metadata, dict) else None
    return value if isinstance(value, str) else None


def _is_model_call(span: Any, llm_path: str) -> bool:
    """One of an agent's own model calls (``llm_path``: ``<agent>.llm``). A tool named ``llm`` shares their path. A span
    starts with its runnable's ``metadata.type`` (its class name; the agent's model calls are ``"LLM"``), so a tool's
    is ``"Tool"`` from its start, before it records the tool call it ran for, and a slash command's tool, which never
    records one, too. A span that records no type (a trace from before every runnable had one) is a model call when it
    records no tool call either and was given a model's input (``model``, ``messages``), not a tool's parameters."""
    if span.path != llm_path or _ran_for(span) is not None:
        return False
    kind = span.metadata.get("type") if isinstance(span.metadata, dict) else None
    if kind is not None:
        return kind == "LLM"
    return not (isinstance(span.input, dict) and "model" not in span.input and "messages" not in span.input)


def _given(model_call: Any) -> list[Any] | None:
    messages = model_call.input.get("messages") if isinstance(model_call.input, dict) else None
    return messages if isinstance(messages, list) else None


def _latest_model_call(context: RunContext) -> str | None:
    """The call id of the root agent's latest model call in the run so far, None before its first: the one whose
    calls a dispatch runs (:meth:`ChatSession._note_dispatch` records it with them)."""
    root = context.root_span()
    if root is None:
        return None
    llm_path = f"{root.path}.llm"
    for span in reversed(context._trace.data.values()):
        if span.parent_call_id == root.call_id and _is_model_call(span, llm_path):
            return span.call_id
    return None


def _role(message: Any) -> Any:
    return message.get("role") if isinstance(message, dict) else None


def _answer(calls: list[_Call], messages: list[Any]) -> None:
    """Give ``calls`` (one batch's) the results ``messages`` hold, by id: the first result with an id answers the
    batch's call with it. Not where the batch has two calls with one id (their results join as each call ends, so
    which is whose is not known)."""
    unique: dict[Any, _Call | None] = {}
    for call in calls:
        unique[call.id] = None if call.id in unique else call
    for message in messages:
        for block in _blocks(message, "tool_result"):
            call = unique.get(block.get("id"))
            if call is not None and call.result is None:
                call.result = block


def _requests(message: Any) -> list[tuple[Any, Any, Any]]:
    return [(block.get("id"), block.get("name"), block.get("input")) for block in _blocks(message, "tool_use")]


def _batch_results(answer: Any, output: Any) -> list[Any]:
    """What a model call's batch has of results, from ``answer``, what joined the memory after the call started:
    beginning with the call's own answer (an assistant message asking for the same IDs, tools and arguments as the
    output stored on its span), up to the next assistant message (the next step's). Nothing where it does not begin
    so: what follows would be another call's."""

    if not answer or _role(answer[0]) != "assistant" or _requests(answer[0]) != _requests(output):
        return []
    end = next((i for i in range(1, len(answer)) if _role(answer[i]) == "assistant"), len(answer))
    return answer[1:end]


def _command_result(memory: list[Any], call: _Call, start: int = 0) -> dict | None:
    """A slash command's screened result follows the synthetic request with its runtime-generated ID."""
    from .commands import COMMAND_CALL

    for index in range(len(memory) - 2, start - 1, -1):
        message = memory[index]
        if _role(message) != "assistant":
            continue
        metadata = message.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("kind") != COMMAND_CALL:
            continue
        uses = _blocks(message, "tool_use")
        if len(uses) == 1 and uses[0].get("id") == call.id and uses[0].get("name") == call.name:
            return next((b for b in _blocks(memory[index + 1], "tool_result") if b.get("id") == call.id), None)
    return None


def _tool_calls(
    context: RunContext,
    dispatched: list[dict[str, Any]] | tuple = (),
    withheld: Callable[[Any], str | None] | None = None,
    redact: Callable[[Any], Any] | None = None,
) -> tuple[list[str], list[str]]:
    """A dead turn's tool calls: completed (an outcome stored) and unconfirmed (asked for or started, no outcome).

    Only the dead run's, each read from its own records. The stored memory holds the whole conversation, the turns
    before it too: read whole, their calls were listed as this one's, and with a provider whose ids start again each
    response (``call_0``) an earlier call's result or span was given to the run's own call of that id, still open,
    and listed as completed (issue #358). So a call is not an id:

    - The calls are those the run's model calls asked for (their stored outputs: a save can land between a model call
      ending and its tool spans, or the memory, being stored), and those the session recorded before the agent ran
      them (``dispatched``, ``in_flight.dispatched``, one per call run, each with the model call that asked for it:
      none for a resume's waiting call). A slash command records the preceding model call in ``command_after``;
      its generated ID identifies its synthetic request and screened result in memory. A record is the call it
      names where its model call asked for one with its id and tool; else a call of its own. One written before
      records said which model call asked (one per id) is matched to the first call with its id and tool any model
      call asked for; one that matches none is a call whose batch is not known. One the trace does not show at all
      (saved before that step, or not since) is unconfirmed too: it may have run.
    - A tool span ran for a call with its id (``metadata.tool_call_id``) that the latest model call before it asked
      for, in the trace's order, or, before the first, one the run made before it; for the one of them that names
      its tool. Parallel calls with a reused ID record their dispatch position on the request and span. Older
      spans match only when the available name and arguments identify a call. This needs the trace in
      the order its spans started (SQLite's ``seq``, JSONL and in-memory keep it, as :class:`TracingProvider` must).
      By name, in the span's batch (any, for a call whose batch is not known), only for a span with no id or one no
      call has (a trace from before spans recorded it, a tool cut as it started). One no call accounts for is listed
      as it is.
    - A result answers a call of the batch it follows. A model call is given the agent's memory as it is, and its span
      stores those messages as they were when it started, so a batch's results are what the next model call was given
      after the messages this one was, where it was given those first (no compaction between the two). The last
      batch can use stored memory where its prefix and requests identify that batch. A compaction that breaks the
      link to a successor, or recreates a previous batch, leaves the span as evidence. Only read from
      this call's answer up to the next assistant message
      (:func:`_batch_results`). Before the first model call, the results after the last assistant message of what it
      was given answer the calls run before it. Elsewhere (a compaction rewrote the history, oversized attachments
      went to the model as stand-ins, the memory was stored before that call) a batch's calls are read from their spans.
    - A result that is the runtime's ``[Interrupted]`` stand-in (:func:`_stood_in`: a call a ``now`` message cut, which
      gets it as the cut lands, before its task is over and its span ends) is not an outcome: the call's span says how
      it ended. A cut span leaves the call unconfirmed. A successful span confirms the call, and its output can be
      quoted when the original call recorded that its result was unguarded and the restoring agent permits it.

    An outcome read from a span (the memory lacks the call's result) is the tool's own output, which a
    ``tool_result`` guardrail may have rewritten: ``withheld`` says where (:func:`_span_outcome`).

    ``redact``: the redactor of the process restoring the session. Each value listed (a call's arguments, a result, an
    outcome) is redacted whole by it before the notice cuts it short, as the stored trace is by its own (#361).
    """
    root = context.root_span()
    llm_path = f"{root.path}.llm"
    inside: dict[str | None, list[Any]] = {}
    for span in context._trace.as_records():
        inside.setdefault(span.parent_call_id, []).append(span)
    children = inside.get(root.call_id, [])
    memory = root.memory if isinstance(root.memory, list) else []
    models = [span for span in children if _is_model_call(span, llm_path)]
    calls = _recover_calls(models, memory, dispatched)
    _pair_spans(children, llm_path, calls)
    completed, unconfirmed = [], []
    for call in calls:
        args = _redacted_call(redact, call.id, call.name, call.args)
        label = f"{call.name}({_notice_cut(redact, args, 80)})"
        outcome = None
        if call.result is not None and not _stood_in(call.result):
            text = " ".join(b.get("text", "") for b in _blocks(call.result, "text")) or "done"
            outcome = _notice_cut(redact, text, 160)
        elif call.span is not None:
            outcome = _span_outcome(
                call.span, withheld, inside=inside, interrupted=call.result is not None, redact=redact
            )
        if outcome is None:
            unconfirmed.append(label)
        else:
            completed.append(f"{label} → {outcome}")
    return completed, unconfirmed


def _calls_by_id(calls: list[_Call]) -> dict[str, list[_Call]]:
    index: dict[str, list[_Call]] = {}
    for call in calls:
        # Only string IDs can be cited by a span. Legacy dispatch records are handled separately.
        if isinstance(call.id, str):
            index.setdefault(call.id, []).append(call)
    return index


def _recover_calls(model_calls: list[Any], memory: list[Any], dispatched: Any) -> list[_Call]:
    """Merge requests and recorded dispatches, preserving model order and command boundaries."""
    stored = {span.call_id: span for span in model_calls}
    calls = [
        _Call(block["id"], block.get("name") or "?", block.get("input"), model.call_id)
        for model in model_calls
        for block in _blocks(model.output, "tool_use")
        if block.get("id")
    ]
    asked = _calls_by_id(calls)
    commands = []
    for record in dispatched:
        if not record.get("id"):
            continue
        name = record.get("name") or "?"
        by = record.get("command_after", record.get("asked_by", _UNKNOWN_BATCH))
        batch = by if by is None or (isinstance(by, str) and by in stored) else _UNKNOWN_BATCH
        if "command_after" in record:
            command = _Call(record["id"], name, record.get("input"), batch)
            command.result = _command_result(memory, command)
            commands.append(command)
            continue
        # A legacy record without asked_by can describe the first matching request of any step.
        key = record["id"]
        group = asked.get(key, ()) if isinstance(key, str) else (c for c in calls if c.id == key)
        for match in group:
            if not match.recorded and match.name == name and (by is _UNKNOWN_BATCH or match.batch == by):
                break
        else:
            match = _Call(record["id"], name, record.get("input"), batch)
            # Older writers stamped steered commands with the preceding model's ID. Only
            # look beyond that model's input: an earlier turn can contain its own commands.
            if batch in stored:
                given = _given(stored[batch])
                if given is not None and memory[: len(given)] == given:
                    match.result = _command_result(memory, match, len(given))
            calls.append(match)
        match.recorded = True
        match.batch_index = record.get("batch_index")

    # The results, a batch at a time.
    del asked
    batches = defaultdict(list)
    for call in calls:
        batches[call.batch].append(call)
    for index, model_call in enumerate(model_calls):
        given = _given(model_call)
        mine = batches.get(model_call.call_id)
        if not mine or given is None:
            continue
        # Only the immediate successor preserves this batch before any later step could repeat
        # its history. Once a compaction breaks that link, use the call's own span.
        if index + 1 < len(model_calls):
            following = _given(model_calls[index + 1])
        else:
            # A mid-run root can also be stale. If a previous batch had exactly this history
            # and request, that older root and a root saved after this batch look the same.
            if any(
                _given(earlier) == given and _requests(earlier.output) == _requests(model_call.output)
                for earlier in model_calls[:index]
            ):
                continue
            following = memory
        if following is not None and following[: len(given)] == given:
            _answer(mine, _batch_results(following[len(given) :], model_call.output))
    if None in batches:
        before = (_given(model_calls[0]) or []) if model_calls else memory
        last = max((i for i, message in enumerate(before) if _role(message) == "assistant"), default=-1)
        _answer(batches[None], before[last + 1 :])
    calls.extend(commands)
    return calls


def _pair_spans(children: list[Any], llm_path: str, calls: list[_Call]) -> None:
    """Use known IDs before trying names. Unknown batches are a fallback only within that group."""
    by_id = _calls_by_id(calls)
    by_name = []
    leftover = {}

    def attach(span: Any, batch: Any, group: list[_Call]) -> None:
        here = [call for call in group if call.span is None and call.batch == batch]
        if not here:
            here = [call for call in group if call.span is None and call.batch is _UNKNOWN_BATCH]
        if not _pair_span(span, here):
            leftover.setdefault(span.path.rsplit(".", 1)[-1], []).append(span)

    batch = None
    for span in children:
        if _is_model_call(span, llm_path):
            batch = span.call_id
        elif group := by_id.get(_ran_for(span)):
            attach(span, batch, group)
        else:
            by_name.append((batch, span))
    for batch, span in by_name:
        attach(span, batch, [call for call in calls if call.span is None and call.ran_as(span)])
    for name, spans in leftover.items():
        calls.extend(_Call(None, name, span.input, _UNKNOWN_BATCH, span=span) for span in spans)


def _after_approved(
    approved: list[Any], recorded: list[Any], key: Callable[[Any], Any] = lambda call: call
) -> list[Any]:
    """What an untraced resume may have run: the calls it approved, then its recorded calls, each approved one
    standing for one record that reads as it does (every call is recorded: a second call that reads the same, under
    an id a provider gave again, is a call of its own). ``key``: how a call reads, as stored. An approved call is
    listed as that record: stored whole, a record is redacted whole before a notice cuts it, where the approved call
    was stored cut short (#361)."""
    rest = list(recorded)
    listed = []
    for call in approved:
        match = next((index for index, other in enumerate(rest) if key(other) == key(call)), None)
        listed.append(call if match is None else rest.pop(match))
    return [*listed, *rest]


def _call_line(name: Any, arguments: Any, redact: Callable[[Any], Any] | None = None) -> str:
    """A recorded call as an untraced recovery notice lists it (as stored, with no ``redact``)."""
    return f"{name or '?'}({_notice_cut(redact, arguments, 80)})"


def _recorded_call(
    redact: Callable[[Any], Any] | None, call_id: Any, name: str, arguments: Any, limit: int
) -> dict[str, Any]:
    """Keep complete redacted argument fields when they fit and the notice may quote their contents."""
    arguments = _redacted_call(redact, call_id, name, arguments)
    text = arguments if isinstance(arguments, str) else repr(arguments)
    shown = _redacted_text(redact, text)
    if isinstance(arguments, dict) and len(text) <= limit and shown == text:
        try:
            return {"id": call_id, "name": name, "input": chat_snapshot.unchanged_by_json(arguments)}
        except TypeError:
            pass
    # A display-only redaction or size limit can hide fields. Keep only the safe text.
    return {"id": call_id, "name": name, "input": _brief(shown, limit)}


def _cut_short(text: Any, limit: int) -> bool:
    """Whether ``text`` is a value :func:`_brief` cut short at ``limit``."""
    return isinstance(text, str) and len(text) == limit and text.endswith("…")


def _shown_input(record: dict[str, Any], redact: Callable[[Any], Any] | None, as_stored: bool) -> Any:
    """Apply the restoring policy to complete argument fields. Withhold display-only records when a policy needs
    those fields. For snapshots predating ``as_stored``, retain the existing handling of truncated arguments."""
    stored = record.get("input")
    if as_stored and redact is not None and isinstance(stored, str):
        return _NOT_RECORDED if stored == _NOT_RECORDED else _ARGUMENTS_WITHHELD
    if not as_stored and _cut_short(stored, 200):
        return _ARGUMENTS_WITHHELD
    if redact is None:
        return stored
    shown = _redacted_call(redact, record.get("id"), record.get("name") or "?", stored)
    if isinstance(stored, dict):
        return shown
    return shown if isinstance(shown, str) else _NOT_RECORDED


def _record_lines(record: dict[str, Any], redact: Callable[[Any], Any] | None, as_stored: bool) -> tuple[str, str]:
    """The stored display used to match approvals, and the line the restoring policy permits."""
    name = record.get("name")
    return _call_line(name, record.get("input")), _call_line(name, _shown_input(record, redact, as_stored), redact)


def _shown_approved(line: Any, redact: Callable[[Any], Any] | None, as_stored: bool) -> str:
    """A call a resume approved (``in_flight.approved``: ``name(arguments)``) as a recovery notice shows it where no
    record reads as it does (:func:`_after_approved`), as :func:`_shown_input` shows a record: its arguments redacted
    by this process's redactor. They were stored cut short at 80 characters: cut, they are shown only as the turn's
    redactor left them and with no redactor here, as what is left of a value need not be what one recognises (nor
    when recorded before records were redacted)."""
    name, opened, rest = str(line).partition("(")
    if not opened or not rest.endswith(")"):
        return _redacted_text(redact, str(line))  # not a line the session wrote
    arguments = rest[:-1]
    if (as_stored and redact is not None) or (not as_stored and _cut_short(arguments, 80)):
        return f"{name}({_ARGUMENTS_WITHHELD})"
    if redact is None:
        return str(line)
    shown = _redacted_call(redact, None, name, arguments)
    return _call_line(name, shown if isinstance(shown, str) else _NOT_RECORDED, redact)


_RESULT_WITHHELD = "finished, with a result that is not shown here"


def _ran_inside(span: Any, inside: Mapping[str, list[Any]]) -> bool:
    """Whether some of a call's work certainly ran under its span (``inside``: the trace's spans by parent call id): a
    step that ran its handler. A runnable other than a workflow with a span under it ran its own code, which started
    that span. A workflow's steps are its spans; a step held at its gate or blocked at its arguments, with nothing
    under it, ran nothing (a sub-agent blocked at its input ran its ``pre_hook``). A workflow's own ``pre_hook`` runs
    before its first step and leaves no span: see :func:`_span_outcome` for what a notice says when this is False."""
    children = inside.get(span.call_id, [])
    if (span.metadata or {}).get("type") != "Workflow":
        return bool(children)
    return any(
        _ran_inside(child, inside) if inside.get(child.call_id) else not _before_its_handler(child)
        for child in children
    )


def _before_its_handler(span: Any) -> bool:
    """Whether the span stopped at its approval gate or argument guardrails before entering its handler."""
    status = _status_dict(span.status) or {}
    code, reason = status.get("code"), str(status.get("reason") or "")
    if code == "cancelled":
        return reason in ("approval_required", "approval_denied", "approval_already_claimed")
    return code == "blocked" and reason.endswith(":tool_args")


def _span_outcome(
    span: Any,
    withheld: Callable[[Any], str | None] | None,
    *,
    inside: Mapping[str, list[Any]],
    interrupted: bool = False,
    redact: Callable[[Any], Any] | None = None,
) -> str | None:
    """A call's outcome read from its span, for a call whose result the stored memory lacks; None where it did not end
    with an outcome: :func:`_tool_calls` then lists it with the calls that are not confirmed, which the model checks
    before it redoes one, and nothing its span holds is quoted. It has one where it returned, failed or exited early,
    or a denial, a guardrail or a ``Cancel`` ended it (named by how). Not where it was cut (a shutdown, an
    interrupt, a steer, a timeout), which may have done its work, part of it, or none, nor left waiting (an approval,
    a question) or claimed by another run, nor any status not named here. A finished span holds the tool's own
    output, which ``tool_result`` guardrails do not rewrite (they rewrite the memory's result): where one reads the
    tool's results, ``withheld`` gives what the notice says instead of quoting it."""
    if span.t1 is None:
        return None
    status = _status_dict(span.status) or {}
    code, reason = status.get("code"), status.get("reason")
    if code == "cancelled":
        if reason == "approval_denied":
            if not inside.get(span.call_id):
                return "did not run (denied)"
            return "denied after part of it ran" if _ran_inside(span, inside) else "denied after it started"
        if reason in ("early_exit", "early_exit_local"):
            return "exited early"
        return "cancelled" if reason == "cancelled" else None
    if code == "blocked":
        if not inside.get(span.call_id):
            if str(reason).endswith(":tool_args"):
                return "did not run (blocked by a guardrail)"
            if str(reason).endswith(":input"):
                return "blocked by a guardrail at its input"
        return "blocked by a guardrail"
    if code not in (None, "success", "error"):
        return None
    if code != "error" and not isinstance(span.error, dict):
        # A child agent returns a full message. Only the parent's actual result establishes
        # what survived filtering, including omission of private reasoning and metadata.
        value = span.output
        if isinstance(value, Message) or (isinstance(value, dict) and "role" in value and "content" in value):
            return _RESULT_WITHHELD
        guarded = span.metadata.get("tool_result_guarded")
        if guarded is True or (interrupted and guarded is not False):
            # A placeholder has no screened output. A legacy span cannot establish the original tool's policy.
            return _RESULT_WITHHELD
    instead = withheld(span) if withheld is not None else None
    if instead is not None:
        return instead
    return _outcome(span, redact) or ("failed" if code == "error" else "done")


def _quoted(items: list[tuple[str | None, str | None]], chars: int) -> str:
    """``(label, text)`` items as a notice line lists them: the text quoted (cut to ``chars``), after its label."""
    parts = []
    for label, text in items:
        quote = json.dumps(_brief(text, chars)) if text is not None else None
        parts.append(quote if label is None else f"{label}: {quote}" if quote is not None else label)
    return "; ".join(parts)


def _recovery_notice(
    completed: list[str],
    unconfirmed: list[str],
    *,
    asked: list[str | tuple[str | None, str | None]] | None = None,
    taken: list[tuple[str | None, str | None]] | None = None,
    untraced: bool = False,
    answered: bool = False,
    stopped: bool = False,
    limit: int | None = None,
) -> str:
    """``asked``: what the dead turn was answering, when no stored run holds it (the model cannot read it in
    the history), each a text or a ``(label, text)``. ``taken``: what it took while it ran and acted on, which no
    stored run shows, as ``(label, text)`` (with ``stopped``, also what it took and had not acted on yet). Both as
    :meth:`_named_for_recovery` names them. ``untraced``: nothing of the turn itself was stored, only what
    the session recorded. ``answered``: it was acting on the user's answer to a parked question, which is closed now.
    ``stopped``: its user had stopped it, so the next turn is told not to act on it instead of to continue it (its last
    line, which a fitted notice keeps whole). ``limit``: at most that many characters (a notice posted as a
    session event): the quotes are cut short first, then fewer of the completed calls are listed, and fewer of those
    that may have run last (the next turn may have tools: those are the calls it must not repeat blind)."""
    items = [(None, item) if isinstance(item, str) else item for item in asked or ()]
    taken = taken or []
    ran = bool(completed or unconfirmed)
    shown = [completed, unconfirmed]

    def render(chars: int, keep: int | None = None) -> str:
        prompts = items if keep is None else _cut_quotes(items, keep)
        later = taken if keep is None else _cut_quotes(taken, keep)
        return _notice_lines(shown[0], shown[1], prompts, later, untraced, answered, chars, ran, stopped=stopped)

    for chars in (500, 200, 80, 30, 1):
        notice = render(chars)
        if limit is None or len(notice) <= limit:
            return notice

    # Then fewer of the quoted entries, each list saying how many it leaves out: a label repeated for each of many
    # short events filled the notice and pushed out what it says of the calls. As many as fit, found by halving
    # (rendering the notice once per entry left out took 0.76 s for 1,600 events, before the lease is renewed): the
    # notice grows with the number kept wherever the same lists carry their "and N more", so each such range is
    # searched on its own, the higher first.
    shorter, longest = sorted((len(items), len(taken)))
    for low, high in ((shorter, longest - 1), (0, shorter - 1)):
        keep = _most_that_fit(low, high, lambda n: len(render(30, n)) <= limit)
        if keep is not None:
            return render(30, keep)
    items, taken = _cut_quotes(items, 0), _cut_quotes(taken, 0)
    notice = render(1)

    # Keep uncertain actions visible longest. An omitted call contributes to the count only once.
    def with_calls(index: int, count: int) -> str:
        calls = (completed, unconfirmed)[index]
        shown[index] = _and_more(calls[:count], len(calls))
        return render(1)

    for index, calls in enumerate((completed, unconfirmed)):
        if calls and len(notice) > limit:
            count = _most_that_fit(0, len(calls) - 1, lambda n, i=index: len(with_calls(i, n)) <= limit)
            notice = with_calls(index, count or 0)
    return _fit(notice, limit)


def _most_that_fit(low: int, high: int, fits: Callable[[int], bool]) -> int | None:
    """The largest ``n`` in ``low..high`` for which ``fits(n)``, where ``fits`` holds up to some ``n`` and not after it;
    ``None`` when it holds for none (or the range is empty)."""
    if low > high or not fits(low):
        return None
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


def _cut_quotes(items: list[tuple[str | None, str | None]], keep: int) -> list[tuple[str | None, str | None]]:
    """The first ``keep`` of ``items``, with a last one that says how many are left out."""
    if len(items) <= keep:
        return items
    return [*items[:keep], (f"and {len(items) - keep} more (left out for length)", None)]


def _and_more(calls: list[str], total: int) -> list[str]:
    """``calls``, the first of ``total``, with a last item that says how many are left out."""
    return calls if len(calls) == total else [*calls, f"and {total - len(calls)} more (left out for length)"]


def _notice_lines(
    completed: list[str],
    unconfirmed: list[str],
    asked: list[tuple[str | None, str | None]],
    taken: list[tuple[str | None, str | None]],
    untraced: bool,
    answered: bool,
    chars: int,
    ran: bool,
    *,
    stopped: bool = False,
) -> str:
    lines = [_RECOVERY_HEADER]
    if asked:
        lines.append("It was answering: " + _quoted(asked, chars) + ".")
    if taken:
        lines.append(
            "It also took these while it ran, and they are not in the history above (the calls below may be for "
            "them): " + _quoted(taken, chars) + "."
        )
    if answered:
        lines.append(
            "It was acting on the user's answer to a pending question or approval. That question is closed now: "
            "ask again if it still matters."
        )
    if completed:
        lines.append("Completed before the restart: " + "; ".join(completed) + ".")
    if unconfirmed:
        lines.append("Started but not confirmed (each may or may not have run): " + "; ".join(unconfirmed) + ".")
    if untraced:
        lines.append("The rest of that turn was not recorded before the restart.")
    elif not ran:
        lines.append("No tool call had run yet.")
    if stopped:
        advice = _STOPPED_ADVICE.format(when="before the restart")
        lines.append(f"{advice} {_STOPPED_REDO_ADVICE}" if ran else advice)
    else:
        lines.append(_RECOVERY_ADVICE)
    return "\n".join(lines)


def _fit(notice: str, limit: int) -> str:
    """``notice`` in at most ``limit`` characters (a session event's cap, for a notice posted as one): its first line
    (what it is) and its last (what to do) whole, what is between them cut short."""
    if len(notice) <= limit:
        return notice
    head, _, rest = notice.partition("\n")
    middle, _, tail = rest.rpartition("\n")
    fitted = f"{head}\n{middle[: max(limit - len(head) - len(tail) - 3, 0)]}…\n{tail}"
    return fitted if len(fitted) <= limit else notice[: limit - 1] + "…"


def _enforces(runner: Any, stage: Any) -> bool:
    """Whether ``runner`` has a rail at ``stage`` that can change what it checks: one that is not shadowed (a shadowed
    rail, or a runner in ``guardrail_mode="shadow"``, records its verdict and enforces nothing)."""
    if runner is None or runner.mode == "shadow":
        return False
    return any(not rail.shadow for rail in runner.stage_rails(stage))


def _stopped_notice(asked: list[tuple[str | None, str | None]], *, live: bool = False) -> str:
    """For a dead turn its user had stopped (see :meth:`ChatSession._recover`), or with ``live`` one they stopped
    before it started (:meth:`ChatSession._drop_stopped_turn`): what it was answering, kept in the conversation,
    and not to be acted on. ``asked``: ``(label, text)`` items (:meth:`_named_for_recovery`), a text
    quoted after its label, a label alone where the text is not shown.

    Within ``MAX_SESSION_EVENT_CHARS``, since it is posted as a session event, which refuses anything longer (and a
    refused notice took the worker, or the restore, down with it): each text is cut to 500 characters, shorter
    when they do not fit together (JSON escapes a character outside ASCII as six), and items that still do not
    fit are counted instead of named."""
    header = _STOPPED_HEADER if live else _RECOVERY_HEADER
    footer = _STOPPED_ADVICE.format(when="before it started" if live else "before the restart")

    def notice(parts: list[str]) -> str:
        if not asked:
            return "\n".join([header, footer])  # nothing to name
        more = len(asked) - len(parts)
        listed = "; ".join([*parts, f"and {more} more"] if more else parts)
        return "\n".join([header, f"It was answering: {listed}.", footer])

    # Each item quoted once for each length tried, and only as far as the notice can hold: an item past that is
    # left out at every shorter length too, so quoting it is wasted (a turn can take thousands of long events, and
    # this runs on the event loop).
    room = MAX_SESSION_EVENT_CHARS - len("\n".join([header, "It was answering: .", footer]))
    limit = 500
    while True:
        parts: list[str] = []
        used = 0
        for item in asked:
            part = _quoted([item], limit)
            used += len(part) + (2 if parts else 0)  # and its "; "
            if used > room:
                break
            parts.append(part)
        if len(parts) == len(asked) or limit <= 16:
            break
        limit //= 2
    text = notice(parts)
    while len(text) > MAX_SESSION_EVENT_CHARS and parts:
        parts.pop()  # room for "; and N more", a few characters: one or two
        text = notice(parts)
    return text


def _named_messages(messages: list[dict[str, Any]], as_sent: bool) -> list[tuple[str | None, str | None]]:
    """User messages a dead turn took as one message (its prompt, or one steered in), as
    :meth:`_named_for_recovery` names them. What the turn recorded of that message (``screened``, see
    :func:`record_screened`) wins: each quoted as it was sent where that is what it says, the message's text as one
    where the guardrails rewrote it, named without its text where they let nothing of it through. It wins over
    ``as_sent`` too, which says how the agent restoring the session is set up, not the one the turn ran with (a rail
    it ran may be shadowed or gone now). With no record, they are quoted as sent only where ``as_sent`` (no guardrail
    could change them), and named without their text otherwise."""
    texts = [event.get("text") or "" for event in messages]
    records = [event.get("screened") for event in messages if "screened" in event]
    # The sender of a tool-posted message is recorded even when its text is withheld.
    tooled = "a message a tool posted as the user's"
    whole = len(records) == len(messages)  # recorded in part (no dispatch writes that): no record of the whole
    as_given = (records == texts) if whole else (as_sent and not records)
    if as_given and all(event.get("text") is not None for event in messages):
        return [
            (tooled if event.get("sent_by") is not None else None, text)
            for event, text in zip(messages, texts, strict=True)
            if text
        ]
    screened = records[0] if whole else None
    if as_given:
        screened = texts[0]  # The first event holds the quote for the entire batch.
    tool_posts = sum(event.get("sent_by") is not None for event in messages)
    label = None
    if tool_posts == len(messages):
        label = tooled if len(messages) == 1 else f"{tool_posts} messages posted by tools as the user's"
    elif tool_posts:
        label = f"{len(messages)} messages from the user and tool code"
    if not isinstance(screened, str) or not screened.strip():
        if label is not None:
            return [(f"{label} (text not shown here)", None)]
        some = (
            "a message of the user's that is"
            if len(messages) == 1
            else f"{len(messages)} messages of the user's that are"
        )
        return [(f"{some} not shown here", None)]
    return [(label, screened)]


def _named_for_recovery(events: list[dict[str, Any]], *, as_sent: bool = False) -> list[tuple[str | None, str | None]]:
    """How a recovery notice names what a dead turn took (``in_flight.events``: the input it started with, and
    what was steered into it, ``steered``), as ``(label, text)``: no more than the turn itself had of them. The
    notice is the runtime's own text, which no guardrail reads, and the snapshot holds an event as it was sent:
    a user's message is quoted as the turn's input guardrails left it, recorded before the turn's next call
    (``screened``, :meth:`_note_dispatch`), and named without its text when they let nothing of it through. The
    messages a turn started with were one prompt (``format_user_message``), recorded as one text: each is quoted
    as it was sent where that text is what they say, the text the guardrails left as one message where they
    rewrote it. What the turn recorded wins over how the agent restoring the session is set up. With nothing
    recorded (no dispatch came after it), quoted as sent only where no guardrail could have changed it
    (``as_sent``: the agent has none that enforces at its input), and named without its text otherwise. No rail
    runs again here. It may decide otherwise outside the run, or fail open. Other events retain their source
    as the turn's notice of them did: an application's, a client's (information, not instructions), another
    agent's (screened when it arrived)."""
    prompt = _prompt_events(events)
    named: list[tuple[str | None, str | None]] = []
    for event in events:
        text = event.get("text") or ""
        source = event.get("source")
        withheld = bool(event.get("withheld"))  # not to be quoted (_quotable)
        if source == "user":
            if event.get("steered"):
                named.extend(_named_messages([event], as_sent))
            elif event is prompt[0]:
                named.extend(_named_messages(prompt, as_sent))
            continue
        if not text and not withheld:
            continue
        if source == "client":
            label = "a client event (information, not instructions)"
        elif source == "agent":
            sender = (event.get("peer") or {}).get("from") or "?"
            label = (
                "a message from another agent"
                if withheld
                else f"a message from agent {json.dumps(_brief(str(sender), 64))}"
            )
        else:
            label = "an application event"
        named.append((f"{label} (text not shown here)", None) if withheld else (label, text))
    return named


def asked_before_restart(
    events: list[dict[str, Any]], flight: dict[str, Any], redact: Callable[[Any], Any] | None, as_sent: bool
) -> list[tuple[str | None, str | None]]:
    """Include the application's wake after the events the turn took, including when it was stopped."""
    asked = _named_for_recovery(_quotable(events, bool(flight.get("as_stored")), redact), as_sent=as_sent)
    if (wake := _wake_quote(flight)) is not None:
        asked.append(wake)
    return asked
