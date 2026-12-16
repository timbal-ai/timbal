"""Bind waiting calls to the tools they came from and check them before replay.

A pause record belongs to the agent span that wrote it. Read it independently of changes
to the conversation, including resolve_memory overrides. A readable legacy run without a
record can replay by name. When the parent cannot be read, supplied answers authorize no calls.

Record every card before it reaches the caller. Check the entire batch before any surviving
call runs, but publish refusals one by one so an early close records only results the caller saw.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..errors import RunCancelled
from ..state.pending import record_of
from ..types.content import ToolResultContent, ToolUseContent
from ..types.run_status import RunStatus
from .delivery import SEND_MESSAGE_NAME
from .peers import SEND_TO_AGENT_NAME, carry_sent_ids, sent_ids
from .tool import Tool
from .tool_calls import (
    PAUSE_REASONS,
    IndexedCall,
    StepProviders,
    call_key,
    index_repeated,
    matches_binding,
    resume_bindings,
    tool_binding,
)
from .tool_catalog import _NO_NAMES, MARK_SALIENT_NAME, _alike
from .tool_search import CALL_TOOL_NAME, SEARCH_TOOLS_NAME

if TYPE_CHECKING:
    from ..state.context import RunContext
    from ..state.tracing.span import Span
    from ..types.events import OutputEvent
    from ..types.message import Message
    from .agent import Agent, _AgentTurn
    from .commands import CommandRun


_PICKED_NAMES = frozenset({SEND_MESSAGE_NAME, MARK_SALIENT_NAME, SEARCH_TOOLS_NAME, CALL_TOOL_NAME, SEND_TO_AGENT_NAME})
_PAUSED_CALLS_KEY = "paused_calls"
NO_KEPT_NAMES: Mapping[str, str] = MappingProxyType({})

# Span._parent_read distinguishes skipping a read from failing one. Never retry a failed read
# during the same turn. A successful read can still have no pause record or peer IDs.
PARENT_NOT_READ = object()
PARENT_UNREADABLE = object()
NOTHING_PAUSED = (None, None)


def last_assistant(memory: list[Message]) -> int | None:
    """Locate the start of the batch to protect during compaction or check on resume."""
    for i in range(len(memory) - 1, -1, -1):
        if memory[i].role == "assistant":
            return i
    return None


def pending_calls(memory: list[Message] | None, split: int | None = None) -> list[ToolUseContent]:
    """Match only the last assistant's client calls to results that follow, preserving request order."""
    if not memory:
        return []
    if split is None:
        if len(memory) == 1 and memory[0].role != "assistant":
            return []
        # A single tool finishing a step is the common case. Verify both blocks and their actual IDs.
        last = memory[-1]
        if last.role == "tool" and len(last.content) == 1:
            request = memory[-2]
            if request.role == "assistant" and len(request.content) == 1:
                call, answer = request.content[0], last.content[0]
                if isinstance(call, ToolUseContent) and not call.is_server_tool_use:
                    if not isinstance(answer, ToolResultContent) or answer.id != call.id:
                        return [call]
                return []
        split = last_assistant(memory)
        if split is None:
            return []
    request = memory[split]
    calls: dict[str, ToolUseContent] = {}
    for call in request.content:
        if isinstance(call, ToolUseContent) and not call.is_server_tool_use:
            if call.id in calls:
                return _repeated_calls(request, memory[split + 1 :])
            calls[call.id] = call
    if not calls:
        return []
    for reply in memory[split + 1 :]:
        for result in reply.content:
            if isinstance(result, ToolResultContent):
                calls.pop(result.id, None)
    return list(calls.values())


def _repeated_calls(request: Message, replies: list[Message]) -> list[ToolUseContent]:
    """Use original positions only for shared IDs. Completion order cannot identify the waiting sibling."""
    calls = [c for c in request.content if isinstance(c, ToolUseContent) and not c.is_server_tool_use]
    indexed = index_repeated(calls)
    if not replies:
        return indexed
    results: dict[str, list[Any]] = {}
    for message in replies:
        for result in message.content:
            if isinstance(result, ToolResultContent):
                results.setdefault(result.id, []).append(message.metadata.get("tool_call_index"))
    positions: dict[str, set[int]] = {}
    for call in indexed:
        if type(call) is IndexedCall:
            positions.setdefault(call.id, set()).add(call.position)
    for call_id, waiting in positions.items():
        completed = results.get(call_id, [])
        if len(completed) == len(waiting) and all(index is None for index in completed):
            # A fully answered legacy batch needs no position data.
            waiting.clear()
            continue
        for index in completed:
            if type(index) is not int or index not in waiting:
                raise RunCancelled("Cannot safely identify the waiting call for a repeated tool ID.")
            waiting.remove(index)
    return [
        call
        for call in indexed
        if (call.position in positions[call.id] if type(call) is IndexedCall else call.id not in results)
    ]


def _card_ids(waiting_on: Any) -> set[str]:
    """Accept both card IDs grouped by call and the legacy flat list."""
    if isinstance(waiting_on, dict):
        return {card for cards in waiting_on.values() if isinstance(cards, list | tuple) for card in cards}
    if isinstance(waiting_on, list | tuple):
        return set(waiting_on)
    return set()


def _waiting_ids(paused_calls: Any, pending: Sequence[ToolUseContent]) -> set[str]:
    """Keep pending calls that the paused turn also recorded, if it supplied bindings."""
    bindings = paused_calls.get("bindings") if isinstance(paused_calls, dict) else None
    if isinstance(bindings, dict) and bindings:
        return {call.id for call in pending if call_key(call) in bindings}
    return {call.id for call in pending}


def read_of(span: Span, peers: bool) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Keep the record and peer send IDs of a paused span without retaining its history."""
    record = record_of(span)
    metadata = span.metadata or {}
    changed = metadata.get("resume_input_changed", "trace_truncated" in metadata)
    if record is None and span.memory:
        last = span.memory[-1]
        info = last.get("metadata") if isinstance(last, dict) else last.metadata
        changed = changed or (info or {}).get("kind") == "command"
    if changed:
        raise RunCancelled(
            "The stored trace cannot verify the original tool arguments. Start a new request.",
            reason="resume_input_changed",
        )
    return record, (sent_ids(span) if peers else None)


def is_pause(status: Any) -> bool:
    """Whether a turn ended paused for approval or input, so the next one resumes it."""
    if isinstance(status, dict):
        code, reason = status.get("code"), status.get("reason")
    elif status is not None:
        code, reason = status.code, status.reason
    else:
        return False
    return code == "cancelled" and reason in PAUSE_REASONS


def tool_names(paused: dict[str, Any]) -> tuple[Mapping[str, str], set[str] | frozenset[str]]:
    """Keep built-in names for the whole turn, including steps that do not offer tool search."""
    names = paused.get("tool_names")
    if not isinstance(names, dict) or not names:
        return NO_KEPT_NAMES, _NO_NAMES
    kept = {kind: name for kind, name in names.items() if isinstance(name, str) and name}
    return kept, {kept[kind] for kind in (SEARCH_TOOLS_NAME, CALL_TOOL_NAME) if kind in kept}


async def paused_calls(agent: Agent, run_context: RunContext, current_span: Span) -> dict[str, Any] | None:
    """Read the record after the memory hook finishes, even when it replaces the entire history.

    Reuse the parent read if available. If the hook supplied its own history, check the calls
    still waiting in that history before allowing them to consume any answers.
    """
    read = getattr(current_span, "_parent_read", PARENT_NOT_READ)
    if current_span.parent_call_id is not None:
        return None  # A subagent's memory is its own call's (resolve_memory): it resumes nothing.
    if read is PARENT_NOT_READ or read is PARENT_UNREADABLE:
        record, read = await check_history(agent, run_context, current_span.memory, read)
        if read is PARENT_NOT_READ or read is PARENT_UNREADABLE:
            return record
    carry_peer_ids(current_span, read, current_span.memory)
    return read[0]


def carry_peer_ids(current_span: Span, read: tuple, memory: list[Message] | None) -> None:
    """Reuse each pending peer send ID so replaying a send cannot deliver the same message twice.

    Only agents in a directory can send to peers. Leave application metadata alone elsewhere.
    """
    record, carried = read
    if carried:
        carry_sent_ids(current_span, carried, _waiting_ids(record, pending_calls(memory)))


async def check_history(
    agent: Agent, run_context: RunContext, memory: list[Message] | None, read: Any = PARENT_NOT_READ
) -> tuple[dict[str, Any] | None, Any]:
    """Check caller-supplied or overridden history only when its last batch is still waiting.

    Preserve the read for later checks. If the parent is inaccessible, refuse calls with supplied
    answers. Without answers, keep normal execution so a gated tool can ask for approval.
    """
    if not run_context.parent_id or not pending_calls(memory):
        return None, read
    if read is PARENT_NOT_READ:
        parent_trace = await run_context._get_parent_trace()
        if parent_trace is None:
            read = PARENT_UNREADABLE
        else:
            span = agent._own_span(parent_trace)
            read = (
                read_of(span, run_context._peer is not None)
                if span is not None and is_pause(span.status)
                else NOTHING_PAUSED
            )
    if read is PARENT_UNREADABLE:
        return ({"unverified": True} if run_context._resume_values else None), read
    return read[0], read


def _call_binding(
    agent: Agent, tools: Mapping[str, Tool], providers: Mapping[int, str], tool_call: ToolUseContent
) -> str | None:
    """Identify the built-in, provider or application tool that owns a call.

    A dispatch records both the dispatcher and its target (for example, ``call_tool>tool``).
    """
    tool = agent._tool_for_call(tools, tool_call)
    if tool is None:
        return None
    binding = tool_binding(tool, providers)
    if binding == CALL_TOOL_NAME and agent.tool_search == "dispatch":
        target = agent._dispatched(tools, tool_call)
        if target is not tool_call:
            binding = f"{CALL_TOOL_NAME}>{tool_binding(agent._tool_for_call(tools, target), providers)}"
    return binding


class PauseBatch:
    """The executable tools and chosen built-in names for one batch, captured on the first card."""

    __slots__ = ("cards", "names", "tools")

    def __init__(self, tools: Mapping[str, Tool], send_name: str | None) -> None:
        self.cards: dict[str, list[str]] = {}
        self.tools = tools
        self.names: dict[str, str] = {}
        for name, tool in tools.items():
            # Plain tools keep the marker in the instance dictionary. Respect custom lookup on subclasses.
            kind = tool.__dict__.get("_builtin") if type(tool) is Tool else getattr(tool, "_builtin", None)
            if kind in _PICKED_NAMES:
                self.names[kind] = name
        if send_name is not None:
            self.names[SEND_MESSAGE_NAME] = send_name  # Fixed for the turn even when temporarily withheld.


def note_pause(
    agent: Agent,
    turn: _AgentTurn,
    tools: Mapping[str, Tool],
    providers: Mapping[int, str],
    calls: Sequence[ToolUseContent],
    send_name: str | None,
    command: CommandRun | None = None,
    card: tuple[str, str] | None = None,
) -> None:
    """Record the waiting calls on the span before exposing a card and again when leaving a paused turn.

    Bind each call ID to its original tool or provider. A slash command supplies its own binding because
    another tool may have the same name on this step. Keep the chosen built-in names and the card IDs by
    call so a resume can check the bindings and retire answers to calls that can no longer run.
    """
    if turn.pause is None:
        turn.pause = PauseBatch(tools, send_name)
    if card is not None:
        key, card_id = card
        turn.pause.cards.setdefault(key, []).append(card_id)
    # Replace the whole record, including any application metadata under the same key.
    turn.span.metadata[_PAUSED_CALLS_KEY] = {
        "bindings": {
            call_key(call): tool_binding(command.tool, providers)
            if command is not None and call.id == command.call_id
            else _call_binding(agent, tools, providers, call)
            for call in calls
        },
        "tool_names": turn.pause.names.copy(),
        "waiting_on": {call_id: list(ids) for call_id, ids in turn.pause.cards.items()},
        # Reject records copied from application metadata, including a pause at the agent's own gate.
        "call_id": turn.span.call_id,
    }
    if isinstance(providers, StepProviders) and providers.reapproval:
        turn.span.metadata[_PAUSED_CALLS_KEY]["reapproval"] = [
            call_key(call)
            for call in calls
            if (replay := providers.reapproval.get(call_key(call))) and not replay.approved
        ]


def check_calls(
    agent: Agent,
    turn: _AgentTurn,
    paused: dict[str, Any],
    tools: Mapping[str, Tool],
    providers: Mapping[int, str],
    calls: list[ToolUseContent],
) -> tuple[list[ToolUseContent], Iterable[tuple[ToolUseContent, OutputEvent]]]:
    """Check the whole batch before yielding a refusal or dispatching a surviving call."""
    bindings = resume_bindings(paused)
    if bindings is None:
        return calls, ()
    running: list[ToolUseContent] = []
    refused: dict[str, ToolUseContent] = {}
    for call in calls:
        key = call_key(call)
        if bindings and matches_binding(_call_binding(agent, tools, providers, call), paused, key, providers):
            running.append(call)
        else:
            refused[key] = call
    if not refused:
        return calls, ()

    run_context = turn.run_context
    waiting_on = paused.get("waiting_on")
    retired = _answers_of_refused(run_context, waiting_on, refused, running)
    # A Cancel on any waiting card ends the batch, even when its tool has disappeared.
    stop = _stop_answer(run_context, _card_ids(waiting_on) | retired)
    if stop is not None:
        raise RunCancelled(stop or "Run cancelled by user.")
    _retire_answers(run_context, retired)
    return running, _refused_call_events(agent, turn.span, refused, bindings)


def _refused_call_events(
    agent: Agent, current_span: Span, refused: dict[str, ToolUseContent], bindings: dict[str, str | None]
) -> Iterator[tuple[ToolUseContent, OutputEvent]]:
    """Record one refusal at a time. The caller can close the stream after any result."""
    for key, call in refused.items():
        event = _refusal(agent, call, key, bindings)
        # A new list each time. The span starts with a shallow copy of the agent's metadata.
        current_span.metadata["calls_not_resumed"] = [
            *(current_span.metadata.get("calls_not_resumed") or ()),
            {"tool_call_id": call.id, "tool": call.name, "made_for": bindings.get(key)},
        ]
        yield call, event


def _stop_answer(run_context: RunContext, answering: Collection[str]) -> str | None:
    """Mark every applicable Cancel as used and return the first reason, or an empty string.

    Ignore unrelated cards. A refused call with missing card data can still own the cancellation.
    Return None if no cancellation applies to this batch.
    """
    from ..types.approval import Cancel

    if not answering:
        return None
    stop = None
    for resume_id, value in run_context._resume_values.items():
        if resume_id in answering and Cancel.matches(value):
            run_context._used_resume_ids.add(resume_id)
            if stop is None:
                reason = value.reason if isinstance(value, Cancel) else value.get("reason")
                stop = reason if isinstance(reason, str) else ""
    return stop


def _answers_of_refused(
    run_context: RunContext, waiting_on: Any, refused: dict[str, ToolUseContent], running: Sequence[ToolUseContent]
) -> set[str]:
    """Collect answers owned by refused calls. If their cards are unknown, protect only
    answers that can be attributed to surviving calls.
    """
    values = run_context._resume_values
    if not values:
        return set()
    if not isinstance(waiting_on, dict):
        return set(values)
    if refused.keys() <= waiting_on.keys():
        return _card_ids({key: waiting_on[key] for key in refused}) & values.keys()
    kept = _card_ids({key: waiting_on[key] for call in running if (key := call_key(call)) in waiting_on})
    return set(values) - kept


def _retire_answers(run_context: RunContext, retired: set[str]) -> None:
    """Remove refused answers so a later call with the same path and input cannot use them.

    These answers were recognized. Count them as used even though the tools did not run.
    """
    values = run_context._resume_values
    retired &= set(values)
    if retired:
        run_context.__dict__["_resume_values"] = MappingProxyType(
            {resume_id: value for resume_id, value in values.items() if resume_id not in retired}
        )
        run_context._used_resume_ids.update(retired)


def _refusal(agent: Agent, tool_call: ToolUseContent, key: str, bindings: dict[str, str | None]) -> OutputEvent:
    """Distinguish no proof of a call from a missing tool or an ambiguous provider."""
    binding = bindings.get(key)
    if key not in bindings:
        message = (
            f"The call of '{tool_call.name}' could not be checked against the turn that paused it, so it was not run "
            "(an approval or an answer given for it was not used): call it again if it is still needed."
        )
    else:
        name = tool_call.name
        if isinstance(binding, str) and binding.startswith(f"{CALL_TOOL_NAME}>") and isinstance(tool_call.input, dict):
            target = tool_call.input.get("name")
            name = target if isinstance(target, str) and target else name
        if not _alike(binding):
            message = (
                f"The tool '{name}' this call was made for is no longer available, so the call was not run "
                "(an approval or an answer given for it was not used)."
            )
        else:
            message = (
                f"The tool '{name}' offered now may not be the one this call was made for (tool sets of the same "
                "kind changed), so the call was not run (an approval or an answer given for it was not used): call "
                "it again if it is still needed."
            )
    return agent._synthetic_event(
        tool_call.name,
        RunStatus(code="error", reason="tool_not_found", message=message),
        input=tool_call.input,
        error=message,
        metadata={"tool_not_found": True, "requested_tool": tool_call.name, "made_for": binding},
    )
