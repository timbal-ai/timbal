"""Tool delivery for agent turns.

The agent chooses the send tool's name and dispatches it like any other tool. This module
orders publication, screens fallback drafts and records what reached the user. It also
handles silent replies on text turns. No delivery state is shared between agent instances.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from typing import TYPE_CHECKING, Any

from ..guardrails.apply import message_text, record_guardrails_metadata, replace_message_text
from ..guardrails.types import GuardrailContext, GuardrailStage
from ..state import emit, get_run_context
from ..types.content import FileContent, TextContent, ThinkingContent, ToolUseContent
from ..types.events import DeltaEvent, OutputEvent
from ..types.message import Message
from ..types.run_status import RunStatus
from ..utils import dump
from .llm.prompt_cache import SystemPrompt
from .tool import Tool
from .turn_memory import pop_memory

if TYPE_CHECKING:
    from ..state.tracing.span import Span
    from .agent import Agent, _AgentTurn

SEND_MESSAGE_NAME = "send_message"
# Tool span metadata: the text a send_message call showed the user (becomes ToolResultContent.delivered).
DELIVERED_KEY = "delivered"
DEFAULT_DELIVERY_NOTE = (
    "Only what you send with {tool} reaches the user; the rest of your text is private and never shown. "
    "Send a short update while you work if it helps, and set end_turn=true on the last message of your turn. "
    "If nothing needs saying, send nothing: never send a message only to say there is nothing to report."
)
"""Appended to a root agent's system prompt with ``delivery="tool"``."""
# Runtime notices that ask for an answer without tools (see ``_take_back``).
_TOOLLESS_NOTICES = frozenset({"max_iter", "max_iter_notice", "denial_limit"})


def with_delivery_note(prompt: str | SystemPrompt | None, name: str) -> str | SystemPrompt:
    """Keep the chosen tool's instructions in the static prefix, ahead of any per-turn facts."""
    note = DEFAULT_DELIVERY_NOTE.format(tool=name)
    if isinstance(prompt, SystemPrompt):
        static = f"{prompt.static}\n\n{note}" if prompt.static else note
        return prompt.model_copy(update={"static": static})
    return f"{prompt}\n\n{note}" if prompt else note


class SendOrder:
    """Publish sends in the order the model wrote them, even when screening finishes out of order.

    A tool can return while its trace is still being saved. Release the next send only after
    the consumer takes the message event. A send that publishes nothing settles in the handler
    or on the tool's output if it never reached the handler.
    """

    __slots__ = ("_settled",)

    def __init__(self, call_ids: list[str]) -> None:
        self._settled = {call_id: asyncio.Event() for call_id in call_ids}

    async def turn(self, call_id: str | None) -> None:
        """Wait until every send written before ``call_id`` is settled. A call the order does not know
        waits for none: it has no place in it, and waiting for all of them would be waiting for itself."""
        if call_id not in self._settled:
            return
        for other, settled in self._settled.items():
            if other == call_id:
                return
            await settled.wait()

    def settle(self, call_id: str | None) -> None:
        settled = self._settled.get(call_id)
        if settled is not None:
            settled.set()


async def in_send_order(agent: "Agent", events: AsyncGenerator, span_id: str, order: SendOrder) -> AsyncGenerator:
    """Keep the order active until the last sender finishes, including on early stream closure."""
    depth = agent._path.count(".") + 1
    agent._send_orders[span_id] = order
    try:
        async for tool_call, event in events:
            yield tool_call, event
            # Back for the next event: this one has been taken (by the agent, and by whoever reads it).
            if isinstance(event, OutputEvent):
                if event.path.count(".") == depth:  # the call's own output, not one nested in it
                    order.settle(tool_call.id)
            elif isinstance(event, DeltaEvent) and event.item.type == "custom":
                data = event.item.data
                if isinstance(data, dict) and data.get("kind") == "message":
                    order.settle(tool_call.id)
    finally:
        try:
            await events.aclose()
        finally:
            agent._send_orders.pop(span_id, None)


def _send_as_written(agent_span: "Span", span: "Span") -> str | None:
    """The text of a send as the model wrote it: in the call the agent's memory holds (a ``call_tool``
    dispatch included), before anything rewrote the input the tool ran with. Failing that, the input
    the call's span holds."""
    call_id = span.metadata.get("tool_call_id")
    written: Any = None
    if call_id is not None:
        for message in reversed(agent_span.memory):
            if message.role != "assistant":
                continue
            calls = [c for c in message.content if isinstance(c, ToolUseContent) and c.id == call_id]
            if calls:
                written = calls[0].input
                break
    if written is None:
        written = span.input
    if isinstance(written, dict) and "text" not in written and "arguments" in written:
        written = written["arguments"]  # dispatched: call_tool(name, arguments)
        if isinstance(written, str):
            try:
                written = json.loads(written)
            except ValueError:
                return None
    text = written.get("text") if isinstance(written, dict) else None
    return text if isinstance(text, str) else None


def send_message_tool(agent: "Agent", name: str) -> Tool:
    """The ``send_message`` tool of ``delivery="tool"``: built once per agent and name (a stable schema)."""
    tool = agent._send_tools.get(name)
    if tool is not None:
        return tool

    async def send_message(text: str, end_turn: bool = False) -> str:
        """Send the user a message: the only text of yours they see.

        Args:
            text: The message, written for the user to read.
            end_turn: True on your last message of the turn: the turn ends after this step.
        """
        run_context = get_run_context()
        agent_span = run_context.parent_span()
        order = agent._send_orders.get(agent_span.call_id) if agent._send_orders else None
        call_id = run_context.current_span().metadata.get("tool_call_id") if order is not None else None
        published = False
        try:
            text = text.strip() if isinstance(text, str) else ""
            if not text:
                raise ValueError("Nothing was sent: the message is empty.")
            token = run_context._silence_token
            silent = token is not None and text == token
            runner = agent._guardrail_runner
            # Whether what goes out is not what the model wrote: a ``tool_args`` guardrail, or a person
            # approving the call, may have rewritten it before it got here.
            written = _send_as_written(agent_span, run_context.current_span())
            changed = written is not None and written.strip() != text
            if not silent and runner is not None and runner.has_stage(GuardrailStage.MODEL_OUTPUT):
                # What the user reads is screened like a final answer would be.
                payload = Message(role="assistant", content=[TextContent(text=text)])
                ctx = GuardrailContext(stage=GuardrailStage.MODEL_OUTPUT, agent_path=agent._path, payload=payload)
                outcome = await runner.run_stage(GuardrailStage.MODEL_OUTPUT, text, ctx)
                record_guardrails_metadata(agent_span, outcome.triggered, run_context=run_context)
                if outcome.verdict is not None:
                    reason = getattr(outcome.verdict, "reason", None)
                    raise ValueError(
                        f"Not sent: the {outcome.rail.name} guardrail stopped this message"
                        + (f" ({reason})" if reason else "")
                        + ". Rewrite it."
                    )
                if outcome.replaced and outcome.text.strip() != text:
                    changed = True
                    text = outcome.text.strip()
                    if not text:
                        # Nothing is left of it: an empty message is not one, and the turn has not answered.
                        raise ValueError("Not sent: a guardrail removed all of this message. Rewrite it.")
            if order is not None:
                # In the order the model wrote them: not before the sends ahead of it in the batch.
                await order.turn(call_id)
            # Nothing awaits from here to the return: recorded and published in one step.
            if silent:
                # The silent reply sent as a message: the user must not receive it. The turn is a silent
                # one only if it has told the user nothing (in this run, or in the one it resumes).
                agent_span.metadata["end_turn"] = True
                if not (agent_span.metadata.get("messages_sent") or agent_span.metadata.get("sent_before_pause")):
                    agent_span.metadata["silent"] = True
                return "Nothing was sent: you stay silent. The turn ends after this step."
            sent = agent_span.metadata.setdefault("messages_sent", [])
            sent.append(text)
            agent_span.metadata.pop("silent", None)  # a call of the same batch may have stayed silent first
            run_context.current_span().metadata[DELIVERED_KEY] = text
            if end_turn:
                agent_span.metadata["end_turn"] = True
            emit({"kind": "message", "text": text, "index": len(sent) - 1, "end_turn": end_turn})
            published = True
            # The receipt says what went out: after a guardrail rewrote it, that is not what the model wrote.
            receipt = f"Sent, after a guardrail changed it. The user received: {text}" if changed else "Sent."
            return f"{receipt} The turn ends after this step." if end_turn else receipt
        finally:
            if order is not None and not published:
                # Nothing of this call is on its way to the stream: the sends after it go on. One that
                # published is settled by the agent, once its message has passed (in_send_order).
                order.settle(call_id)

    tool = Tool(
        name=name,
        description=(
            "Send the user a message. It is the only way they see anything you write. Use end_turn=true on "
            "the last message of your turn."
        ),
        handler=send_message,
        read_only=True,
        # It reads nothing, but it acts: a 'now' message does not cut a send in flight. One cut after it
        # recorded its message and before the message was out would leave the run saying it sent
        # what the user never got.
        interruptible=False,
        # Where a guardrail asks a person before a send, "don't ask again" for this tool would be
        # "never ask again about anything the agent says": an approval is for the one message.
        approval_grantable=False,
    )
    tool.nest(agent._path)
    tool._builtin = SEND_MESSAGE_NAME
    # Wired like the agent's own tools: its ``tool_args`` guardrails run on a send as on any call, so an
    # application that gates calls at that stage (a block, an approval) gates what goes to the user too.
    agent._wire_tool_guardrails(tool)
    agent._send_tools[name] = tool
    return tool


def _delivered(agent: "Agent", current_span: "Span", before: int = 0, rest: Sequence = ()) -> OutputEvent | None:
    """The turn's output with ``delivery="tool"``: what it sent, as one assistant message (None if nothing).

    ``before``: the messages the turn sent in the run this one resumes (a pause for an approval or an
    answer). The output is this run's own messages; with none, an empty one, since the turn did answer.
    ``rest``: the files of a draft delivered with them, after the text.
    """
    sent = current_span.metadata.get("messages_sent")
    if not sent:
        if current_span.metadata.get("silent") and not before:
            # Silent, like a text turn that answered the silent reply. (No token in this run: it stayed
            # silent in the run this one resumes.)
            token = get_run_context()._silence_token or ""
            current_span.metadata["delivery"] = {"mode": "tool", "messages": 0, "silent": True}
            reply = Message(role="assistant", content=[TextContent(text=token)], stop_reason="end_turn")
            return agent._synthetic_event("delivery", RunStatus(code="success", reason="silent"), output=reply)
        if not before:
            return None
        # It spoke before the pause: not a silent turn, though this run adds nothing.
        current_span.metadata.pop("silent", None)
        current_span.metadata["delivery"] = {"mode": "tool", "messages": 0, "before_pause": before}
        reply = Message(role="assistant", content=[TextContent(text=""), *rest], stop_reason="end_turn")
        return agent._synthetic_event("delivery", RunStatus(code="success", reason="end_turn"), output=reply)
    # It said something: not a silent turn, whatever it ended on (the silent reply as its last text or message).
    current_span.metadata.pop("silent", None)
    current_span.metadata["delivery"] = {"mode": "tool", "messages": len(sent)}
    if before:
        current_span.metadata["delivery"]["before_pause"] = before
    content = [TextContent(text="\n\n".join(sent)), *rest]
    reply = Message(role="assistant", content=content, stop_reason="end_turn")
    return agent._synthetic_event("delivery", RunStatus(code="success", reason="end_turn"), output=reply)


def _deliver_text(current_span: "Span", text: str, before: int = 0) -> bool:
    """Deliver text that did not go through ``send_message`` (``delivery="tool"``): a ``message`` event
    marked ``fallback``. Returns whether it joined the messages the turn sent, and with them its output;
    alone it is the turn's output already, and the event and ``metadata.delivery`` say it went out."""
    joined = bool(current_span.metadata.get("messages_sent") or before)
    if joined:
        sent = current_span.metadata.setdefault("messages_sent", [])
        sent.append(text)
        index = len(sent) - 1
    else:
        current_span.metadata["delivery"] = {"mode": "tool", "messages": 0, "fallback": True}
        index = 0
    emit({"kind": "message", "text": text, "index": index, "end_turn": True, "fallback": True})
    return joined


def deliver_command(agent: "Agent", current_span: "Span", text: str, answer: list) -> OutputEvent:
    """Publish a command's screened text and return it with any files.

    Keep only the screened text in the assistant reply. The earlier tool event still has the raw
    output. A file-only result needs no text event.
    """
    content: list = [item for item in answer if not isinstance(item, TextContent)]
    current_span.metadata["delivery"] = {"mode": "tool", "messages": 0}
    if text:
        sent = current_span.metadata.setdefault("messages_sent", [])
        sent.append(text)
        current_span.metadata["delivery"] = {"mode": "tool", "messages": len(sent), "fallback": True}
        emit({"kind": "message", "text": text, "index": len(sent) - 1, "end_turn": True, "fallback": True})
        current_span.memory.append(Message(role="assistant", content=[TextContent(text=text)]))
    reply = Message(role="assistant", content=[TextContent(text=text), *content], stop_reason="end_turn")
    return agent._synthetic_event("delivery", RunStatus(code="success", reason="end_turn"), output=reply)


async def _gate_draft(
    agent: "Agent",
    current_span: "Span",
    send_name: str | None,
    text: str,
    screened: bool = True,
    rest: Sequence = (),
) -> str | None:
    """Apply the same checks to a fallback draft as to an explicit send.

    A draft needs the tool argument checks even after a blocked send. Withhold it on refusal,
    escalation or an empty rewrite. There is no tool call for a person to approve.

    Final answers already passed the model output checks. Repeat those checks if the argument
    checks changed the text. A budget hook's reply needs the full check, even for files alone.
    """

    runner = agent._guardrail_runner
    if runner is None:
        return text
    written = text
    if text and runner.has_stage(GuardrailStage.TOOL_ARGS):
        args = {"text": text, "end_turn": True}
        projected = json.dumps(args, sort_keys=True, default=str)  # as Runnable._apply_tool_args_guardrails
        ctx = GuardrailContext(
            stage=GuardrailStage.TOOL_ARGS, agent_path=agent._path, tool_name=send_name, tool_args=args, payload=args
        )
        outcome = await runner.run_stage(GuardrailStage.TOOL_ARGS, projected, ctx)
        record_guardrails_metadata(current_span, outcome.triggered, run_context=get_run_context())
        if outcome.verdict is not None:
            return None
        if outcome.replaced:
            rewritten: Any = outcome.replacement_args
            if rewritten is not None:
                # A rail's own arguments for the call. Ones the send tool would not take (no text, a
                # text that is not one) make a send fail: the draft is not delivered as the model wrote it.
                text = rewritten.get("text") if isinstance(rewritten, dict) else None
                if not isinstance(text, str):
                    return None
                text = text.strip()
            elif outcome.text != projected:
                # A scrub of the projection. Unparseable, it leaves a send as it was: so too the draft.
                try:
                    rewritten = json.loads(outcome.text)
                except ValueError:
                    rewritten = None
                if isinstance(rewritten, dict) and isinstance(rewritten.get("text"), str):
                    text = rewritten["text"].strip()
            if not text:
                return None
    if (text or rest) and (not screened or text != written) and runner.has_stage(GuardrailStage.MODEL_OUTPUT):
        said = [TextContent(text=text)] if text else []
        payload = Message(role="assistant", content=[*said, *rest])
        ctx = GuardrailContext(stage=GuardrailStage.MODEL_OUTPUT, agent_path=agent._path, payload=payload)
        outcome = await runner.run_stage(GuardrailStage.MODEL_OUTPUT, text, ctx)
        record_guardrails_metadata(current_span, outcome.triggered, run_context=get_run_context())
        if outcome.verdict is not None:
            return None
        if outcome.replaced:
            left = outcome.text.strip()
            if text and not left:
                return None
            text = left
    return text


def _reworded(message: Message, text: str) -> Message:
    """A copy of ``message`` that says ``text``, as :func:`replace_message_text` rewrites a message: its
    first text block carries it, its other text blocks go, and what it holds besides text stays where it
    is. A copy, since the message may be the model call's own output, which stays what the model
    produced."""
    copy = Message(
        role=message.role,
        content=list(message.content),
        stop_reason=message.stop_reason,
        metadata=dict(message.metadata),
    )
    replace_message_text(copy, text)  # (as every guardrail rewrite of a message: the phase rule is there)
    return copy


def _take_back(current_span: "Span", written: str) -> None:
    """A draft the checks kept back: out of the turn's memory and its stored history, so that the next
    turn's model does not read as the reply it gave what the user never got. Only the turn's last
    message, and only if it is that draft (``written``, its text). The model call's own output keeps
    what the model wrote.

    With it go the runtime notices right before it that asked for a tool-less answer (the budget is
    spent, a denial limit took the tools away; both, when one step did both): that answer is gone, and
    left at the end of the history a notice would tell the next turn, which has its tools, that it has
    none.
    """
    memory = current_span.memory
    if not (memory and memory[-1].role == "assistant" and message_text(memory[-1]).strip() == written):
        return
    pop_memory(current_span)
    while memory and memory[-1].metadata.get("kind") in _TOOLLESS_NOTICES and memory[-1].is_runtime():
        pop_memory(current_span)


async def _as_delivered(current_span: "Span", text: str) -> Message:
    """Replace the turn's last message, in memory and as stored, by one that says the text that went
    out (:func:`_reworded`): the next turn's model reads what the user read. Returns it."""
    message = _reworded(current_span.memory[-1], text)
    current_span.memory[-1] = message
    current_span._memory_dump[-1] = await dump(message)
    return message


def _withheld(current_span: "Span") -> Message:
    """The turn's output when a draft was all it had for the user and the checks kept it back: nothing
    of the draft's message, text or files."""
    current_span.metadata["delivery"] = {"mode": "tool", "messages": 0, "withheld": True}
    return Message(role="assistant", content=[TextContent(text="")], stop_reason="end_turn")


async def deliver_final(
    agent: "Agent", turn: "_AgentTurn", send_name: str | None, offered: bool, before: int
) -> OutputEvent | None:
    """Recognize silence, then return a delivery event if it should replace the model's answer.

    A draft stays private when the turn already sent a message and this step could send another.
    Otherwise apply the send checks to the draft and its attachments. Keep any rewrite in history
    and withdraw a blocked draft. An empty answer leaves no assistant message in memory.
    """
    current_span, stored = turn.span, turn.stored
    metadata = current_span.metadata
    token = turn.run_context._silence_token
    if token is not None and current_span.parent_call_id is None and stored:
        if message_text(current_span.memory[-1]).strip() == token:
            metadata["silent"] = True
    if send_name is None:
        return None  # Text delivery has no send tool, even on a silent turn.
    last = current_span.memory[-1] if stored and not metadata.get("silent") else None
    draft = message_text(last).strip() if last is not None else ""
    # What the checks are shown with the text; and what goes out with it, its files (not the model's
    # reasoning, which a user never receives).
    rest = [item for item in last.content if not isinstance(item, TextContent)] if last is not None else []
    files = [item for item in rest if isinstance(item, FileContent)]
    if not (draft or files) or (offered and (before or metadata.get("messages_sent"))):
        files = []  # nothing to deliver, or a private draft: neither its text nor its files go out
        draft = ""
    joined = False
    text: str | None = draft
    reworded: Message | None = None
    if draft:
        text = await _gate_draft(agent, current_span, send_name, draft, rest=rest)
        if text is None:
            _take_back(current_span, draft)
            files = []
        else:
            joined = _deliver_text(current_span, text, before)
            if text != draft:
                reworded = await _as_delivered(current_span, text)
    delivered = _delivered(agent, current_span, before, files)
    if delivered is not None:
        if joined:
            metadata["delivery"]["fallback"] = True
        return delivered
    if text == draft:
        return None
    # Alone, the draft would be the output as the model wrote it: the output is what went out.
    if reworded is None:
        reply = _withheld(current_span)
    else:
        reply = Message(role="assistant", content=reworded.content, stop_reason="end_turn")
    return agent._synthetic_event("delivery", RunStatus(code="success", reason="end_turn"), output=reply)


async def deliver_reply(
    agent: "Agent", current_span: "Span", send_name: str | None, reply: Message, before: int
) -> Message:
    """Deliver ``on_max_iter``'s own reply (``delivery="tool"``): no step is left to send it with the tool.
    Returns the turn's output: the reply, or after messages the turn sent, all it told the user, with
    what the reply holds besides text (a file a hook returned), whether or not it has a text. Never its
    thinking: a user does not receive that.

    The reply gets a send's checks first (:func:`_gate_draft`; no guardrail has seen it). Refused,
    nothing of it goes out. Rewritten, the reply in the history is replaced by one that says what
    went out.
    """
    written = message_text(reply).strip()
    rest = [item for item in reply.content if not isinstance(item, TextContent)]
    text = await _gate_draft(agent, current_span, send_name, written, screened=False, rest=rest)
    rest = [item for item in rest if not isinstance(item, ThinkingContent)]  # what goes out with the text
    reworded: Message | None = None
    if text is None:
        rest = []
        _take_back(current_span, written)
    elif text:
        _deliver_text(current_span, text, before)
        if text != written:
            reworded = _reworded(reply, text)
            last = current_span.memory[-1] if current_span.memory else None
            # (As stored: the reply itself, or a copy without its empty text blocks.)
            if last is not None and last.role == "assistant" and message_text(last).strip() == written:
                reworded = await _as_delivered(current_span, text)
    if current_span.metadata.get("messages_sent") or before:
        told = _delivered(agent, current_span, before).output
        if text:
            current_span.metadata["delivery"]["fallback"] = True
        content = [*told.content, *rest]
    elif text is None:
        content = _withheld(current_span).content
    else:
        # All the turn told the user: the reply as the checks left it, but for its reasoning, which a
        # user never receives (with messages before it, ``rest`` is that already).
        said = reply if reworded is None else reworded
        content = [item for item in said.content if not isinstance(item, ThinkingContent)]
        if not content:
            content = [TextContent(text="")]
    return Message(role="assistant", content=content, stop_reason=reply.stop_reason, metadata=reply.metadata)


def end_turn(agent: "Agent", current_span: "Span", before: int, joined: bool) -> OutputEvent | None:
    """End on a send only when no steering message or event has joined the turn since."""
    if not current_span.metadata.pop("end_turn", False):
        return None
    delivered = None if joined else _delivered(agent, current_span, before)
    if delivered is None:
        # Staying silent was its last word until now: what it says next is not a silent turn's draft.
        current_span.metadata.pop("silent", None)
        return None
    current_span.metadata["delivery"]["end_turn"] = True
    return delivered
