"""Handle a direct tool completion for a model batch, a resume or a slash command.

Screen the full result once. Save the command's reply before reducing the copy for the
model. Return guardrail events to the caller so it can forward them before the completion.
The caller owns the stream, including pauses that leave the call unresolved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import structlog

from ..errors import bail
from ..guardrails.apply import (
    build_guardrail_events,
    record_guardrails_metadata,
    replace_tool_result_text,
    tool_result_text,
)
from ..guardrails.types import GuardrailContext, GuardrailStage
from ..types.content import FileContent, TextContent, ToolResultContent, _tool_result_content
from ..types.events import BaseEvent, OutputEvent
from ..types.message import Message
from ..utils import dump
from .commands import join_command_text
from .delivery import DELIVERED_KEY
from .tool_calls import BATCH_STOPS, IndexedCall
from .tool_result_offload import apply_tool_result_limit
from .turn_memory import tool_result_message

if TYPE_CHECKING:
    from ..guardrails.runner import GuardrailRunner
    from ..types.content import ToolUseContent
    from .agent import Agent, _AgentTurn, _Denials
    from .commands import CommandRun
    from .tool import Tool
    from .tool_catalog import StepTools

logger = structlog.get_logger("timbal.core.agent")

DEFAULT_STEERED_TOOL_RESULT = "[Interrupted] Stopped before it finished: the user sent a new message."


async def _screen_tool_result(
    agent_path: str,
    turn: _AgentTurn,
    tool_name: str,
    result: ToolResultContent,
    runner: GuardrailRunner,
    command: CommandRun | None,
) -> Sequence[BaseEvent]:
    """Screen the full result in place, before taking a command reply or offloading anything."""
    text = tool_result_text(result)
    # A delivered command can be just a file. A rail can inspect it through the payload.
    if not text and not (
        command is not None and command.delivering and any(not isinstance(item, TextContent) for item in result.content)
    ):
        return ()
    stage = GuardrailStage.TOOL_RESULT
    ctx = GuardrailContext(stage=stage, agent_path=agent_path, tool_name=tool_name, payload=result)
    outcome = await runner.run_stage(stage, text, ctx)
    record_guardrails_metadata(turn.span, outcome.triggered, run_context=turn.run_context)
    events = build_guardrail_events(outcome.triggered, run_context=turn.run_context, span=turn.span)
    if outcome.verdict is not None:
        # Even a blocked result must pair with the model's call. Commands have a separate user-facing reply.
        reason = outcome.verdict.reason or "content policy"
        replace_tool_result_text(result, f"[Blocked by guardrail '{outcome.rail.name}'] {reason}")
        if command is not None:
            message = outcome.verdict.blocked_message or outcome.rail.blocked_message_for(stage)
            command.answer = [TextContent(text=message)]
            if command.delivering:
                # Do not let a later turn recover files refused along with the command's text.
                result.content = [item for item in result.content if isinstance(item, TextContent)]
    elif outcome.replaced and (text or outcome.text):
        replace_tool_result_text(result, outcome.text)
    return events


async def process_tool_event(
    agent: Agent,
    event: OutputEvent,
    call: ToolUseContent | None,
    turn: _AgentTurn,
    policy: StepTools,
    denials: _Denials,
    schemaless_calls: Mapping[str, Tool] | None,
    command: CommandRun | None = None,
) -> Sequence[BaseEvent]:
    """Record one direct tool completion. Emit its guardrail events before forwarding the completion."""
    # Ignore nested outputs and native events forwarded under the tool path from another run.
    if event.path.count(".") != agent._path.count(".") + 1:
        return ()
    if event.run_id != turn.run_context.id:
        return ()
    status = event.status
    code = status.code
    if code == "cancelled":
        cancel_reason = status.reason
        if cancel_reason == "early_exit":
            bail(status.message)
        if cancel_reason in BATCH_STOPS:
            # The caller forwards the pause or cancellation. Leave the tool use unresolved.
            return ()
    else:
        cancel_reason = None

    tool_name = event.path.rsplit(".", 1)[-1]
    denied = False
    if cancel_reason == "approval_denied":
        content = f"[Approval denied] {status.message or 'The tool call was denied.'}"
        denied = True
    elif cancel_reason == "steered":
        content = status.message or DEFAULT_STEERED_TOOL_RESULT
        turn.span.metadata.setdefault("steer_now", []).append({"cut": "tool", "tool": tool_name})
    elif cancel_reason == "early_exit_local":
        content = f"[Cancelled] {status.message or 'The tool exited early.'}"
    elif code == "blocked":
        msg = status.message or "The tool call was blocked by a guardrail."
        content = f"[Blocked by guardrail] {msg}"
        denied = True
    elif event.error is not None:
        content = event.error
        unseen = schemaless_calls.get(tool_name) if schemaless_calls else None
        if (
            unseen is not None
            and isinstance(content, dict)
            and content.get("type") == "ValidationError"
            # Only suggest a retry for an argument check that failed before execution.
            # A handler can raise its own ValidationError after performing a side effect.
            and getattr(turn.run_context._trace.get(event.call_id), "_arguments_invalid", False) is True
        ):
            content = {
                **content,
                "hint": "You called this tool without its schema: call it again with these parameters.",
                "parameters": unseen.format_params_model_schema(),
            }
    elif isinstance(event.output, Message):
        content = [c for c in event.output.content if isinstance(c, TextContent | FileContent)]
    else:
        content = event.output

    if denied or tool_name not in policy.neutral_tools:
        denials.consecutive = denials.consecutive + 1 if denied else 0
        if agent.max_denials_window is not None:
            await denials.record_window(turn.run_context, agent._path, agent.max_denials_window, denied)

    delivered = None
    if tool_name == policy.send_name and code == "success" and event.metadata and DELIVERED_KEY in event.metadata:
        delivered = event.metadata[DELIVERED_KEY]
    pinned = tool_name in policy.pinned
    if call is None:
        assert command is not None
        tool_call_id = command.call_id
    else:
        tool_call_id = call.id
    result = _tool_result_content(
        tool_call_id,
        content,
        pinned=pinned,
        interrupted=cancel_reason == "steered",
        delivered=delivered,
    )
    events: Sequence[BaseEvent] = ()
    if code == "success":
        # Join a command's text once so the guardrail checks exactly what the user would see.
        if command is not None and command.delivering and isinstance(event.output, list):
            result.content = join_command_text(event.output, result.content, command.chunks)
        runner = policy.runners.get(tool_name)
        if runner is not None and runner.has_stage(GuardrailStage.TOOL_RESULT):
            events = await _screen_tool_result(agent._path, turn, tool_name, result, runner, command)
        if command is not None and command.answer is None:
            command.answer = list(result.content)
        # Only the model's copy is reduced. Keep errors and pinned results whole.
        limit = policy.limits.get(tool_name)
        if limit is not None and not pinned:
            record = await apply_tool_result_limit(
                result, limit=limit, tool_name=tool_name, store=agent._offload_store, run_id=turn.run_context.id
            )
            if record is not None:
                turn.span.metadata.setdefault("offload", []).append(record)
                logger.info("Reduced oversized tool result.", **record)

    message = tool_result_message(result, call.position if type(call) is IndexedCall else None)
    if command is None:
        turn.span.memory.append(message)
    elif command.delivering:
        command.keep_result(turn.span, message, event.output)
    serialized = await dump(message)
    turn.span._memory_dump.append(serialized)
    return events
