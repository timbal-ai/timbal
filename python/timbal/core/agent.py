import asyncio
import contextlib
import inspect
import json
import math
import time
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Never

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

import structlog
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    SkipValidation,
    ValidationError,
    computed_field,
    model_validator,
)
from uuid_extensions import uuid7

from ..collectors.harmony_leak import LEAKED_TOOL_CALL_UNRECOVERED
from ..errors import (
    _STOP_REASONS,
    GuardrailBlocked,
    InterruptError,
    MaxIterExceeded,
    ModelOutputTruncated,
    PauseRequired,
    RunCancelled,
    Suspend,
)
from ..guardrails.apply import (
    build_guardrail_events,
    message_text,
    record_guardrails_metadata,
    replace_message_text,
)
from ..guardrails.presets import build_guardrail_runner, coerce_rail, default_safety
from ..guardrails.types import GuardrailContext, GuardrailStage, Verdict
from ..state import background, get_run_context
from ..types.content import (
    TextContent,
    ThinkingContent,
    ToolUseContent,
)
from ..types.events import BaseEvent, DeltaEvent, OutputEvent
from ..types.message import SESSION_EVENT_KIND, Message
from ..types.run_status import RunStatus
from ..utils import coerce_to_dict, invalidate_message_dump_caches
from ..utils.serialization import dump_trace as dump
from . import background_compaction, resume
from . import delivery as replies
from . import memory as history
from . import session_scheduler as scheduler
from . import tool_calls as call_ids
from . import tool_catalog as catalog
from . import tool_search as search
from .attachment_limit import AttachmentSpills, apply_attachment_limit
from .background_compaction import _PREPARED_KEY as _PREPARED_KEY
from .background_compaction import _PREPARING as _PREPARING
from .background_compaction import _compaction_changed as _compaction_changed
from .background_compaction import _Handoff as _Handoff
from .background_compaction import (
    _Prepared,
    hold_worker,
)
from .commands import CommandRun, reopen_command, start_command
from .context_usage import _estimate_tokens_from_memory as _estimate_tokens_from_memory
from .context_usage import (
    _measured_after_compaction,
    context_utilization,
    record_measurement,
)
from .delivery import DEFAULT_DELIVERY_NOTE as DEFAULT_DELIVERY_NOTE
from .delivery import DELIVERED_KEY as DELIVERED_KEY
from .delivery import SEND_MESSAGE_NAME, SendOrder
from .fallback_model import FallbackModel
from .llm import _llm_router
from .llm.prompt_cache import SystemPrompt
from .memory_compaction import MemoryCompactor, record_compaction, run_compactors
from .model_events import _OUTPUT_STAGES, _CuttableModelEvents, _empty_at_limit, _ModelGuardrails, _record_cut_answer
from .model_events import _cut_answer as _cut_answer
from .models import Model, get_context_window
from .peers import SEND_TO_AGENT_NAME as SEND_TO_AGENT_NAME
from .peers import start_batch
from .prompt_sections import PROMPT_UPDATE_KIND as PROMPT_UPDATE_KIND
from .prompt_sections import PromptSections, prepare_sections
from .prompt_sections import render_sections as _render_sections  # noqa: F401 - existing SDK imports
from .resume import NO_KEPT_NAMES as _NO_KEPT_NAMES
from .resume import is_pause as _is_pause
from .runnable import Runnable, RunnableLike
from .session_scheduler import MESSAGE_MODEL_ENTRY
from .skill import ReadSkill, Skill
from .tool import Tool
from .tool_calls import StepProviders
from .tool_catalog import MARK_SALIENT_NAME, BuiltinTools, _unused_name
from .tool_catalog import StepTools as _StepTools
from .tool_catalog import _provider_key as _provider_key
from .tool_execution import stream_batch, stream_tool
from .tool_policy import READ_ONLY_POLICY, ReadOnlyWithin, describe_tool_policy
from .tool_result_offload import (
    LEGACY_READ_OFFLOADED_NAMES,
    LocalOffloadStore,
    Spill,
    ToolResultLimit,
    create_read_offloaded,
)
from .tool_results import DEFAULT_STEERED_TOOL_RESULT as DEFAULT_STEERED_TOOL_RESULT
from .tool_results import process_tool_event
from .tool_search import _CALL_TOOL_FALLBACKS as _CALL_TOOL_FALLBACKS
from .tool_search import _SEARCH_TOOLS_FALLBACKS as _SEARCH_TOOLS_FALLBACKS
from .tool_search import CALL_TOOL_NAME as CALL_TOOL_NAME
from .tool_search import SEARCH_TOOLS_NAME as SEARCH_TOOLS_NAME
from .tool_search import _native_search_finds
from .tool_search import is_call_tool_name as is_call_tool_name
from .tool_search import is_dispatcher as is_dispatcher
from .tool_search import rank_tools as rank_tools
from .tool_set import ToolSet
from .turn_memory import INTERRUPTED_TOOL_RESULT as INTERRUPTED_TOOL_RESULT
from .turn_memory import _answer_every_call as _answer_every_call
from .turn_memory import append_memory, pop_memory, repair_history, snapshot_memory
from .voice_context import CURRENT_VOICE_SESSION, get_call_control

logger = structlog.get_logger("timbal.core.agent")

if TYPE_CHECKING:
    from .continuation import AgentContinuation

DEFAULT_MAX_ITER_NOTICE = (
    "[System notice] You have used all {max_iter} tool-call steps allowed for this turn, so no "
    "tools are available for this reply. Write your final answer now: state plainly what was "
    "completed and what was not. Do not describe pending or unfinished work as done, and do not "
    "announce actions you can no longer take."
)
"""User message injected before the final tool-less LLM call (``on_max_iter="final_answer"``)."""

# Session data: per agent path, the denial streak a paused run left, for the run that resumes it.
_DENIAL_STREAK_KEY = "denial_streak"

DEFAULT_DENIAL_NOTICE = (
    "[System notice] Your last {count} tool calls were denied or blocked, so no tools are available "
    "for this reply. Do not look for another way to do the same thing. Tell the user what you were "
    "trying to do, what was refused, and what you need from them."
)
"""User message injected once ``max_consecutive_denials`` is reached, before a tool-less LLM call."""

DEFAULT_DENIAL_WINDOW_NOTICE = (
    "[System notice] {count} of your last {calls} tool calls were denied or blocked, so no tools are available "
    "for this reply. Do not look for another way to do the same thing. Tell the user what you were trying to "
    "do, what was refused, and what you need from them."
)
"""User message injected once ``max_denials_window`` is reached, before a tool-less LLM call."""

# Session data key: per agent path, its last tool call outcomes for max_denials_window.
_DENIAL_WINDOW_KEY = "__denial_window"
# Session data key: per agent path, a window limit reached and not yet acted on (a batch that paused before its end).
_DENIAL_CROSSED_KEY = "__denial_window_crossed"

DEFAULT_STEER_BLOCKED_NOTICE = (
    "[System notice] A message the user sent during this turn was blocked by the '{rail}' guardrail and is "
    "not shown. Do not guess what it said. Carry on, and mention briefly that one message could not be accepted."
)
"""Runtime message that stands in for a steered user message an input guardrail blocked."""

# How long a 'now' cut waits before taking the messages, so a burst of them becomes one cut.
NOW_COALESCE_SECS = 0.25

_SEND_MESSAGE_FALLBACKS = ("send_to_user", "reply_to_user")


@dataclass(slots=True)
class _Denials:
    """One turn's denial counts, shared by ordinary and resumed tool batches."""

    consecutive: int = 0
    # Keep a crossing even if a later result in the same batch would push it out of the window.
    crossed: dict | None = None
    _window: list[int] | None = None
    resumed: bool = False

    async def resume(self, run_context: Any, path: str, paused: dict | None) -> None:
        """Restore the count once, only from the paused parent."""
        if self.resumed:
            return
        self.resumed = True
        session = await run_context.get_session()
        streak = session.get(_DENIAL_STREAK_KEY, {}).get(path)
        owner = (paused or {}).get("source_run", run_context.parent_id)
        self.consecutive = streak["count"] if streak and streak.get("run_id") == owner else 0

    async def window(self, run_context: Any, path: str) -> list[int]:
        """Copy the session's window on first use so sibling branches count their own outcomes."""
        if self._window is None:
            session = await run_context.get_session()
            windows = dict(session.get(_DENIAL_WINDOW_KEY) or {})
            self._window = list(windows.get(path) or [])
            windows[path] = self._window
            session[_DENIAL_WINDOW_KEY] = windows
        return self._window

    async def record_window(self, run_context: Any, path: str, limit: tuple[int, int], denied: bool) -> None:
        """Keep a crossing even when another call in this batch pauses before the agent can act on it."""
        window = await self.window(run_context, path)
        window.append(1 if denied else 0)
        del window[: -limit[1]]
        if denied and (count := sum(window)) >= limit[0]:
            self.crossed = {"denials": count, "window": len(window)}
            session = await run_context.get_session()
            session[_DENIAL_CROSSED_KEY] = {**(session.get(_DENIAL_CROSSED_KEY) or {}), path: self.crossed}


def _select_batch_stop(pending: OutputEvent | None, event: OutputEvent, *, drain: bool = True) -> OutputEvent:
    """User cancellation is immediate. Otherwise finish siblings, preferring a lost claim to the first pause."""
    status = event.status
    if not drain or status.reason == "cancelled":
        if status.reason in call_ids.PAUSE_REASONS:
            raise PauseRequired(event)
        raise RunCancelled(status.message or "Run cancelled by user.", reason=status.reason)
    if pending is None or (pending.status.reason in call_ids.PAUSE_REASONS and status.reason in _STOP_REASONS):
        return event
    return pending


# An empty truncated answer is retried once with this many times the budget, up to the cap.
_MAX_TOKENS_RETRY_FACTOR = 4
_MAX_TOKENS_RETRY_CAP = 32_000

DEFAULT_MAX_ITER_STOP_MESSAGE = (
    "[Stopped: the {max_iter}-step tool-call budget for this turn was exhausted before a final answer was produced.]"
)
"""Assistant reply returned without an LLM call (``on_max_iter="stop"``)."""


@dataclass(frozen=True, slots=True)
class MaxIterContext:
    """What an ``on_max_iter`` callable sees: the budget and this turn's memory (read-only)."""

    max_iter: int
    memory: Sequence[Message]
    agent_path: str


OnMaxIterHook = Callable[[MaxIterContext], Message | None | Awaitable[Message | None]]
OnMaxIter = Literal["final_answer", "stop", "error"] | OnMaxIterHook

_last_policy_decision_ns = 0


def _policy_decision_ns() -> int:
    """``time.time_ns()`` for a tool-policy decision, strictly after the previous one in this process.

    The restore keeps each agent's latest decision by this stamp. Before Python 3.13, Windows' clock ticks
    every 15.6 ms, so two decisions in one tick tied and the restore could bring back the earlier one."""
    global _last_policy_decision_ns
    _last_policy_decision_ns = max(time.time_ns(), _last_policy_decision_ns + 1)
    return _last_policy_decision_ns


# The events a turn pauses on (an approval, a question): see resume.note_pause.
_CARD_TYPES = frozenset({"APPROVAL", "INTERACTION"})


def _left_as_given(memory: list[Message] | None, given: list[Message], messages: tuple[Message, ...]) -> bool:
    """Whether ``memory`` is still the list ``given`` back, holding the same ``messages`` in the same order: no
    override put other history in its place (another list, or that one refilled)."""
    if memory is not given or len(memory) != len(messages):
        return False
    return all(a is b for a, b in zip(memory, messages, strict=True))


def _coerce_model_to_str(model: Any) -> str:
    """Reduce an agent ``model`` (str, FallbackModel, TestModel, …) to a JSON-
    safe string for serialisation by ``get_config``.

    - Plain strings pass through unchanged.
    - ``FallbackModel`` returns the primary (first) model only; the
      remaining fallbacks are surfaced via ``_extract_fallbacks``.
    - Anything else falls back to ``str(model)`` and finally a
      ``"<ClassName>"`` placeholder so codegen never produces non-JSON
      objects.
    """
    if isinstance(model, str):
        return model
    if getattr(model, "__timbal_fallback_model__", False):
        entries = getattr(model, "entries", None)
        if entries:
            return entries[0].model
    try:
        return str(model)
    except Exception:
        return f"<{type(model).__name__}>"


_FALLBACK_ITEM_KEYS = ("model", "max_retries", "retry_delay", "api_key", "base_url", "provider_params")


def _extract_fallbacks(model: Any) -> list[dict[str, Any]]:
    """Return the secondary entries from a ``FallbackModel`` chain (i.e. all
    entries after the primary), serialised as plain dicts with every
    ``ModelEntry`` logic field. Empty list for plain string models.

    ``api_key`` is masked to ``"**********"`` when set, mirroring how
    ``SecretStr`` renders elsewhere in the codegen output.
    """
    if not getattr(model, "__timbal_fallback_model__", False):
        return []
    entries = getattr(model, "entries", None) or ()
    out = []
    for entry in entries[1:]:
        item = {key: getattr(entry, key, None) for key in _FALLBACK_ITEM_KEYS}
        if item["api_key"] is not None:
            item["api_key"] = "**********"
        out.append(item)
    return out


def _notice(kind: str, text: str) -> Message:
    """A runtime instruction that must stay out of user transcripts and input checks."""
    return Message(role="user", content=[TextContent(text=text)], metadata={"source": "runtime", "kind": kind})


def _remote_voice_speaker(run_context: Any, span: Any) -> bool:
    """The media host speaks a root agent or a workflow's steps, never an agent called as a tool."""
    if CURRENT_VOICE_SESSION.get() is not None or getattr(run_context, "modality", None) != "voice":
        return False
    if span.parent_call_id is None:
        return True
    from .workflow import Workflow

    # A workflow called as a tool also has steps, so check the whole path.
    while span.parent_call_id is not None:
        parent = run_context.parent_of(span)
        if parent is None or not isinstance(parent.runnable, Workflow):
            return False
        if parent.runnable._steps.get(span.runnable.name) is not span.runnable:
            return False
        span = parent
    return True


def _inject_voice_notice(run_context: Any, span: Any) -> None:
    """A remote session drained these events for this caller turn. Keep them out of the caller's words."""
    raw = getattr(run_context, "voice_session_notice", None)
    if not isinstance(raw, dict) or not _remote_voice_speaker(run_context, span) or not get_call_control(run_context):
        return
    text, ids = raw.get("text"), raw.get("event_ids")
    if not isinstance(text, str) or not text or not isinstance(ids, list) or not ids:
        return
    if not all(isinstance(item, str) and item for item in ids) or resume.pending_calls(span.memory):
        return
    notice = _notice(SESSION_EVENT_KIND, text)
    notice.metadata["event_ids"] = ids
    span.metadata.setdefault("session_events", []).extend(ids)
    if span.memory and span.memory[-1].role == "user":
        span.memory.insert(-1, notice)
    else:
        span.memory.append(notice)


def _stores_before_acting(run_context: Any) -> bool:
    """Whether the run's provider buffers mid-run saves and asks for the run stored before acting tools run."""
    provider = run_context._tracing_provider
    if provider is None or not getattr(provider, "store_before_acting", False):
        return False
    from ..state.tracing import uploads

    return uploads.durability(provider) == "buffered"


@dataclass(slots=True)
class _AgentTurn:
    """State carried between model steps and used to finish an interrupted turn."""

    run_context: Any
    span: Any
    model: Any  # Tool search uses the concrete name for a per-message override.
    llm_model: Any  # The model request keeps the full entry, including its options.
    system_prompt: str | SystemPrompt | None
    sections: PromptSections | None
    steered: Literal["runtime", "user"] | None = None  # Only a stored user message restores the tool budget.
    guardrail_retries: int = 0
    leaked_call_retries: int = 0
    usage: dict | None = None  # The last model call's usage determines whether to check for compaction.
    prepared: _Prepared | None = None  # A background compaction belongs to this turn, even if request setup fails.
    output: Message | None = None  # Original message, even when the caller receives a validated object.
    stored: bool = False  # Empty replies are omitted from history.
    needs_salvage: bool = False  # In flight, or a partial answer removed while steering.
    retry_with_feedback: bool = False  # A correction consumes a step. An empty answer at the limit does not.
    retry_tokens: int | None = None  # The larger budget remains in force for the rest of the turn.
    reopened: tuple[Message, Any] | None = None  # Command temporarily removed from history until dispatch.
    pause: resume.PauseBatch | None = None
    policy: Any = None
    may_defer: bool = False
    # Setup can pause before we build the step index. Keep the latest bindings for abandon().
    tools: list[Tool] = field(default_factory=list)
    providers: Mapping[int, str] = field(default_factory=lambda: catalog._NO_PROVIDERS)
    send_name: str | None = None
    cut_record: dict | None = None  # The current partial answer, until steering settles it.

    def model_system_prompt(self) -> str | SystemPrompt | None:
        """Apply the media host's reply policy to this request, after any prompt refresh."""
        prompt = self.system_prompt
        # A caller's call_context can contain a business field named reply_language.
        # Only the media host's separate, per-turn setting controls the reply.
        raw_policy = getattr(self.run_context, "voice_reply_language", None)
        if raw_policy is None or not _remote_voice_speaker(self.run_context, self.span):
            return prompt

        from ..voice.language import parse_reply_language, with_reply_language

        try:
            policy = parse_reply_language(raw_policy)
        except (TypeError, ValueError):
            return prompt
        if policy is None:
            return prompt
        language = None if policy == "follow" else policy
        if isinstance(prompt, SystemPrompt):
            return prompt.model_copy(update={"dynamic": with_reply_language(prompt.dynamic, language)})
        return with_reply_language(prompt, language)

    async def select_tools(
        self, agent: "Agent", i: int, withhold: bool, paused: dict | None, builtins: BuiltinTools | None
    ) -> tuple[dict[str, Tool], list[Tool], list[str] | None, Collection[str] | None]:
        """Resolve once. Keep executable tools here and return commands and the model's view."""
        self.tools, commands, names, self.providers = await agent._resolve_step_tools(i, self.policy, withhold)
        if paused is not None and self.providers is catalog._NO_PROVIDERS and paused.get("reapproval"):
            # A second pause can carry an earlier route check even without a tool set on this step.
            self.providers = StepProviders()
        if builtins is not None:
            offer = not withhold and i < agent.max_iter
            self.tools = builtins.offer(agent, self, self.tools, names, self.policy, offer)
            self.send_name = builtins.send_name
        if self.may_defer and search._has_deferred(self.tools):
            kept = builtins.kept if builtins else _NO_KEPT_NAMES
            offered, self.tools, deferred, unloaded = await agent._plan_tool_search(self.tools, self.model, names, kept)
            return commands, offered, deferred, unloaded
        return commands, self.tools, None, catalog._NO_NAMES if self.may_defer else None

    async def resume_batch(
        self, agent: "Agent", step: _StepTools, paused: dict | None, calls: list[ToolUseContent], denials: _Denials
    ) -> tuple[list[ToolUseContent], Iterable[tuple[ToolUseContent, OutputEvent]]]:
        """Every pending batch spends the step, even when the binding check refuses all calls."""
        await denials.resume(self.run_context, agent._path, paused)
        if paused is None:
            return calls, ()
        return resume.check_calls(agent, self, paused, step.by_name, self.providers, calls)

    def record_card(
        self,
        agent: "Agent",
        step: _StepTools,
        calls: Sequence[ToolUseContent],
        call: ToolUseContent | None,
        event: BaseEvent,
        command: CommandRun | None,
    ) -> None:
        """Publish the card binding before yielding. The reader can resume while the stream is still open."""
        if command is not None:
            calls = command.pending_calls()
            key = command.call_id
        else:
            assert call is not None
            key = call_ids.call_key(call)
        card = (key, call_ids.event_card_id(event))
        resume.note_pause(agent, self, step.by_name, self.providers, calls, self.send_name, command, card)

    def start_command(self, commands: dict[str, Tool], paused: dict | None, delivering: bool) -> CommandRun | None:
        command = (
            start_command(self.span, commands, self.providers, paused, self.reopened, delivering) if commands else None
        )
        if command is None:
            self.restore_pending()
        else:
            # A partial model reply must never follow the stored call of a paused command.
            self.needs_salvage = False
        return command

    def restore_pending(self) -> None:
        """Return a reopened call to both histories if no command took it.

        A deploy, a tool policy or a compacted message can leave the call without its command.
        It still belongs to the original tool and can run as a pending call with the user's answer.
        """
        if self.reopened is not None:
            self.span.memory.append(self.reopened[0])
            self.span._memory_dump.append(self.reopened[1])
            self.reopened = None

    def abandon(self, agent: "Agent", error: BaseException, command: CommandRun | None) -> None:
        """Restore waiting calls before closing the child, including when a reader stops at the first card."""
        if self.prepared is not None:
            # The next turn compacts its own history once any worker from this turn has stopped.
            self.prepared.drop(self.run_context, agent._path)
        if command is None:
            self.restore_pending()
        if isinstance(error, PauseRequired) or (isinstance(error, GeneratorExit) and _is_pause(self.span.status)):
            if command is not None:
                command.restore(self.span)
            pending = resume.pending_calls(self.span.memory)
            by_name = self.pause.tools if self.pause is not None else {tool.name: tool for tool in self.tools}
            resume.note_pause(agent, self, by_name, self.providers, pending, self.send_name, command)

    async def close(self, agent: "Agent", events: "AsyncGenerator | _CuttableModelEvents | None") -> None:
        """Close the active child first so its collector can publish even a partial reply to the trace."""
        try:
            if events is not None:
                await events.aclose()
        finally:
            if self.needs_salvage:
                await agent._salvage_interrupted_llm_output(self.run_context, self.span)


class AgentParams(BaseModel):
    """Input parameters for Agent execution. Use either 'prompt' or 'messages', not both."""

    model_config = ConfigDict(extra="allow")

    prompt: Message | None = Field(
        None, description="Single input message. Memory is automatically resolved from previous runs."
    )
    messages: list[Message] | None = Field(
        None, description="Explicit list of messages. No automatic memory resolution."
    )

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> "AgentParams":
        """Ensure exactly one of prompt or messages is set."""
        if self.prompt is not None and self.messages is not None:
            logger.warning("Calling agent with both 'prompt' and 'messages'. Using 'messages'.")
        if self.prompt is None and self.messages is None:
            raise ValueError("Must specify either 'prompt' or 'messages'.")
        return self

    @classmethod
    def model_json_schema(cls, **_kwargs: Any) -> dict[str, Any]:
        """Custom schema for using agents as tools."""
        fields = {"role": {"type": "string", "enum": ["user"]}, "content": {"type": "array", "items": {}}}
        prompt = {"type": "object", "title": "TimbalMessage", "properties": fields}
        return {"type": "object", "properties": {"prompt": prompt}, "required": ["prompt"]}


class Agent(Runnable):
    """Orchestrates LLM interactions with autonomous tool calling."""

    _dumps_memory: ClassVar[bool] = True
    """Its spans always serialize a ``memory`` key, ``null`` until it assembled one (see Span.model_dump)."""

    model: SkipValidation[Model | str]
    """LLM model identifier (e.g., 'openai/gpt-4o-mini', 'anthropic/claude-haiku-4-5') or a TestModel for offline testing."""
    system_prompt: (
        str
        | SystemPrompt
        | dict[str, str]
        | Callable[[], str | SystemPrompt | dict[str, str]]
        | Callable[[], Coroutine[Any, Any, str | SystemPrompt | dict[str, str]]]
        | None
    ) = None
    """System prompt. A string, a :class:`SystemPrompt` (static prefix, then a per-turn suffix), or a
    sync/async callable returning either.

    Or named sections (``{name: text}``, or a callable returning them): a root agent then pins them
    in session data and sends the same prompt every turn, so the provider's prompt cache keeps
    hitting. A section that changes (a date, a task list) or goes away reaches the model as a
    runtime note before that turn's user message, once; the pinned sections are refreshed when
    compaction rewrites the history anyway. Subagents send the sections as they are."""
    tools: list[SkipValidation[RunnableLike]] = []
    """List of tools available to the agent. Can be functions, dicts, or Runnable objects."""
    skills_path: str | Path | None = None
    """Path to the skills directory."""
    skills_include: list[str] | None = None
    """Whitelist of skill directory names to load from skills_path. If None, all are loaded.
    Mutually exclusive with skills_exclude. Unknown names raise ValueError."""
    skills_exclude: list[str] | None = None
    """Blacklist of skill directory names to skip from skills_path.
    Mutually exclusive with skills_include."""
    max_iter: int = 10
    """Maximum number of LLM->tool call iterations before stopping."""
    on_max_iter: OnMaxIter = "final_answer"
    """What happens once ``max_iter`` is spent and the model still wants tools.

    ``"final_answer"`` (default): append ``DEFAULT_MAX_ITER_NOTICE`` as a user message and make
    one more tool-less LLM call. ``"stop"``: append ``DEFAULT_MAX_ITER_STOP_MESSAGE`` as the
    assistant reply, no LLM call. ``"error"``: raise :class:`timbal.errors.MaxIterExceeded`
    (one-shot runs — memory is left ending in an unanswered tool batch).

    A callable (sync or async) receives a :class:`MaxIterContext` and returns a ``Message``:
    ``role="user"`` acts as the notice for a final tool-less call, ``role="assistant"`` is the
    reply and ends the turn, ``None`` makes the tool-less call silently; raising fails the run.
    Injected messages are tagged runtime (``kind="max_iter_notice"`` / ``"max_iter_stop"``) so
    ``Message.is_runtime()`` hides them from transcripts and input guardrails."""
    max_background_concurrent: int | None = 20
    """Max in-flight background children for this agent's session bag.
    ``None`` = unlimited. Applied at turn start; also settable via
    ``TIMBAL_MAX_CONCURRENT_BACKGROUND`` when no Agent override is active yet."""
    max_background_depth: int | None = None
    """Max background spawn nesting depth. ``None`` = unlimited.
    ``1`` allows only top-level (non-background) code to detach children —
    a background child cannot spawn further background work.
    Override with ``TIMBAL_MAX_BACKGROUND_DEPTH``."""
    max_background_log_events: int | None = background.DEFAULT_BG_LOG_MAX_EVENTS
    """Ring-buffer cap on events retained per background child (default 50_000).
    ``None`` = unlimited. Env: ``TIMBAL_BG_LOG_MAX_EVENTS``."""
    max_background_log_bytes: int | None = background.DEFAULT_BG_LOG_MAX_BYTES
    """Ring-buffer byte cap per background child (default 32 MiB).
    ``None`` = unlimited. Env: ``TIMBAL_BG_LOG_MAX_BYTES``."""
    background_task_retention_secs: float = background.DEFAULT_BG_TASK_RETENTION_SECS
    """Drop finished task records from the session bag after this many seconds
    (default 300). ``0`` = keep forever. Env: ``TIMBAL_BG_TASK_RETENTION_SECS``."""
    background_transcript_tool: bool = False
    """When True, register ``read_background_transcript`` for the LLM once this
    session has background tasks. Default off — summaries via
    ``get_background_task`` are enough for most agents."""
    salience_tool: bool = False
    """Give a root agent a ``mark_salient(why)`` tool: it appends ``why`` to its turn span's
    ``metadata.memory.salient`` (``timbal.state.mark_salient``), for memory consolidation to read
    first (monolith#565). Writes no memory and costs no model call."""
    delivery: Literal["text", "tool"] = "text"
    """How a root agent's replies reach the user. ``"text"`` (default): its final answer.
    ``"tool"``: only what it sends with ``send_message(text, end_turn=False)``, each message the
    moment it is sent (a ``Custom`` delta of kind ``"message"``, screened by the model-output
    guardrails first), so a turn can say several things, give updates mid-work, or say nothing.
    ``end_turn=True`` ends the turn after that tool batch, with no further model call. Other text
    is a draft, delivered only when the turn sent nothing (unless it is the silent reply). The
    turn's output is what was delivered. Subagents always answer with their final text."""
    steering: bool | None = None
    """Let what is posted to the session while a turn runs join that turn after its current
    tool batch, instead of waiting for the next one: session events on ``lane="next"`` and user
    messages sent with ``mode="steer"`` (``ChatSession.send``). A user message joins as a user
    message (input guardrails screen it, and it restores the ``max_iter`` budget); an event as a
    runtime notice. The turn does not end while one is waiting: it calls the model once more.
    ``None`` (default): on for runs a ``ChatSession`` starts, off otherwise. Never for a turn its
    channel keeps closed (a ``ChatSession`` wake), even when ``True``. Root agents only — except
    that an agent running as a background task reads the messages sent to that task
    (``message_background_task``) between its steps unless this is ``False``."""
    stream_idle_timeout: float | None = 300.0
    """Seconds a model stream may send nothing before the call is given up
    (:class:`timbal.errors.ModelStreamStalled`). Before the first chunk the attempt is
    retried like a timeout (``max_retries``); after it, the call fails, since another
    attempt would repeat what was already sent. ``None`` waits forever. Raise it for
    models that think for minutes without streaming anything."""
    tool_search: Literal["auto", "client", "dispatch", "off"] = "auto"
    """How the model finds tools marked ``defer_loading`` (``Tool.defer_loading``,
    ``MCPServer(defer_loading=True)``) without carrying all their schemas on every call.
    ``"auto"``: Claude 4.5 and later use Anthropic's tool search (it runs server-side within the
    same response, and found tools load without changing the cached prompt prefix); other models
    get a ``search_tools`` tool whose finds stay loaded for the session, after the other tools.
    ``"client"``: always ``search_tools``. ``"dispatch"``: the tools offered never change, so the
    cached prefix survives every search: ``search_tools`` returns the schemas it finds and the
    model runs one with ``call_tool(name, arguments)``, which runs as a direct call would
    (approval, guardrails, spans under the tool's own name). ``"off"``: nothing is deferred."""
    max_consecutive_denials: int | None = 3
    """Tool calls in a row that may be denied (approval) or blocked (``tool_args``
    guardrail) before the agent stops trying: it is told not to route around the
    refusals, and its next model call gets no tools, so it answers the user. A tool call
    that succeeds resets the count. ``None`` turns the breaker off."""
    max_denials_window: tuple[int, int] | None = None
    """``(denied, calls)``: the same stop once ``denied`` of the agent's last ``calls`` tool calls were denied
    or blocked, in a row or not (e.g. ``(10, 50)``). Counted across the session's turns (kept in its session
    data), so a bot that keeps probing refused actions over many wakes is stopped too. ``None`` (default): off."""
    approval_reviewer: SkipValidation[Any] = None
    """Decides approval gates of this agent's tool calls before a person is asked: an
    :class:`~timbal.core.approval_reviewer.ApprovalReviewer`, a model string (a cheap one), or a function
    ``(ApprovalRequest) -> "approve" | "deny" | "escalate"``. ``escalate`` (and any failure) asks a person as
    before, with the reviewer's reason on the card; a denial reaches the model like a person's. Covers
    subagents without a reviewer of their own. Grants and resume values are honored first. ``None``: off."""
    max_tokens: int | None = None
    """Maximum tokens for the LLM response. Required for Anthropic models."""
    memory_compaction: list[SkipValidation[MemoryCompactor]] | SkipValidation[MemoryCompactor] | None = None
    """Memory compaction strategies applied after resolve_memory. Reduces context window usage.
    Can be a single compactor or list (applied in order). Built-in strategies:
    compact_tool_results(keep_last_n=None, threshold=0, replacement=None),
    keep_last_n_messages(n), keep_last_n_turns(n),
    summarize(threshold, model=None, keep_last_n=4, max_summary_tokens=500).
    summarize uses the agent's model by default; override with a cheaper model if needed.
    Compaction is triggered automatically when context window utilization exceeds memory_compaction_ratio."""
    memory_compaction_ratio: float = 0.75
    """Context window utilization ratio that triggers compaction. Uses the token usage of the last
    LLM call that reported context tokens, plus an estimate of the messages added after its
    request and output, against the context window (from models.yaml) of the model the run
    calls. Set to 0.0 to always compact, or 1.0 to effectively disable auto-triggering.
    Default: 0.75 (75%)."""
    memory_compaction_prepare_ratio: float | None = None
    """Prepare compaction ahead of time, so no turn waits for a summarizer call. Past this
    utilization (below ``memory_compaction_ratio``) the strategies run in the background on
    the history so far, while the turn goes on: mid-turn the result is swapped in at the next
    step, and a turn that ends past it hands the result to the next turn (stored in the run's
    session data, so it works across processes). A history that changed under it (an
    interrupt, a steer) discards it and compaction runs inline as before. Reaching
    ``memory_compaction_ratio`` first waits for the one in progress instead of starting
    another. Costs a summarizer call earlier than inline compaction would. ``None`` (default):
    compaction only runs inline."""
    tool_result_limit: SkipValidation[ToolResultLimit | int | None] = None
    """Size limit applied to every tool result when it is produced (before it enters memory).
    An int is shorthand for ToolResultLimit(threshold=int). The default action (Spill) persists
    oversized results to an offload store, keeps a preview + handle inline, and auto-registers a
    read_offloaded tool so the model can page the full content back on demand. Override per
    tool with Tool(result_limit=...); pinned tools and error results are always exempt.
    See timbal.core.tool_result_offload."""
    attachment_limit: SkipValidation[ToolResultLimit | int | None] = None
    """Size limit for file attachments that providers receive as pasted text (anything but
    images, PDFs and audio). Applied to each request, not to memory: an attachment whose text
    reaches the threshold is sent as a stand-in, while memory and traces keep the file. With
    Spill (the default action) the text is saved once to the offload store (shared with
    tool_result_limit) and read back through read_offloaded. Default None sends attachments
    as before, except one estimated to exceed the model's context window on its own, which
    every model call cuts to a preview. See timbal.core.attachment_limit."""
    guardrails: SkipValidation[Any] = None
    """Content guardrails applied at the four edges of the run (input, model output, tool
    args, tool results). Accepts the string "default" (PII redact + secret redaction +
    prompt-injection block), a list mixing shorthand strings ("pii:redact",
    "injection:block", "secrets", "moderation:warn", ...), Guardrail instances, and plain
    callables. See timbal.guardrails."""
    guardrail_mode: Literal["enforce", "shadow"] = "enforce"
    """"shadow" runs every rail and records verdicts in events/traces without enforcing
    anything — zero-risk production rollout. Flip to "enforce" (default) when the trace
    data looks right. Per-rail override: Guardrail(shadow=True)."""
    max_guardrail_retries: int = 2
    """Budget for guardrail "retry" verdicts per turn (the reask loop). Exhaustion blocks
    with the last rejection reason."""
    max_leaked_tool_call_retries: int = 2
    """GPT-5.x on the Responses API occasionally writes a tool call as text instead of a
    `function_call` item (`to=functions.x …`). The collector runs what it can parse; when
    the call never got its arguments there is nothing to run and nothing to show, so the
    step is re-requested — with the model's reasoning items kept — up to this many times
    per turn instead of ending the turn empty. 0 disables."""
    temperature: float | None = None
    """Sampling temperature for the LLM response."""
    output_model: type[BaseModel] | None = None
    """BaseModel to generate a structured output."""
    output_model_context: Any = None
    """Validation context passed to Pydantic's model_validate when validating output_model responses."""
    model_params: dict[str, Any] = {}
    """Additional provider-specific LLM parameters (e.g. thinking, service_tier, logprobs, top_p, stop)."""
    base_url: str | None = None
    """Custom base URL for the LLM API."""
    api_key: SecretStr | None = None
    """Custom API key for the LLM API."""

    def model_post_init(self, __context: Any) -> None:
        """Initialize agent after Pydantic model creation."""
        super().model_post_init(__context)
        from .approval_reviewer import ApprovalReviewer

        self._approval_reviewer = ApprovalReviewer.coerce(self.approval_reviewer)
        window = self.max_denials_window
        if window is not None and not (isinstance(window, tuple) and len(window) == 2 and 0 < window[0] <= window[1]):
            raise ValueError(f"max_denials_window must be (denied, calls) with 0 < denied <= calls, got {window!r}")
        prepare = self.memory_compaction_prepare_ratio
        if prepare is not None and not 0.0 < prepare < self.memory_compaction_ratio:
            raise ValueError(
                "memory_compaction_prepare_ratio must be above 0 and below memory_compaction_ratio "
                f"({self.memory_compaction_ratio}), got {prepare}."
            )
        # Plain instance attributes (not PrivateAttr) — read on every agent turn.
        self._send_tools: dict[str, Tool] = {}
        # salience_tool=True: the mark_salient tool, by name (built once per agent and name).
        self._salience_tools: dict[str, Tool] = {}
        # Batches that hold two sends or more, by the call id of the agent span running them.
        self._send_orders: dict[str, SendOrder] = {}
        self._system_prompt_fn: Callable | None = None
        self._system_prompt_fn_is_async: bool = False
        self._system_prompt_skills: str | None = None
        self._path = self.name

        # Handle callable system_prompt
        if callable(self.system_prompt):
            self._system_prompt_fn = self.system_prompt
            self._system_prompt_fn_is_async = self._inspect_callable(self.system_prompt)["is_coroutine"]
            self.system_prompt = None

        # Backward compat: silently promote known keys from model_params to individual fields
        model_options = ("max_tokens", "temperature", "base_url", "api_key")
        if self.model_params:
            for key in (*model_options, "validation_context"):
                if key in self.model_params:
                    target = "output_model_context" if key == "validation_context" else key
                    value = self.model_params.pop(key)
                    if getattr(self, target) is None:
                        setattr(self, target, value)

        if not isinstance(self.model, str):
            model_provider = getattr(self.model, "provider", "test")
            model_name = getattr(self.model, "model_name", "model")
        else:
            model_provider, model_name = self.model.split("/", 1)
            if model_provider == "anthropic" and not self.max_tokens:
                raise ValueError("'max_tokens' is required for claude models.")

        if self.tools and self.output_model is not None:
            logger.warning(
                "Using both 'tools' and 'output_model' together may cause unexpected behavior. "
                "Consider using one or the other."
            )

        # Build default params for the internal LLM tool from individual fields
        _llm_default_params = {
            key: value for key in (*model_options, "stream_idle_timeout") if (value := getattr(self, key)) is not None
        }
        if self.model_params:
            _llm_default_params["provider_params"] = self.model_params

        self._llm = Tool(
            name="llm",
            handler=_llm_router,
            default_params=_llm_default_params,
            record_default_request_usage=False,
            metadata={
                "type": "LLM",
                "model_provider": model_provider,
                "model_name": model_name,
            },
        )
        self._llm.nest(self._path)

        self._init_skills()

        # Normalize tools and prevent duplicate names
        names: set[str] = set()
        skills = []
        for i, tool in enumerate(self.tools):
            if isinstance(tool, Skill):
                if tool.name in names:
                    raise ValueError(f"Skill '{tool.name}' already exists. You can only add a skill once.")
                tool._agent_path = self._path
                names.add(tool.name)
                skills.append(tool)
                continue
            if isinstance(tool, ToolSet):
                # Non-Skill ToolSets are resolved later in _resolve_tools()
                continue
            if not isinstance(tool, Runnable):
                tool = Tool(**tool) if isinstance(tool, dict) else Tool(handler=tool)
            if tool.name in names:
                raise ValueError(f"Tool {tool.name} already exists. You can only add a tool once.")
            names.add(tool.name)
            tool.nest(self._path)
            self.tools[i] = tool

        if skills:
            self._system_prompt_skills = f"""<skills>
Skills provide additional knowledge of a specific topic. The following skills are available:
{chr(10).join([f"- **{skill.name}**: {skill.description}" for skill in skills])}
In skills documentation, you will encounter references to additional files.
If the file is relevant for the user query, USE the `read_skill` tool to get its content.
</skills>"""
            read_skill_tool = ReadSkill(agent_path=self._path, skills=skills)
            read_skill_tool.nest(self._path)
            read_skill_tool._builtin = "read_skill"
            self.tools.append(read_skill_tool)

        self._init_tool_result_offload()
        self._init_guardrails()

        self._is_orchestrator = True
        self._is_coroutine = False
        self._is_gen = False
        self._is_async_gen = True

    def _init_tool_result_offload(self) -> None:
        """Normalize tool result limits and set up the offload store + read-back tool.

        The store is only created when some configuration can actually spill (agent-level or
        static per-tool Spill action). ``read_offloaded`` is registered whenever a store is
        reachable — including a store brought by a ``summarize(store=...)`` compactor for its
        canonical record — so every handle the model may encounter is readable.
        """
        if isinstance(self.tool_result_limit, int):
            self.tool_result_limit = ToolResultLimit(threshold=self.tool_result_limit)
        if isinstance(self.attachment_limit, int):
            self.attachment_limit = ToolResultLimit(threshold=self.attachment_limit)

        def _can_spill(limit: Any) -> bool:
            return isinstance(limit, ToolResultLimit) and isinstance(limit.action, Spill)

        tool_spills = _can_spill(self.tool_result_limit)
        for tool in self.tools:
            if isinstance(tool, Tool):
                if isinstance(tool.result_limit, int):
                    tool.result_limit = ToolResultLimit(threshold=tool.result_limit)
                tool_spills = tool_spills or _can_spill(tool.result_limit)

        compactor_store = None
        strategies = self.memory_compaction
        for compactor in strategies if isinstance(strategies, list) else (strategies,):
            state = getattr(compactor, "_state", None)
            if isinstance(state, dict) and state.get("store") is not None:
                compactor_store = state["store"]
                break

        self._offload_store = None
        self._attachment_spills = AttachmentSpills()
        if tool_spills or _can_spill(self.attachment_limit):
            configured = None
            for limit in (self.tool_result_limit, self.attachment_limit):
                if isinstance(limit, ToolResultLimit) and limit.store is not None:
                    configured = limit.store
                    break
            if configured is None and not tool_spills:
                # Only attachments spill: share the compactor's store, which read_offloaded reads.
                configured = compactor_store
            self._offload_store = configured or LocalOffloadStore()

        read_store = self._offload_store if self._offload_store is not None else compactor_store
        self._read_offloaded = None
        if read_store is not None:
            self._read_offloaded = create_read_offloaded(read_store)
            self._read_offloaded.nest(self._path)
            self._read_offloaded._builtin = "read_offloaded"

    def _init_guardrails(self) -> None:
        """Build the guardrail runner and wire it into the agent's tools.

        Agent-level rails are injected into every tool so tool_args checks run inside
        ``Runnable._stream`` (after validation, before the approval gate — where an
        ``escalate`` verdict can force the gate). The internal LLM wrapper and
        ``read_offloaded`` are exempt: their inputs are framework-owned.
        """
        self._guardrail_runner = build_guardrail_runner(
            self.guardrails, mode=self.guardrail_mode, max_retries=self.max_guardrail_retries
        )
        self._llm._guardrails_exempt = True
        if self._read_offloaded is not None:
            self._read_offloaded._guardrails_exempt = True
        for tool in self.tools:
            if isinstance(tool, Runnable):
                self._wire_tool_guardrails(tool)

    def _wire_tool_guardrails(self, tool: Runnable) -> None:
        """Normalize a tool's local rails and inject the agent-level runner."""
        if getattr(tool, "_guardrails_exempt", False):
            return
        raw = getattr(tool, "guardrails", None)
        if raw:
            # A bare string is one spec (or the "default" preset) — iterating it would
            # coerce each character as a rail.
            if isinstance(raw, str) and raw.strip().lower() == "default":
                tool.guardrails = default_safety()
            else:
                rails = raw if isinstance(raw, list | tuple) else (raw,)
                tool.guardrails = [coerce_rail(rail) for rail in rails]
        if self._guardrail_runner is not None:
            tool._set_agent_guardrails(self._guardrail_runner)

    def explain_guardrails(self) -> str:
        """Human-readable table of the configured rails: stages, actions, order.

        Debugging-quality introspection: what will actually run, in which order, and
        whether anything is shadowed.
        """
        if self._guardrail_runner is None:
            return "No guardrails configured."
        lines = [f"Guardrails ({self._guardrail_runner.mode} mode, {len(self._guardrail_runner.rails)} rails):"]
        for i, row in enumerate(self._guardrail_runner.describe(), 1):
            actions = ", ".join(f"{stage}={action}" for stage, action in row["actions"].items())
            flags = [name for name in ("shadow", "strict") if row[name]]
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            lines.append(f"  {i}. {row['name']} ({row['type']}): {actions}{suffix}")
        return "\n".join(lines)

    def _init_skills(self) -> None:
        """Validate skill filter params and append filtered Skill instances from `skills_path` to `self.tools`."""
        if self.skills_include is not None and self.skills_exclude is not None:
            raise ValueError("'skills_include' and 'skills_exclude' are mutually exclusive. Use only one.")
        if (self.skills_include is not None or self.skills_exclude is not None) and self.skills_path is None:
            raise ValueError("'skills_include' and 'skills_exclude' require 'skills_path' to be set.")
        if self.skills_path is None:
            return

        self.skills_path = Path(self.skills_path).expanduser().resolve()
        if not self.skills_path.is_dir():
            raise ValueError(f"Skills directory {self.skills_path} does not exist or is not a directory.")

        available = {p.name: p for p in self.skills_path.iterdir() if p.is_dir()}

        if self.skills_include is not None:
            missing = set(self.skills_include) - available.keys()
            if missing:
                raise ValueError(f"Skills not found in {self.skills_path}: {sorted(missing)}")
            selected = self.skills_include
        elif self.skills_exclude is not None:
            excluded = set(self.skills_exclude)
            selected = [name for name in available if name not in excluded]
        else:
            selected = list(available)

        for name in selected:
            self.tools.append(Skill(path=available[name]))

    @override
    def get_config(self) -> dict[str, Any]:
        """See base class."""
        if self._system_prompt_fn is not None:
            system_prompt = f"<{self._system_prompt_fn.__name__}>"
        elif isinstance(self.system_prompt, SystemPrompt):
            # The text the model gets, static part first: readers of the config
            # (``codegen flow``, the platform's editor) treat the prompt as text.
            system_prompt = self.system_prompt.as_text()
        else:
            system_prompt = self.system_prompt

        config = self._annotate_config(
            {
                "model": _coerce_model_to_str(self.model),
                "system_prompt": system_prompt,
                "max_iter": self.max_iter,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "base_url": self.base_url,
                "api_key": self.api_key,
            }
        )

        config["fallbacks"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "x-timbal-ref": "models"},
                    "max_retries": {"type": "integer", "default": 2},
                    "retry_delay": {"type": "number", "default": 1.0},
                    "api_key": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                    "base_url": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                    "provider_params": {"anyOf": [{"type": "object"}, {"type": "null"}], "default": None},
                },
                "required": ["model"],
            },
            "value": _extract_fallbacks(self.model),
        }

        # ``voice_config`` is not a declared field — it rides ``extra="allow"``
        # and the voice server reads it via ``getattr`` (merge_voice_config).
        # Surface it here so get-flow round-trips what set-config writes. It
        # may be a dict, a zero-arg callable, or a VoiceConfig instance.
        vc = getattr(self, "voice_config", None)
        if vc is not None and not isinstance(vc, dict):
            if callable(vc):
                vc = f"<{getattr(vc, '__name__', 'callable')}>"
            elif isinstance(vc, BaseModel):
                vc = vc.model_dump(exclude_none=True)
            else:
                vc = str(vc)
        if isinstance(vc, dict):
            vc = self._coerce_to_json_safe(vc)
        # "callable" mirrors how system_prompt advertises non-serialisable
        # variants (see _partial_schema) — the value is then a "<fn_name>"
        # placeholder string rather than an object.
        config["voice_config"] = {
            "anyOf": [{"type": "object"}, {"type": "callable"}, {"type": "null"}],
            "default": None,
            "value": vc,
        }

        return {**super().get_config(), **config}

    @override
    def nest(self, parent_path: str) -> None:
        """See base class."""
        self._path = f"{parent_path}.{self.name}"
        self._llm.nest(self._path)
        for tool in self.tools:
            if isinstance(tool, Runnable):
                tool.nest(self._path)

    @override
    @computed_field
    @cached_property
    def params_model(self) -> BaseModel:
        """See base class."""
        return AgentParams

    @override
    @computed_field
    @cached_property
    def return_model(self) -> Any:
        """See base class."""
        if self.output_model is not None:
            return self.output_model
        return Message

    def stream_until_idle(
        self, *, max_idle_secs: float = 300.0, max_continuations: int = 10, **kwargs: Any
    ) -> "AgentContinuation":
        """Stream a turn plus automatic follow-ups for background completions.

        Every turn has its own run id and OUTPUT; a follow-up's prompt is the
        completion notice. The stream closes when no children/notices remain,
        or on a limit, pause, unsuccessful run, ``stop()``, or another root turn
        in the session (which preempts it while it waits). Inspect
        ``stop_reason`` after iteration; children keep running. Hosts that gate
        follow-ups (e.g. on voice playback) use ``AgentContinuation(admit=...)``.
        """
        from .continuation import AgentContinuation

        return AgentContinuation(self, max_idle_secs=max_idle_secs, max_continuations=max_continuations, **kwargs)

    async def _resolve_input_params(self, input: dict[str, Any] | None = None) -> dict[str, Any]:
        """Resolve run defaults and a callable ``system_prompt`` before the trace dump.

        Voice turns pass a callable so it sees the forked ``RunContext`` (session
        data, ``parent_id``). A string is left as-is. The resolved text is what
        lands on ``span.input``.
        """
        if input and MESSAGE_MODEL_ENTRY in input and isinstance(chain := input.get("model"), FallbackModel):
            # A raw replay can resupply a session-owned chain. Its stored reference is the selected name.
            name = input[MESSAGE_MODEL_ENTRY]
            selected = chain.select(name)
            if selected is None:
                raise ValueError(f"The supplied FallbackModel has no entry for {name!r}.")
            input = {**input, "model": name, MESSAGE_MODEL_ENTRY: selected}
        if (
            input
            and isinstance(model := input.get("model"), str)
            and (self._default_fixed_params or self._default_runtime_params)
        ):
            # A completed input names its model but omits settings taken from the inner LLM tool.
            # Scope the defaults again before Runnable can inject or evaluate them on replay.
            input = dict(input)
            scheduler.scope_provider_settings(input, model, self, only_run_defaults=True)
        resolved = await super()._resolve_input_params(input)
        if input and "model" in input:
            for key in scheduler.PROVIDER_SETTINGS:
                if resolved.get(key) == scheduler.USE_LLM_DEFAULT:
                    if scheduler.model_provider(resolved["model"]) == scheduler.model_provider(self.model):
                        del resolved[key]
                    else:
                        # The agent's declared provider may have changed since this input was stored.
                        resolved[key] = None
        prompt = resolved.get("system_prompt")
        if callable(prompt):
            value = prompt()
            if inspect.isawaitable(value):
                value = await value
            resolved["system_prompt"] = value
        return resolved

    async def _resolve_system_prompt(self) -> str | SystemPrompt | dict[str, str] | None:
        """Resolve system prompt by executing callable or embedded template functions.

        Sections (``{name: text}``) come back as a dict, skills as their own section.
        """
        system_prompt = self.system_prompt

        if self._system_prompt_fn is not None:
            system_prompt = await self._execute_runtime_callable(
                self._system_prompt_fn, self._system_prompt_fn_is_async
            )

        if isinstance(system_prompt, dict):
            sections = {str(name): text for name, text in system_prompt.items() if isinstance(text, str)}
            if self._system_prompt_skills and "skills" not in sections:
                sections["skills"] = self._system_prompt_skills
            return sections

        if self._system_prompt_skills:
            # Skills are stable, so they stay on the cached prefix.
            if isinstance(system_prompt, SystemPrompt):
                static = system_prompt.static
                skills = self._system_prompt_skills
                static = f"{static}\n\n{skills}" if static else skills
                system_prompt = system_prompt.model_copy(update={"static": static})
            elif not isinstance(system_prompt, str):
                system_prompt = self._system_prompt_skills
            else:
                system_prompt += "\n\n" + self._system_prompt_skills

        if system_prompt is not None and not isinstance(system_prompt, str | SystemPrompt):
            logger.warning(
                "Invalid system prompt type after resolution, ignoring...",
                system_prompt=system_prompt,
                system_prompt_type=type(system_prompt).__name__,
            )
            system_prompt = None

        return system_prompt

    def _voice_system_prompt(self, system_prompt: str | SystemPrompt | None) -> str | SystemPrompt | None:
        """On a voice turn of this agent, keep per-turn facts after the static prefix.

        Greeting and filler agents are different instances, so they do not pick
        up the call's caller, clock, or customer block.
        """
        session = CURRENT_VOICE_SESSION.get()
        if session is None or session.agent is not self:
            return system_prompt
        return session.prompt_for_turn(system_prompt)

    def _synthesize_missing_tool_results(self, memory: list[Message], measurement: dict | None = None) -> None:
        """Repair an interrupted turn before adding a new prompt. A paused turn keeps its waiting calls."""
        repair_history(memory, measurement, model=self.model, path=self._path)

    def _default_resolver(self, resolver: Any) -> bool:
        # A proxy can forward both __class__ and __func__.
        return type(resolver) is MethodType and resolver.__func__ is _AGENT_RESOLVE_MEMORY and resolver.__self__ is self

    async def _resolve_turn_memory(self, run_context: Any, current_span: Any) -> bool:
        """Resolve through the public hook and report whether its cached history prefix can be reused."""
        try:
            resolve_memory = self.resolve_memory
            can_reuse_dump = self._default_resolver(resolve_memory)
            await resolve_memory()
        except (Suspend, PauseRequired) as pause:
            # A suspended override may have edited messages after super(). Persist its actual history
            # and, in an agent directory, the matching send ids. With no tracing or no assembled history,
            # resume will rebuild from the parent and there is nothing to serialize.
            unfinished = getattr(pause, "_memory_unassembled", None)
            if unfinished is not None and _left_as_given(current_span.memory, *unfinished):
                # Rebuild interrupted compaction from the parent so an in-place trim doesn't run twice.
                # An override can supply its own history before re-raising, including an empty list.
                current_span.memory = None
            if current_span.memory is not None and run_context._tracing_provider is not None:
                invalidate_message_dump_caches(current_span.memory)
                current_span._memory_dump = await dump(current_span.memory)
                if run_context._peer is not None:
                    await resume.paused_calls(self, run_context, current_span)
            raise
        return can_reuse_dump

    async def resolve_memory(self) -> None:
        """Resolve the turn's memory (``span.memory``) from the previous agent trace.

        An override can call ``await super().resolve_memory()`` and then edit or replace the history.
        The handler checks calls still waiting in that history against the parent record (resume.note_pause).
        It reuses the parent read saved on the span, even if an override replaces the entire history.
        If the override skips the base method, the handler checks for a parent when needed.
        """
        run_context = get_run_context()
        assert run_context is not None, "Run context not found"
        current_span = run_context.current_span()
        # Memory that is there already (set before this call, or by an earlier one) is not resolved here.
        resolving = not current_span.memory
        parent = await self._resolve_memory(run_context, current_span)
        if resolving:
            current_span._parent_read = parent

    async def _resolve_memory(self, run_context: Any, current_span: Any) -> Any:
        """The work of :meth:`resolve_memory`. Returns what it read of the run this one continues: what the handler
        needs from the parent span (resume.read_of), resume.PARENT_UNREADABLE or resume.PARENT_NOT_READ.
        """
        # Distinguish new runs with no measurement (e.g. a failed first call)
        # from legacy traces that predate this metadata entirely.
        current_span.metadata.setdefault("context_measurement", None)
        if current_span.memory:
            return resume.PARENT_NOT_READ

        # Subagents have isolated context
        if current_span.parent_call_id is not None:
            current_span.memory = [self._turn_prompt(current_span.input)]
            return resume.PARENT_NOT_READ

        # User can override the message list. Read from the paused parent when its last calls wait (and checked
        # again by the handler, resume.paused_calls, for the memory as it is then).
        loaded = self._turn_messages(current_span.input)
        if loaded is not None:
            current_span.memory = loaded
            _, read = await resume.check_history(self, run_context, loaded)
            if read is not resume.PARENT_NOT_READ and read is not resume.PARENT_UNREADABLE:
                resume.carry_peer_ids(current_span, read, loaded)
            return read

        # Memory stays unset until it holds the previous turns: a turn cancelled while loading
        # them must store no memory, which the next turn rebuilds (see _previous_memory), rather
        # than its prompt alone, which the next turn would take for the whole conversation.
        read = resume.PARENT_NOT_READ
        if run_context.parent_id:
            trace = await run_context._get_parent_trace()
            if trace is None:
                logger.error(
                    "Parent trace not found. Continuing without memory...",
                    parent_id=run_context.parent_id,
                    run_id=run_context.id,
                )
                run_context.update_usage("memory:parent_missing", 1)
                read = resume.PARENT_UNREADABLE
            elif (parent := self._own_span(trace)) is not None:
                return await history.assemble_history(self, run_context, current_span, trace, parent, dump)
            else:
                read = resume.NOTHING_PAUSED
        current_span.memory = [self._turn_prompt(current_span.input)]
        return read

    async def _previous_memory(self, run_context: Any, trace: Any, span: Any) -> tuple[list[Message], Any, dict | None]:
        """Most parents already have a history. Only interrupted turns need to follow earlier traces."""
        if isinstance(span.memory, list):
            return history.stored_memory(span, self.memory_compaction is not None)
        return await history.rebuild_memory(self, run_context, trace, span)

    def _own_span(self, trace: Any) -> Any:
        """This agent's span in a stored run; None when it has none, or several."""
        spans = trace.get_path(self._path)
        if len(spans) > 1:
            logger.warning(
                "Multiple spans found for agent path in parent trace; skipping memory resolution.",
                path=self._path,
                span_count=len(spans),
            )
            return None
        return spans[0] if spans else None

    _turn_prompt = staticmethod(history.turn_prompt)
    _turn_messages = staticmethod(history.turn_messages)

    def _inject_background_completions(self, current_span: Any) -> None:
        """Drain finished-task notices and posted session events into memory at turn start.

        Delivered between turns only so the parent is not interrupted while
        talking; a turn that steers also takes ``lane="next"`` events after a
        tool batch (:meth:`_take_steering`). User messages stay pending: they
        start turns of their own (``take_followup``) or steer one. Skipped for
        subagents and approval/suspend resumes (must not insert a user message
        between tool_use and tool_result). Peek APIs are unchanged; notices are
        one-shot after drain.
        """
        if current_span.parent_call_id is not None:
            return
        store = background.current_background_store()
        if store is None or resume.pending_calls(current_span.memory):
            return
        run_context = get_run_context()
        marker = run_context._continuation_owner
        channel = marker() if marker is not None else None
        if channel is not None and channel.lent:
            # A turn of a chat while a call has the session: it answers what was typed. Finished tasks
            # and events are the call's to speak (SessionScheduler.takes), so they stay pending for it.
            return
        notifications = store.drain_completions()
        if channel is None or run_context._steering is False:
            # Messages from other agents are for a turn the session starts itself, with its tools and its send. Not
            # a turn it did not start (another client's, chained onto one of its runs and admitted into it: no
            # send), nor a wake (the application's turn: a routine, a heartbeat, a recovery turn), under whose tool
            # policy the send may be hidden, or named so that the policy reaches another tool (one of the agent's
            # own called send_to_agent). Whether or not the session is in a directory now: a restored one is in
            # none until it joins again, and its recovery turn runs first. They start a turn of their own after it.
            events = store.drain_events(settle=False, where=lambda event: event.source not in ("user", "agent"))
        else:
            events = store.drain_events(settle=False, where=lambda event: event.source != "user")
        if not notifications and not events:
            return
        notice = background.format_session_notice(notifications, events)
        if events:
            current_span.metadata["session_events"] = [event.id for event in events]
            scheduler.record_delivery(run_context, current_span, events)
        memory = current_span.memory
        # Sit immediately before the current user prompt so history stays
        # [...prior turns..., completion notice, user prompt].
        if memory and memory[-1].role == "user":
            memory.insert(-1, notice)
        else:
            memory.append(notice)

    def _steers(self, run_context: Any, current_span: Any) -> bool:
        """Whether this turn takes ``lane="next"`` events between steps (see ``steering``)."""
        if current_span.parent_call_id is not None:
            return self._task_record(current_span) is not None
        if self.steering is None:
            return run_context._steering is True
        # A channel's False (a wake: its tool policy and silence are not a user's) beats the agent's True.
        return self.steering and run_context._steering is not False

    @property
    def _takes_task_messages(self) -> bool:
        return self.steering is not False

    def _task_record(self, current_span: Any) -> Any | None:
        """The background task this call is the detached root of, when it reads messages sent to it."""
        task_id = background.current_background_task_id()
        if task_id is None:
            return None
        store = background.current_background_store()
        record = store.get(task_id) if store is not None else None
        if record is None or not record.steerable or record.call_id != current_span.call_id:
            return None
        return record

    async def _take_steering(self, run_context: Any, current_span: Any) -> list[Any]:
        """The messages posted for the running turn (``lane="next"``), settled as delivered to it.

        A runtime notice for events, then one user message per message the user
        sent (screened one by one, so blocking one keeps the others). A
        background task takes the messages sent to it instead, as one user
        message: whoever sent them is who it works for.
        """
        if current_span.parent_call_id is not None:
            record = self._task_record(current_span)
            sent = record.take_messages() if record is not None else []
            if not sent:
                return []
            # Not settled or counted here: delivered once they are in memory (the caller, record.mark_read).
            # A task that ends while they are screened never read them, and its end reports them.
            steered = background.format_user_message(sent, steered=True)
            steered.metadata["sources"] = sorted({message.source for message in sent})
            return [steered]
        if run_context._cut is not None:
            run_context._cut.clear()  # what is drained now answers the cut; a later 'now' cuts again
        store = background.current_background_store()
        if store is None:
            return []
        marker = run_context._continuation_owner
        channel = marker() if marker is not None else None
        if channel is not None:
            # A channel's turn takes what is that channel's to answer (SessionScheduler.takes). In a
            # session a chat and a call share: a chat turn only what the user wrote (an application's
            # event waits for the call), a call's turn everything but that (it waits for the chat).
            events = store.drain_events(
                settle=False, where=lambda event: event.lane == "next" and channel.takes(event, store)
            )
        else:
            # Not a turn of the session's own: messages from other agents wait for one (see
            # _inject_background_completions).
            events = store.drain_events(
                settle=False,
                where=lambda event: event.lane == "next" and event.source != "agent",
            )
        if not events:
            return []
        if run_context._before_steering is not None and any(event.options for event in events):
            try:
                await run_context._before_steering(events)
            except BaseException:
                store.requeue([], events)
                raise
        current_span.metadata.setdefault("steered_events", []).extend(event.id for event in events)
        scheduler.record_delivery(run_context, current_span, events)
        messages = []
        others = [event for event in events if event.source != "user"]
        if others:
            messages.append(background.format_session_notice([], others))
        messages.extend(
            background.format_user_message([event], steered=True) for event in events if event.source == "user"
        )
        return messages

    async def _steer(
        self, turn: _AgentTurn, step_result: str, cut: asyncio.Event | None
    ) -> AsyncGenerator[BaseEvent, None]:
        """Screen queued messages in order. Only input kept in memory can start a new request.

        A blocked message leaves a runtime notice. A message redacted to nothing leaves no work
        for the model. Neither restores the tools withheld after a denial.
        """
        run_context, current_span = turn.run_context, turn.span
        if step_result == "cut" or (step_result == "batch" and cut is not None and cut.is_set()):
            await asyncio.sleep(NOW_COALESCE_SECS)
        turn.steered = None
        messages = await self._take_steering(run_context, current_span)
        runner = self._guardrail_runner
        screen = bool(messages) and runner is not None and runner.has_stage(GuardrailStage.INPUT)
        for message in messages:
            if screen and not message.is_runtime():
                text = message_text(message)
                ctx = GuardrailContext(stage=GuardrailStage.INPUT, agent_path=self._path, payload=message)
                outcome = await runner.run_stage(GuardrailStage.INPUT, text, ctx)
                record_guardrails_metadata(current_span, outcome.triggered, run_context=run_context)
                for guardrail_event in build_guardrail_events(
                    outcome.triggered, run_context=run_context, span=current_span
                ):
                    yield guardrail_event
                if outcome.verdict is not None:
                    message = _notice("steer_blocked", DEFAULT_STEER_BLOCKED_NOTICE.format(rail=outcome.rail.name))
                elif outcome.replaced and outcome.text != text:
                    replace_message_text(message, outcome.text)
            if await append_memory(current_span, message) and turn.steered != "user":
                turn.steered = "runtime" if message.is_runtime() else "user"

        if step_result == "cut" and turn.cut_record is not None and turn.steered is None:
            # Without a follow-up, the partial reply would prefill the next request.
            pop_memory(current_span)
            turn.cut_record["kept_chars"] = 0
            turn.needs_salvage = True
        if not messages or current_span.parent_call_id is None:
            return
        record = self._task_record(current_span)
        if record is None:
            return
        # A task receives one combined message. Acknowledge it only after screening and storage.
        if turn.steered is not None:
            read = record.mark_read(run_context.id)
            current_span.metadata.setdefault("task_messages", []).extend(message.id for message in read)
            run_context.update_usage("background:messages_delivered", len(read))
        else:
            record.leave_unread()

    def _apply_background_limits(self, run_context: Any) -> None:
        """Push Agent concurrent/depth caps onto the session BG store."""
        background.apply_background_limits(
            run_context,
            max_concurrent=self.max_background_concurrent,
            max_depth=self.max_background_depth,
            max_log_events=self.max_background_log_events,
            max_log_bytes=self.max_background_log_bytes,
            task_retention_secs=self.background_task_retention_secs,
        )

    # Bind the implementations directly so overrides still see calls made by the compaction strategies.
    _compact_preserving_last_assistant = history.compact_protected
    _maybe_compact_memory = history.compact_if_needed
    _compaction_boundary = history.compact_at_boundary
    _take_predecessors = background_compaction.take_predecessors
    _swap_prepared = background_compaction.swap_prepared
    _prepare_for_next_turn = background_compaction.prepare_for_next_turn
    _take_prepared = background_compaction.take_prepared
    _record_context_measurement = staticmethod(record_measurement)

    def _context_utilization(self, model: str, messages: list[Message], measurement: dict | None) -> float | None:
        return context_utilization(get_context_window(model), messages, measurement)

    async def _run_compactors(
        self, memory: list[Message], model: str, *, workers: list | None = None
    ) -> tuple[list[Message], list[dict]]:
        return await run_compactors(self.memory_compaction, memory, model, self._offload_store, workers=workers)

    _record_compaction = staticmethod(record_compaction)

    async def _raise_batch_stop(self, event: OutputEvent, run_context: Any, denials: _Denials | None = None) -> Never:
        """Only a resumable tool batch carries a denial streak forward. Commands run outside that loop."""
        if event.status.reason in _STOP_REASONS:
            raise RunCancelled(event.status.message or "", reason=event.status.reason)
        if denials is not None and denials.consecutive:
            session = await run_context.get_session()
            session.setdefault(_DENIAL_STREAK_KEY, {})[self._path] = {
                "run_id": run_context.id,
                "count": denials.consecutive,
            }
        raise PauseRequired(event)

    def _denial_threshold(self) -> float:
        """Check every batch with a window, even when a later success reset the streak."""
        if self.max_denials_window is not None:
            return 0
        return math.inf if self.max_consecutive_denials is None else self.max_consecutive_denials

    async def _check_denials(self, turn: _AgentTurn, denials: _Denials) -> bool:
        """Check the streak first. Consume any window crossing, including one carried through a pause."""
        path = self._path
        session = await turn.run_context.get_session()
        pending = session.get(_DENIAL_CROSSED_KEY) or {}
        limit = self.max_consecutive_denials
        if limit is not None and denials.consecutive >= limit:
            notice = DEFAULT_DENIAL_NOTICE.format(count=denials.consecutive)
            record = {"denials": denials.consecutive}
        elif self.max_denials_window is not None and (record := denials.crossed or pending.get(path)) is not None:
            notice = DEFAULT_DENIAL_WINDOW_NOTICE.format(count=record["denials"], calls=record["window"])
        else:
            return False
        denials.crossed = None
        if path in pending:
            # Sibling turns may still share the parent's dictionary.
            if len(pending) == 1:
                session.pop(_DENIAL_CROSSED_KEY)
            else:
                session[_DENIAL_CROSSED_KEY] = {k: v for k, v in pending.items() if k != path}
        logger.warning("Agent reached a denial limit.", path=path, **record)
        turn.span.metadata.setdefault("denial_limit", []).append(record)
        await append_memory(turn.span, _notice("denial_limit", notice))
        denials.consecutive = 0
        if self.max_denials_window is not None:
            (await denials.window(turn.run_context, path)).clear()  # stopped once: the count starts again
        return True

    # -- Compaction prepared in the background (memory_compaction_prepare_ratio) -----------------

    def _span_model(self, current_span: Any) -> str:
        return str(current_span.input.get("model") or self.model)

    def _prepare_compaction(self, current_span: Any, prefix: list[Message], utilization: float) -> "_Prepared":
        return _Prepared.start(self._run_compactors, self._span_model(current_span), prefix, utilization)

    async def _compact_step_memory(self, turn: _AgentTurn, send_name: str | None) -> None:
        """Keep the request, stored history and prompt sections in sync after a compaction."""
        current_span = turn.span
        memory = current_span.memory
        measured = current_span.metadata.get("context_measurement")
        # A compactor can mutate its input. Count the surviving measured messages against the original list.
        before = list(memory) if measured is not None else None
        turn.prepared = await self._compaction_boundary(current_span, turn.run_context, turn.prepared)
        if current_span.memory is memory:
            return
        current_span._memory_dump = await dump(current_span.memory)
        # A hook may have replaced the measurement while we waited for a background result.
        measured = current_span.metadata.get("context_measurement")
        if measured is not None and before is not None:
            measured["messages"] = _measured_after_compaction(before, measured["messages"], current_span.memory)

        if turn.sections is None:
            return
        prompt = turn.sections.refresh(self._path, current_span, turn.run_context)
        if prompt is None:
            return
        if send_name is not None:
            prompt = replies.with_delivery_note(prompt, send_name)
        if CURRENT_VOICE_SESSION.get() is not None:
            prompt = self._voice_system_prompt(prompt)
        turn.system_prompt = prompt

    async def _resolve_tools(
        self, i: int, tool_policy: Any = catalog._UNSET_POLICY
    ) -> tuple[list[Tool], dict[str, Tool]]:
        """Resolve the tools to be provided to the LLM."""
        tools, commands, _, _ = await self._resolve_step_tools(i, tool_policy)
        return tools, commands

    async def _resolve_step_tools(
        self, i: int, tool_policy: Any = catalog._UNSET_POLICY, withhold_tools: bool = False
    ) -> tuple[list[Tool], dict[str, Tool], set[str], Mapping[int, str]]:
        """Skip all resolution at the limit, including dynamic providers and voice updates."""
        if i >= self.max_iter:
            return [], {}, set(), catalog._NO_PROVIDERS
        return await catalog.resolve_catalog(self, tool_policy, withhold_tools)

    _plan_tool_search = search.plan_tool_search

    def _uses_tool_delivery(self, current_span: Any, inputs: dict[str, Any]) -> bool:
        """Consume a text override only where the agent would otherwise send messages."""
        if current_span.parent_call_id is not None or self.output_model is not None:
            return False
        requested = inputs.get("delivery")
        if isinstance(requested, str) and requested == "text":
            del inputs["delivery"]
            return False
        return True

    def _restore_delivery(self, current_span: Any, delivering: bool) -> int:
        """Carry the previous send count. Only an unfinished tool batch can still request an end to this turn."""
        metadata = current_span.metadata
        before = metadata.get("sent_before_pause", 0) if delivering else 0
        if "end_turn" in metadata and not (delivering and resume.pending_calls(current_span.memory)):
            del metadata["end_turn"]
            metadata.pop("silent", None)
        return before

    def _send_tool_name(self, names: Collection[str] | None = None) -> str:
        """``send_message``, renamed if one of the agent's own tools already has the name.

        ``names``: every tool name of the agent at a step (:meth:`_resolve_step_tools`): those of its tool
        sets, which are known only once resolved (an MCP server's own ``send_message``), and those a tool
        policy hides from the run. Without them, the agent's own tools.
        """
        if names is None:
            names = {tool.name for tool in self.tools if not isinstance(tool, ToolSet)}
        return _unused_name(SEND_MESSAGE_NAME, _SEND_MESSAGE_FALLBACKS, names)

    def _mark_salient_tool(self, name: str = MARK_SALIENT_NAME) -> Tool:
        """The ``mark_salient`` tool of ``salience_tool=True``: marks the agent's turn for memory consolidation.

        Built once per agent and name, and wired to the agent's rails like its own tools: a mark is a call,
        and what it writes (the reason, on the turn's span) is what those rails screen.
        """
        tool = self._salience_tools.get(name)
        if tool is not None:
            return tool

        def mark_salient(why: str) -> str:
            """Mark this moment as worth remembering later, with a short reason.

            Args:
                why: What is worth remembering and why, in one sentence.
            """
            from ..state import mark_salient as _mark

            if not (why.strip() if isinstance(why, str) else ""):
                raise ValueError("Nothing was marked: give a reason.")
            run_context = get_run_context()
            if not _mark(why, span=run_context.parent_span()):
                # (The agent's own metadata keeps something other than a mapping under "memory".)
                raise ValueError("Nothing was marked: this agent's metadata has no room for marks.")
            return "Marked."

        tool = Tool(
            name=name,
            description=(
                "Mark this moment as worth remembering for future sessions (a correction, a stated preference, a "
                "decision, a surprising failure), with a short reason. It costs nothing and changes nothing now."
            ),
            handler=mark_salient,
            read_only=True,
        )
        tool.nest(self._path)
        tool._builtin = MARK_SALIENT_NAME
        self._wire_tool_guardrails(tool)
        self._salience_tools[name] = tool
        return tool

    def _turn_tools(self, turn: _AgentTurn, builtins: BuiltinTools | None) -> BuiltinTools | None:
        """Decide which tools this turn can add. Dynamic catalogs are resolved separately on every step."""
        turn.may_defer = self.tool_search != "off" and search._has_deferred(self.tools, sources=True)
        if turn.span.parent_call_id is None and self.output_model is None:
            salience, peer = self.salience_tool, turn.run_context._peer
            if peer is not None:
                scheduler.note_peer_hops(turn.run_context, turn.span)
            if peer is not None or salience:
                if builtins is None:
                    builtins = BuiltinTools(False, _NO_KEPT_NAMES, catalog._NO_NAMES)
                builtins.peer = peer
                builtins.offer_salience = salience
        return builtins

    async def _prepare_model_batch(
        self,
        turn: _AgentTurn,
        tools: Mapping[str, Tool],
        calls: list[ToolUseContent],
        unloaded: Collection[str] | None,
        stores_first: bool,
        peers: bool,
    ) -> Mapping[str, Tool] | None:
        """Prepare new calls before the dispatch hook. Resumes keep their stored calls and peer send IDs."""
        schemaless = None
        # Dispatch can hide schemas even when no names remain to load. None means search is inactive.
        if unloaded is not None:
            schemaless = await search.prepare_deferred_calls(self, turn.span, tools, calls, unloaded)
        if stores_first and self._acts(tools, calls):
            # Persist the original calls before their side effects so recovery can find them after a crash.
            await turn.run_context._save_trace(barrier=True)
        if peers:
            start_batch(turn.span)
        return schemaless

    async def _open_tool_batch(
        self,
        step: _StepTools,
        calls: list[ToolUseContent],
        providers: Mapping[int, str],
        cut: asyncio.Event | None,
        turn: _AgentTurn,
    ) -> AsyncGenerator:
        """Run the dispatch hook on the original calls. Order sends using the targets that will actually run."""
        # Give pending cancellations a chance to arrive before starting tools.
        await asyncio.sleep(0)
        hook = turn.run_context._before_tool_dispatch
        if hook is not None:
            await hook(self._path, [(call.id, call.name, call.input) for call in calls])
        if self.tool_search == "dispatch":
            calls = [self._dispatched(step.by_name, call) for call in calls]
        if len(calls) == 1 and cut is None:
            return stream_tool(self, step, calls[0], providers)
        events = stream_batch(self, step, calls, providers, cut)
        if step.send_name is not None and len(calls) > 1:
            call_ids = [call.id for call in calls if call.name == step.send_name]
            if len(call_ids) > 1:
                return replies.in_send_order(self, events, turn.span.call_id, SendOrder(call_ids))
        return events

    @staticmethod
    def _record_allowed_tools(tools: list[Any], policy: Any) -> None:
        """Note on this agent's span the run's tool policy and what it let through at its latest tool resolution
        (``metadata.tool_policy`` / ``tool_policy_allowed``): proof after the fact that it was enforced, and how a
        session continuing a parked run restores a callable policy, which is not stored with the run."""
        run_context = get_run_context()
        if run_context is None:
            return
        try:
            span = run_context.current_span()
        except Exception:
            return
        span.metadata["tool_policy"] = describe_tool_policy(policy)
        # The latest decision only: a callable may take a permission back between steps.
        # Ordered by when it was made, not by when its span started: concurrent spans of one agent decide out
        # of start order, and the restore must not bring back a permission a later decision took away.
        allowed = sorted(path for tool in tools if (path := getattr(tool, "_path", None)))
        decided_at = _policy_decision_ns()
        span.metadata["tool_policy_allowed"] = allowed
        span.metadata["tool_policy_decided_at"] = decided_at
        # A run started inside a call of the run the policy came from keeps its spans in a trace of its own: note
        # the decision on that call's span too, where a session continuing the parked run restores it from.
        origin = run_context.__dict__.get("_tool_policy_origin")
        if origin is not None:
            origin_context, origin_call_id = origin
            origin_span = origin_context._trace.get(origin_call_id)
            if origin_span is not None:
                nested = origin_span.metadata.setdefault("nested_tool_policy_allowed", {})
                seen = nested.get(span.path)
                if seen is None or decided_at >= seen["at"]:
                    nested[span.path] = {"allowed": allowed, "at": decided_at}

    @staticmethod
    def _tool_allowed(tool: Any, policy: Any) -> bool:
        """Whether a run's tool policy (``RunContext._tool_policy``) lets the model see ``tool``.

        ``"read_only"``: tools declared ``read_only`` (MCP: ``readOnlyHint``) and the agent's
        own readers. A collection of names: those tools. A callable: ``policy(tool)``.
        ``ReadOnlyWithin``: read-only, and only what the policy it narrows allowed.
        """
        if policy == READ_ONLY_POLICY:
            return bool(getattr(tool, "read_only", False)) or tool.name in catalog._READ_ONLY_BUILTINS
        if isinstance(policy, ReadOnlyWithin):
            return Agent._tool_allowed(tool, READ_ONLY_POLICY) and policy.allows(tool)
        if callable(policy):
            return bool(policy(tool))
        return tool.name in policy

    def _synthetic_event(
        self,
        name: str,
        status: RunStatus,
        *,
        input: Any = None,
        output: Any = None,
        error: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> OutputEvent:
        """OutputEvent for something that never ran as a span (no LLM, no tool).

        Lives at ``<agent>.<name>``; ``parent_call_id`` is None on purpose — there is no span
        to link it to.
        """
        run_context = get_run_context()
        now = int(time.time() * 1000)
        return OutputEvent(
            run_id=run_context.id if run_context is not None else "",
            parent_run_id=None,
            path=f"{self._path}.{name}",
            call_id=uuid7(as_type="hex"),
            parent_call_id=None,
            input=input,
            status=status,
            output=output,
            error=error,
            t0=now,
            t1=now,
            usage={},
            metadata=metadata or {},
        )

    def _acts(self, tools: Mapping[str, Tool], tool_calls: list[ToolUseContent]) -> bool:
        """Judge a dispatch by its target. Unknown tools and unresolved dispatches count as acting."""
        if self.tool_search == "dispatch":
            tool_calls = [self._dispatched(tools, call) for call in tool_calls]
        return any(not getattr(tools.get(call.name), "read_only", False) for call in tool_calls)

    _dispatched = staticmethod(search.dispatched)

    def _tool_for_call(self, tools: Mapping[str, Tool], tool_call: ToolUseContent) -> Tool | None:
        """The tool a call runs on (by name; the legacy ``read_offloaded`` names too), or None."""
        tool = tools.get(tool_call.name)
        if tool is None and tool_call.name in LEGACY_READ_OFFLOADED_NAMES:
            return next((t for t in tools.values() if t is self._read_offloaded), None)
        return tool

    def _resolve_tool_for_call(self, tools: Mapping[str, Tool], tool_call: ToolUseContent) -> Tool | None:
        """Find the tool for a call, logging when the LLM asked for an unknown one."""
        tool = self._tool_for_call(tools, tool_call)
        if tool is None:
            logger.warning(
                "LLM called unknown tool; feeding error back so it can self-correct.",
                agent_path=self._path,
                requested_tool=tool_call.name,
                available_tools=sorted(tools),
            )
        return tool

    async def _salvage_interrupted_llm_output(self, run_context: Any, current_span: Any) -> None:
        """Append any partial LLM output to memory when the agent loop is interrupted.

        Called by the turn's cleanup when append_memory never ran
        (GeneratorExit / CancelledError killed the generator before the LLM
        OutputEvent was processed).  The inner LLM span may still have captured
        a partial result via the collector snapshot in Runnable.__call__, so we
        look it up in the trace and append it to memory.

        Only while a model call of this handler has output that is not in memory
        (``turn.needs_salvage`` is True from the call's start until the step has
        dealt with its output, and again if a cut answer is taken back): the span
        looked up is the latest one of this agent in the run. Between two steps
        that is the previous step's, already in memory; before the first step of
        a call it is another call's.

        Two limits, as before: with two calls of one agent in flight in the same
        run the latest span may be the other call's, and an answer that output
        guardrails were still judging is appended as the model gave it.

        To the memory's dump as well: that is what a serializing provider stores
        (not ``span.memory``), so the next turn and the stored trace would
        otherwise miss what the user was shown. A message's dump does not suspend
        (it is plain data), which matters here: this runs while the generator is
        being closed or cancelled.
        """
        llm_path = f"{self._path}.llm"
        for span in reversed(run_context._trace.as_records()):
            if span.path == llm_path:
                if isinstance(span.output, Message):
                    cleaned = span.output.without_empty_text_blocks()
                    if cleaned is not None:
                        current_span.memory.append(cleaned)
                        stored = getattr(current_span, "_memory_dump", None)
                        if isinstance(stored, list):
                            stored.append(await dump(cleaned))
                break

    def _trailing_user_messages(self, memory: list[Message]) -> list[Message]:
        """The human user messages of the current turn.

        Everything after the last assistant/tool message, excluding runtime
        control messages (e.g. background completion notices) so input
        guardrails do not treat them as user content.
        """
        start = len(memory)
        while start and memory[start - 1].role == "user":
            start -= 1
        return [m for m in memory[start:] if not m.is_runtime()]

    async def _run_input_guardrails(self, run_context: Any, current_span: Any) -> AsyncGenerator[BaseEvent, None]:
        """Run input-stage rails on the turn's user messages.

        Yields GuardrailEvents for every triggered rail; applies replace/redact verdicts
        to memory in place; raises GuardrailBlocked on a blocking verdict — after
        appending the user-safe blocked message as the assistant reply, so the
        conversation stays coherent for the next turn.
        """
        runner = self._guardrail_runner
        blocked: tuple[Any, Verdict] | None = None
        all_records: list[Any] = []
        dirty = False
        for msg in self._trailing_user_messages(current_span.memory):
            text = message_text(msg)
            if not text:
                continue
            ctx = GuardrailContext(stage=GuardrailStage.INPUT, agent_path=self._path, payload=msg)
            outcome = await runner.run_stage(GuardrailStage.INPUT, text, ctx)
            all_records.extend(outcome.triggered)
            if outcome.replaced and outcome.text != text:
                replace_message_text(msg, outcome.text)
                dirty = True
            if outcome.verdict is not None and blocked is None:
                blocked = (outcome.rail, outcome.verdict)

        record_guardrails_metadata(current_span, all_records, run_context=run_context)
        for event in build_guardrail_events(all_records, run_context=run_context, span=current_span):
            yield event

        if dirty:
            current_span._memory_dump = await dump(current_span.memory)

        if blocked is not None:
            rail, verdict = blocked
            # retry/escalate have no meaning before the model ran — coerce to block.
            blocked_text = verdict.blocked_message or rail.blocked_message_for(GuardrailStage.INPUT)
            blocked_msg = Message(role="assistant", content=[TextContent(text=blocked_text)])
            await append_memory(current_span, blocked_msg)
            raise GuardrailBlocked(rail.name, "input", reason=verdict.reason, output=blocked_msg)

    async def _screen_model_answer(
        self,
        event: OutputEvent,
        checks: _ModelGuardrails | None,
        turn: _AgentTurn,
        step: int,
        sent: int,
        interrupted: bool,
    ) -> AsyncGenerator[BaseEvent, None]:
        """Emit scrubber tails before checking the answer and committing to a retry."""
        if checks is not None and checks.scrubbers:
            for tail in checks.flush():
                yield tail
        # A leaked call with no arguments never ran. Retry without recording an empty assistant turn.
        if (
            not interrupted
            and event.output.metadata.get("kind") == LEAKED_TOOL_CALL_UNRECOVERED
            and turn.leaked_call_retries < self.max_leaked_tool_call_retries
            and step < self.max_iter - 1
        ):
            turn.leaked_call_retries += 1
            logger.warning(
                "Re-requesting step after a leaked tool call with no arguments",
                agent_path=self._path,
                attempt=turn.leaked_call_retries,
            )
            feedback = (
                "Your previous response ended before the tool call was issued "
                "(the call was emitted as text, without arguments, and nothing ran). "
                "Issue the tool call now as a proper function call."
            )
            await append_memory(turn.span, _notice("leaked_tool_call_retry", feedback))
            turn.needs_salvage = False
            turn.usage = event.usage
            self._record_context_measurement(turn.span, event, sent)
            turn.retry_with_feedback = True
            return

        if checks is None:
            return
        message = event.output
        final = not interrupted and not any(
            isinstance(c, ToolUseContent) and not c.is_server_tool_use for c in message.content
        )
        stages = []
        if checks.check_step and not interrupted:
            stages.append(GuardrailStage.MODEL_STEP)
        if checks.check_output and final:
            stages.append(GuardrailStage.MODEL_OUTPUT)
        replacement = None
        if stages:
            text = message_text(message)
            verdict = rail = stage = None
            for edge in stages:
                ctx = GuardrailContext(stage=edge, agent_path=self._path, payload=message)
                outcome = await self._guardrail_runner.run_stage(edge, text, ctx)
                record_guardrails_metadata(turn.span, outcome.triggered, run_context=turn.run_context)
                for trigger in build_guardrail_events(outcome.triggered, run_context=turn.run_context, span=turn.span):
                    yield trigger
                if outcome.replaced:
                    text = outcome.text
                    replacement = text
                if outcome.verdict is not None and verdict is None:
                    verdict, rail, stage = outcome.verdict, outcome.rail, edge

            if verdict is not None and verdict.action == "retry":
                # Re-asking on a tool call would leave its arguments in history without results.
                if final and turn.guardrail_retries < self.max_guardrail_retries and step < self.max_iter - 1:
                    turn.guardrail_retries += 1
                    await append_memory(turn.span, message)
                    turn.needs_salvage = False
                    turn.usage = event.usage
                    self._record_context_measurement(turn.span, event, sent + 1)
                    feedback = (
                        verdict.feedback
                        or f"Your response was rejected by guardrail '{rail.name}'. Rewrite it to comply."
                    )
                    await append_memory(turn.span, _notice("guardrail_retry", feedback))
                    turn.retry_with_feedback = True
                    return
                verdict = Verdict.block(
                    verdict.reason, blocked_message=verdict.blocked_message or rail.blocked_message_for(stage)
                )
            if verdict is not None and verdict.action in ("block", "escalate"):
                # No human gate at the output edge. Only the safe reply enters history.
                blocked_text = verdict.blocked_message or rail.blocked_message_for(stage)
                blocked = Message(role="assistant", content=[TextContent(text=blocked_text)])
                await append_memory(turn.span, blocked)
                turn.needs_salvage = False
                raise GuardrailBlocked(rail.name, stage.value, reason=verdict.reason, output=blocked)
        if not final and checks.scrubbers is not None:
            # Tool-calling and interrupted replies skip the output verdict. Scrub their joined text too.
            raw = replacement if replacement is not None else message_text(message)
            skipped = (GuardrailStage.MODEL_OUTPUT,) if stages else _OUTPUT_STAGES
            safe = checks.runner.scrub_text(raw, *skipped)
            if safe != raw:
                replacement = safe
        if replacement is not None:
            replace_message_text(message, replacement)

        # Thinking is outside the visible text checked above. Its original dump may already be cached.
        if checks.check_output or checks.check_step:
            for block in message.content:
                if isinstance(block, ThinkingContent) and block.thinking:
                    block.thinking = checks.runner.scrub_text(block.thinking, *_OUTPUT_STAGES)
            invalidate_message_dump_caches(message)

        if checks.buffer:
            checks.prepare_replay(replacement)

    def _validate_model_answer(self, event: OutputEvent, turn: _AgentTurn, step: int) -> Message | None:
        """Replace the event output on success, or return correction feedback for the next step."""
        # A token limit reached before any text gets a larger budget without spending a correction round.
        if _empty_at_limit(event.output) and not any(
            isinstance(c, ToolUseContent) and not c.is_server_tool_use for c in event.output.content
        ):
            return None
        error = None
        context = self.output_model_context
        for block in event.output.content:
            if isinstance(block, TextContent):
                try:
                    output = coerce_to_dict(block.text)
                    event.output = self.output_model.model_validate(output, context=context)
                    break
                except (json.JSONDecodeError, ValueError, ValidationError) as exc:
                    error = str(exc)
                    logger.warning(f"Output validation failed: {error}")
        else:
            if error is None and event.status.code == "success":
                # A rejected tool-only reply must not become a pending call on retry or resume.
                if turn.stored and resume.pending_calls(turn.span.memory):
                    pop_memory(turn.span)
                error = "The model returned no text. Return JSON matching the requested schema."
        if not error:
            return None
        if step >= self.max_iter - 1:
            raise RuntimeError(f"Output model validation failed after {self.max_iter} attempts: {error}")
        return _notice("output_validation", f"Your output failed validation:\n{error}\n\nTry again.")

    async def _open_model_stream(
        self,
        turn: _AgentTurn,
        tools: list[Tool],
        deferred_tools: list[str] | None,
        kwargs: dict,
        send_name: str | None,
        cut: asyncio.Event | None,
    ) -> tuple[AsyncGenerator | _CuttableModelEvents, _ModelGuardrails | None, int]:
        """Prepare one request and its output checks. The caller owns the stream until it closes."""
        if self.memory_compaction is not None and turn.usage is not None:
            await self._compact_step_memory(turn, send_name)

        runner = self._guardrail_runner
        checks = _ModelGuardrails(runner) if runner is not None else None
        # Measure the compacted history. Attachment limits apply only to the outgoing request.
        messages = turn.span.memory
        sent = len(messages)
        if self.attachment_limit is not None:
            messages = await apply_attachment_limit(
                messages,
                limit=self.attachment_limit,
                store=self._offload_store,
                spills=self._attachment_spills,
            )
        stream = self._llm._stream(
            model=turn.llm_model,
            messages=messages,
            system_prompt=turn.model_system_prompt(),
            tools=tools,
            output_model=self.output_model,
            **({"deferred_tools": deferred_tools} if deferred_tools else {}),
            **({**kwargs, "max_tokens": turn.retry_tokens} if turn.retry_tokens else kwargs),
        )
        events = _CuttableModelEvents(stream, cut) if cut is not None else stream
        turn.needs_salvage = True
        return events, checks, sent

    @staticmethod
    def _model_interrupted(event: OutputEvent) -> bool:
        """Reject failed or malformed completions before forwarding any held deltas."""
        if event.error is not None:
            raise RuntimeError(event.error)
        interrupted = event.status.code == "cancelled" and event.status.reason == "interrupted"
        if event.output is None and interrupted:
            raise InterruptError(event.call_id, output=None)
        assert isinstance(event.output, Message), f"Expected event.output to be a Message, got {type(event.output)}"
        return interrupted

    async def _finish_model_answer(
        self, event: OutputEvent, turn: _AgentTurn, step: int, sent: int, interrupted: bool
    ) -> None:
        """Store the model reply before structured validation changes the caller's output."""
        turn.output, turn.stored = event.output, await append_memory(turn.span, event.output)
        turn.needs_salvage = False
        turn.usage = event.usage
        self._record_context_measurement(turn.span, event, sent + 1)
        if self.output_model is not None:
            feedback = self._validate_model_answer(event, turn, step)
            if feedback is not None:
                await append_memory(turn.span, feedback)
                turn.retry_with_feedback = True
                return
        if interrupted:
            raise InterruptError(event.call_id, output=event.output)

    def _model_outcome(
        self, turn: _AgentTurn, deferred_tools: list[str] | None, kwargs: dict[str, Any]
    ) -> list[ToolUseContent] | Literal["feedback", "retry", "finish", "answer"]:
        """Decide the next action after closing the model stream.

        Return the calls themselves for a new batch. Feedback spends a step, while a token retry does not.
        A validated output finishes immediately. Ordinary answers still pass through steering and delivery.
        """
        if turn.retry_with_feedback:
            turn.retry_with_feedback = False
            return "feedback"

        # Empty replies are omitted. The last message in memory can belong to a previous step.
        if turn.stored:
            reply = turn.span.memory[-1]
            calls = [c for c in reply.content if isinstance(c, ToolUseContent) and not c.is_server_tool_use]
            if len(calls) > 1:
                calls = call_ids.index_repeated(calls)
            if deferred_tools and (found := _native_search_finds(reply)):
                search._record_tool_search(turn.span, "native", found)
        else:
            calls = None
        if calls or not _empty_at_limit(turn.output):
            if self.output_model is not None:
                return "finish"
            return calls or "answer"

        # A reasoning model can spend its entire budget thinking. Remove the empty reply even on exhaustion.
        if turn.stored:
            pop_memory(turn.span)
        budget = kwargs.get("max_tokens") or self.max_tokens
        retry = min(budget * _MAX_TOKENS_RETRY_FACTOR, _MAX_TOKENS_RETRY_CAP) if budget else None
        if turn.retry_tokens is not None or not retry or retry <= budget:
            raise ModelOutputTruncated(turn.retry_tokens or budget)
        turn.retry_tokens = retry
        turn.span.metadata["max_tokens_retry"] = {"from": budget, "to": retry}
        logger.warning(
            "Final answer hit max_tokens with no text; retrying with a larger budget.",
            path=self._path,
            max_tokens=budget,
            retry_max_tokens=retry,
        )
        return "retry"

    async def _max_iter_answer(self, current_span: Any, send_name: str | None, sent_before: int) -> OutputEvent | None:
        """Apply the exhausted budget once. A user message in memory lets the model answer without tools."""
        policy = self.on_max_iter
        behavior = policy if isinstance(policy, str) else "custom"
        current_span.metadata["max_iter_reached"] = {"max_iter": self.max_iter, "behavior": behavior}
        logger.warning("Agent reached max_iter.", path=self._path, max_iter=self.max_iter, behavior=behavior)
        if policy == "error":
            raise MaxIterExceeded(self.max_iter)
        if policy in ("stop", "final_answer"):
            stop = policy == "stop"
            template = DEFAULT_MAX_ITER_STOP_MESSAGE if stop else DEFAULT_MAX_ITER_NOTICE
            content = [TextContent(text=template.format(max_iter=self.max_iter))]
            metadata, reason = {}, None
        else:
            context = MaxIterContext(max_iter=self.max_iter, memory=tuple(current_span.memory), agent_path=self._path)
            result = policy(context)
            if inspect.isawaitable(result):
                result = await result
            if result is None:
                return None
            message = Message.validate(result)
            if message.role not in ("user", "assistant"):
                raise ValueError(f"on_max_iter hook must return a user or assistant Message, got role={message.role!r}")
            stop = message.role == "assistant"
            content, metadata, reason = message.content, message.metadata, message.stop_reason

        reply = Message(
            role="assistant" if stop else "user",
            content=content,
            stop_reason=reason or ("max_iter" if stop else None),
            metadata={**metadata, "source": "runtime", "kind": "max_iter_stop" if stop else "max_iter_notice"},
        )
        await append_memory(current_span, reply)
        if not stop:
            return None
        if send_name is not None:
            reply = await replies.deliver_reply(self, current_span, send_name, reply, sent_before)
        return self._synthetic_event("max_iter", RunStatus(code="success", reason="max_iter"), output=reply)

    async def _prepare_turn(
        self, run_context: Any, current_span: Any, kwargs: dict[str, Any]
    ) -> tuple[_AgentTurn, dict[str, Any] | None, BuiltinTools | None, int]:
        """Resolve the request and snapshot the complete history before input guardrails can pause the turn."""
        if _PREPARING and run_context.parent_id:
            predecessor = _PREPARING.get((run_context.parent_id, self._path))
            if predecessor is not None and predecessor.nothing and not predecessor.record.done():
                # This turn may pause again before it can prepare a handoff for the next one.
                hold_worker(run_context, self._path, predecessor.record)

        model = kwargs.pop("model", self.model)
        llm_model = model
        if MESSAGE_MODEL_ENTRY in kwargs:
            llm_model = scheduler.resolve_message_model_entry(self, model, kwargs.pop(MESSAGE_MODEL_ENTRY))
            model = str(llm_model)  # Tool and context-window selection use the concrete name.

        system_prompt = kwargs.pop("system_prompt", None)
        if not system_prompt:
            system_prompt = await self._resolve_system_prompt()
        delivering = self.delivery == "tool" and self._uses_tool_delivery(current_span, kwargs)

        can_reuse_dump = await self._resolve_turn_memory(run_context, current_span)
        # Check the resolved history even if a resolve_memory override returns nothing (#386).
        paused_calls = await resume.paused_calls(self, run_context, current_span)
        # The model and stored history must see the same completions and section updates.
        self._apply_background_limits(run_context)
        self._inject_background_completions(current_span)
        _inject_voice_notice(run_context, current_span)
        sections = None
        if isinstance(system_prompt, dict):
            system_prompt, sections = await prepare_sections(
                system_prompt, self._path, current_span, run_context, resume.pending_calls
            )
        # A voice turn keeps its per-turn facts after the static prefix (sections rendered first).
        if CURRENT_VOICE_SESSION.get() is not None:
            system_prompt = self._voice_system_prompt(system_prompt)
        builtins = None
        if paused_calls is not None:
            builtins = BuiltinTools(delivering, *resume.tool_names(paused_calls))
        elif delivering:
            builtins = BuiltinTools(True, _NO_KEPT_NAMES, catalog._NO_NAMES)
        sent_before = 0
        if delivering or "end_turn" in current_span.metadata:
            sent_before = self._restore_delivery(current_span, delivering)

        await snapshot_memory(current_span, can_reuse_dump)
        # Remove these so the llm runnable doesn't try to use/validate them again
        kwargs.pop("prompt", None)
        kwargs.pop("messages", None)

        turn = _AgentTurn(run_context, current_span, model, llm_model, system_prompt, sections)
        return turn, paused_calls, builtins, sent_before

    async def handler(self, **kwargs: Any) -> AsyncGenerator[Any, None]:
        """Execute the autonomous agent loop."""
        run_context = get_run_context()
        assert run_context is not None, "Run context is not initialized"
        current_span = run_context.current_span()
        turn, paused_calls, builtins, sent_before = await self._prepare_turn(run_context, current_span, kwargs)
        delivering = builtins is not None and builtins.delivering

        # Input guardrails run blocking, before the first LLM call — a blocked input
        # spends zero tokens and executes zero tools.
        if self._guardrail_runner is not None and self._guardrail_runner.has_stage(GuardrailStage.INPUT):
            async for guardrail_event in self._run_input_guardrails(run_context, current_span):
                yield guardrail_event

        schemaless: Mapping[str, Tool] | None = None
        denials = _Denials()

        steering = self._steers(run_context, current_span)
        builtins = self._turn_tools(turn, builtins)
        denial_check = self._denial_threshold()
        stores_first = _stores_before_acting(run_context)
        peers = builtins is not None and builtins.peer is not None
        turn.policy = run_context._tool_policy
        # Set by ChatSession when a 'now' message arrives: cut the model's answer or the
        # interruptible tools in flight, then steer the message in (see stream_batch).
        cut = run_context._cut if steering and current_span.parent_call_id is None else None

        # Denial limits withhold tools across retries until a batch completes or the user intervenes.
        withhold_tools = False
        i = 0
        max_iter_handled = False  # Once per request, including across retries.
        # Own the active nested iterator explicitly: closing this handler while
        # it is suspended at a yield must finish child cleanup before returning.
        active_events: AsyncGenerator | _CuttableModelEvents | None = None
        command: CommandRun | None = None
        try:
            if current_span.memory and current_span.memory[-1].role == "assistant":
                # Only a continuation can start with the call of a waiting command.
                turn.reopened = reopen_command(current_span)
            while True:
                commands, llm_tools, deferred_tools, unloaded = await turn.select_tools(
                    self, i, withhold_tools, paused_calls, builtins
                )
                if i == 0 and run_context.parent_id and current_span.parent_call_id is None:
                    # Dispatch takes ownership. Any later pause belongs to this turn's own calls.
                    run_context.__dict__.pop("_pending_batch", None)
                send_name, providers = turn.send_name, turn.providers
                if i >= self.max_iter and not max_iter_handled:
                    max_iter_handled = True
                    answer = await self._max_iter_answer(current_span, send_name, sent_before)
                    if answer is not None:
                        yield answer
                        break
                step = _StepTools(self, turn.tools, builtins)
                if commands or turn.reopened is not None:
                    command = turn.start_command(commands, paused_calls, delivering)
                if command is not None:
                    active_events = await command.open(self._path, run_context)
                    task = asyncio.current_task()
                    tool_calls = ()
                elif tool_calls := resume.pending_calls(current_span.memory):
                    outcome = "batch"
                    tool_calls, refusals = await turn.resume_batch(self, step, paused_calls, tool_calls, denials)
                    for refused, event in refusals:
                        for check in await process_tool_event(self, event, refused, turn, step, denials, schemaless):
                            yield check
                        yield event
                else:
                    active_events, checks, sent = await self._open_model_stream(
                        turn, llm_tools, deferred_tools, kwargs, send_name, cut
                    )
                    async for event in active_events:
                        if isinstance(event, OutputEvent):
                            interrupted = self._model_interrupted(event)
                            if checks is not None or event.output.metadata.get("kind") == LEAKED_TOOL_CALL_UNRECOVERED:
                                decisions = self._screen_model_answer(event, checks, turn, i, sent, interrupted)
                                async with contextlib.aclosing(decisions):
                                    async for decision in decisions:
                                        yield decision
                            if not turn.retry_with_feedback:
                                await self._finish_model_answer(event, turn, i, sent, interrupted)
                            if checks is not None and checks.buffer:
                                if not turn.retry_with_feedback:
                                    for delta in checks.buffer:
                                        yield delta
                                checks.buffer.clear()
                            if turn.retry_with_feedback:
                                break
                        elif checks is not None and isinstance(event, DeltaEvent):
                            for delta in checks.accept(event):
                                yield delta
                            continue
                        yield event

                    await active_events.aclose()
                    if cut is not None and active_events.was_cut:
                        outcome = "cut"
                        llm_call_id = active_events.call_id
                        active_events = None
                        turn.cut_record = await _record_cut_answer(turn, llm_call_id, checks)
                    else:
                        active_events = None
                        outcome = self._model_outcome(turn, deferred_tools, kwargs)
                        if isinstance(outcome, list):
                            tool_calls, outcome = outcome, "batch"
                            if unloaded is not None or stores_first or peers:
                                schemaless = await self._prepare_model_batch(
                                    turn, step.by_name, tool_calls, unloaded, stores_first, peers
                                )
                        elif outcome == "finish":
                            break
                        elif outcome in ("feedback", "retry"):
                            if outcome == "feedback":
                                i += 1
                            continue

                if command is not None or tool_calls:
                    if command is None:
                        active_events = await self._open_tool_batch(step, tool_calls, providers, cut, turn)
                    pending_stop = None
                    async for item in active_events:
                        if command is None:
                            tool_call, event = item
                        else:
                            # A command forwards raw chunks. Its child may swallow cancellation while tracing.
                            if task is not None and task.cancelling():
                                raise asyncio.CancelledError
                            tool_call, event = None, item
                            if event.type == "DELTA":
                                yield event
                                continue
                            if event.type == "START":
                                command.bind(event, run_context, step, providers)
                        if isinstance(event, OutputEvent):
                            for check in await process_tool_event(
                                self, event, tool_call, turn, step, denials, schemaless, command
                            ):
                                yield check
                            stop = command is not None and command.reply_or_stop(
                                self, current_span, run_context.id, event
                            )
                            yield event
                            if command is None:
                                stop = event.status.code == "cancelled" and event.status.reason in call_ids.BATCH_STOPS
                            if stop:
                                drain = command is None or command.resumed
                                pending_stop = _select_batch_stop(pending_stop, event, drain=drain)
                            continue
                        if event.type in _CARD_TYPES:
                            turn.record_card(self, step, tool_calls, tool_call, event, command)
                        yield event
                    if pending_stop is not None:
                        streak = denials if command is None else None
                        await self._raise_batch_stop(pending_stop, run_context, streak)
                    active_events = None
                    if command is not None:
                        if command.output is not None:
                            yield command.output
                        return
                    turn.pause = None

                if outcome == "batch":
                    i += 1
                    withhold_tools = denials.consecutive >= denial_check and await self._check_denials(turn, denials)

                # A cut repeats the unfinished step. A runtime message after an answer spends one.
                if steering:
                    async for steer_event in self._steer(turn, outcome, cut):
                        yield steer_event
                    if turn.steered == "user":
                        i, max_iter_handled, withhold_tools = 0, False, False
                    if outcome == "cut":
                        continue
                    if outcome == "answer" and turn.steered is not None:
                        if turn.steered == "runtime":
                            i += 1
                        continue

                if outcome == "answer":
                    if delivering or run_context._silence_token is not None:
                        delivered = await replies.deliver_final(
                            self, turn, send_name, builtins is not None and builtins.send_offered, sent_before
                        )
                        if delivered is not None:
                            yield delivered
                    break
                if delivering:
                    delivered = replies.end_turn(self, current_span, sent_before, turn.steered is not None)
                    if delivered is not None:
                        yield delivered
                        break
        except BaseException as error:
            turn.abandon(self, error, command)
            raise
        finally:
            if active_events is not None or turn.needs_salvage:
                await turn.close(self, active_events)
        if self.memory_compaction is not None and self.memory_compaction_prepare_ratio is not None:
            self._prepare_for_next_turn(current_span, run_context, turn.prepared)


# Keep the original function so a later class patch is recognized as an override.
_AGENT_RESOLVE_MEMORY = Agent.resolve_memory
