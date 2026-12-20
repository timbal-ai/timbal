"""Build a tool catalog for one agent step.

Resolve providers before applying policy. Built-in names last for the turn, while each
step gets a fresh index after tool search. The index captures result handling before
the model runs. Dispatch still checks the final target after the tool hook.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import structlog

from ..state import _VOLATILE_PROVIDER_PREFIX, background, get_run_context
from .delivery import SEND_MESSAGE_NAME, send_message_tool, with_delivery_note
from .peers import _SEND_TO_AGENT_FALLBACKS, SEND_TO_AGENT_NAME
from .runnable import Runnable
from .tool import Tool
from .tool_calls import StepProviders
from .tool_result_offload import ToolResultLimit
from .tool_set import ToolSet
from .voice_context import CURRENT_VOICE_SESSION, raw_outcome_schema

if TYPE_CHECKING:
    from .agent import Agent, _AgentTurn

logger = structlog.get_logger("timbal.core.agent")

# Agent-provided tools that only read (their constructors do not take ``read_only``).
_READ_ONLY_BUILTINS = frozenset(
    {"read_skill", "read_offloaded", "get_background_task", "list_background_tasks", "read_background_transcript"}
)

MARK_SALIENT_NAME = "mark_salient"
# Used when one of the agent's tools already has the name (an MCP server's own ``mark_salient``).
_MARK_SALIENT_FALLBACKS = ("mark_memorable",)
_FIRST_NUMBERED = 2
_UNSET_POLICY: Any = object()
_NO_NAMES: frozenset[str] = frozenset()
# A step with no tool set's tools: no providers (read-only, shared).
_NO_PROVIDERS: Mapping[int, str] = MappingProxyType({})
# Separate the provider digest from the catalog layout when otherwise identical sets share a step.
_LAYOUT = "~"


def _alike(binding: Any) -> bool:
    """Whether the recorded binding also depends on the layout of a tool set."""
    return isinstance(binding, str) and _LAYOUT in binding


def _provider_key(tool_set: ToolSet) -> str:
    """Canonical provider digest for the set's current configuration."""
    return _provider_keys(tool_set)[0]


def _ordered_provider_fields(value: Any) -> Any:
    """Sort custom identities that mix JSON key types, keeping every key and every list position."""
    if isinstance(value, dict):
        keys = sorted(value, key=lambda key: (str(key), type(key).__name__))
        return {key: _ordered_provider_fields(value[key]) for key in keys}
    if isinstance(value, (tuple, list)):
        return [_ordered_provider_fields(item) for item in value]
    return value


def _provider_keys(tool_set: ToolSet) -> tuple[str, str, bool]:
    """Current digest, legacy digest, and whether a legacy match requires explicit approval."""
    identity = tool_set._provider_identity()
    previous = tool_set._previous_provider_identity()
    recorded = json.dumps(identity if previous is None else previous, default=str, separators=(",", ":"))
    canonical = json.dumps(_ordered_provider_fields(identity), default=str, separators=(",", ":"))
    key = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    old_key = key if canonical == recorded else hashlib.sha256(recorded.encode()).hexdigest()[:16]
    # Sorting fields preserves identity. An older identity that omitted information needs a fresh decision.
    return key, old_key, previous is not None and key != old_key


async def _resolve_tool_set(tool_set: ToolSet) -> tuple[list[Runnable], tuple[str, str, bool]]:
    """Capture the configuration that produced this catalog, including changes on a reused instance."""
    # Explicit identities describe the resolved provider. A first listing can prepare its credentials.
    if type(tool_set)._provider_identity is not ToolSet._provider_identity:
        return await tool_set.resolve(), _provider_keys(tool_set)
    keys = _provider_keys(tool_set)
    tools = await tool_set.resolve()
    # Some sets keep counters or other runtime state in public fields as they resolve.
    # Keep their single-call replay stable. Only a stable provider can receive a default session grant.
    before_key = keys[0]
    after_key = _provider_key(tool_set)
    if before_key != after_key:
        # Continue the same pause only while the next resolution starts where the previous one ended.
        # Store digests outside the model fields so neither credentials nor runtime state enter a dump.
        last_end, replay_key = tool_set.__dict__.get("_volatile_replay", (None, None))
        if last_end != before_key:
            replay_key = before_key
        tool_set.__dict__["_volatile_replay"] = (after_key, replay_key)
        key = f"{_VOLATILE_PROVIDER_PREFIX}{replay_key}"
        return tools, (key, key, False)
    return tools, keys


def _register_tool(tool: Tool, tools: list[Tool], names: set[str], commands: dict[str, Tool]) -> bool:
    """Keep the first tool with each name and index both spellings of its command."""
    name = tool.name
    if name in names:
        logger.warning(f"Tool with name '{name}' already exists. You can only add a tool once.")
        return False
    tools.append(tool)
    names.add(name)
    if command := tool.command:
        commands[command] = tool
        stripped = command.strip("/")
        if stripped:
            commands[stripped] = tool
    return True


def _tell_alike_sets_apart(sets: list[tuple[str, list[str], list[int]]], providers: dict[int, str]) -> None:
    """Keep legacy positions for distinct catalogs. Identical catalogs need explicit names."""
    groups = {}
    for key, offered, kept in sets:
        groups.setdefault(key, []).append((offered, kept))
    for key, group in groups.items():
        if len(group) < 2:
            continue
        seen = set()
        for place, (offered, kept) in enumerate(group, 1):
            names = tuple(sorted(offered))
            if names and names in seen:
                raise ValueError("Indistinguishable tool sets offer the same tools. Give each set a distinct name.")
            seen.add(names)
            layout = hashlib.sha256(json.dumps(names).encode()).hexdigest()[:8]
            for tool_id in kept:
                providers[tool_id] = f"{key}#{place}{_LAYOUT}{layout}"


async def resolve_catalog(
    agent: Agent, tool_policy: Any, withhold_tools: bool = False
) -> tuple[list[Tool], dict[str, Tool], set[str], Mapping[int, str]]:
    """Return callable tools, commands, all registered names and provider bindings by object identity.

    Resolve each source once. Names and bindings survive policy filtering so a hidden name cannot
    be reassigned to a built-in or change the target of an approved call.
    """
    tools: list[Tool] = []
    names: set[str] = set()
    commands: dict[str, Tool] = {}
    # Kept here, per step, not on the tool: one tool object may come from two sets, or serve two agents.
    tool_providers: StepProviders | None = None

    # Each set: its provider key, the names of the tools it offered, and the ids of those the agent kept.
    sets: list[tuple[str, list[str], list[int]]] = []
    for t in agent.tools:
        # Register ordinary tools inline. A preceding set can already own this name.
        if type(t) is Tool and not t.command and (name := t.name) not in names:
            tools.append(t)
            names.add(name)
        elif type(t) is not Tool and isinstance(t, ToolSet):
            # The provider must identify this set when a pause resumes in another process.
            resolved, (key, legacy_key, needs_approval) = await _resolve_tool_set(t)
            if tool_providers is None:
                tool_providers = StepProviders()
            tool_providers.remember(key, legacy_key, needs_approval)
            offered, kept = [], []
            for tool in resolved:
                tool.nest(agent._path)
                agent._wire_tool_guardrails(tool)
                offered.append(tool.name)
                if _register_tool(tool, tools, names, commands):
                    tool_providers[id(tool)] = key
                    kept.append(id(tool))
            sets.append((key, offered, kept))
        else:
            _register_tool(t, tools, names, commands)
    if len(sets) > 1 and len({key for key, _, _ in sets}) < len(sets):
        assert tool_providers is not None
        _tell_alike_sets_apart(sets, tool_providers)

    if agent._read_offloaded is not None:
        _register_tool(agent._read_offloaded, tools, names, commands)

    store = background.current_background_store()
    if store is not None and len(store) > 0:
        descriptions = {
            "get_background_task": background.GET_BACKGROUND_TASK_DESCRIPTION,
            "list_background_tasks": background.LIST_BACKGROUND_TASKS_DESCRIPTION,
            "cancel_background_task": background.CANCEL_BACKGROUND_TASK_DESCRIPTION,
        }
        if store.has_steerable:
            descriptions["message_background_task"] = background.MESSAGE_BACKGROUND_TASK_DESCRIPTION
        if agent.background_transcript_tool:
            descriptions["read_background_transcript"] = background.READ_BACKGROUND_TRANSCRIPT_DESCRIPTION
        for name, description in descriptions.items():
            bg_tool = Tool(name=name, description=description, handler=getattr(agent, name))
            bg_tool.nest(agent._path)
            bg_tool._builtin = name
            _register_tool(bg_tool, tools, names, commands)

    session = CURRENT_VOICE_SESSION.get()
    run_context = get_run_context()
    # Bridge-only calls need no reporting tool. Resolve before policy just like other built-ins.
    call = run_context.call_control if run_context is not None else None
    if (call is not None and raw_outcome_schema(call)) or (
        session is not None and getattr(session, "call_control", None) is not None
    ):
        from ..voice.call import REPORT_CALL_OUTCOME, current_call_control

        if REPORT_CALL_OUTCOME not in names and (control := current_call_control(agent)) is not None:
            if (report := control.report_tool()) is not None:
                report.nest(agent._path)
                _register_tool(report, tools, names, commands)

    if tool_policy is _UNSET_POLICY:
        tool_policy = run_context._tool_policy if run_context is not None else None
    if tool_policy is not None:
        catalog_size = len(tools)
        tools = [tool for tool in tools if agent._tool_allowed(tool, tool_policy)]
        if commands and len(tools) != catalog_size:
            # Filter the original alias winners by identity. Scanning the list per alias is quadratic
            # and an equal but denied tool must never inherit another tool's permission.
            allowed_ids = {id(tool) for tool in tools}
            commands = {key: tool for key, tool in commands.items() if id(tool) in allowed_ids}
        agent._record_allowed_tools(tools, tool_policy)

    # Voice sees policy-filtered tools even when denials withhold them from the model.
    if session is not None and getattr(session, "agent", None) is agent:
        session._tool_interruption_modes = {
            tool.name: mode for tool in tools if (mode := getattr(tool, "interruption_mode", "allow")) != "allow"
        }
        session._resolved_tool_names = frozenset(tool.name for tool in tools)
    if withhold_tools:
        tools, commands = [], {}
    return tools, commands, names, _NO_PROVIDERS if tool_providers is None else tool_providers


def _unused_name(base: str, fallbacks: tuple[str, ...], taken: set[str]) -> str:
    """A name no tool of the agent has: ``base``, else the first free one of ``fallbacks``, else ``base``
    with the lowest free number (``call_tool_2``, ``search_tools_2``, ...).

    The fallbacks are a short list, and an agent's own tools can take every one of them (an MCP server
    that ships ``call_tool`` and its variants): running out must not stop the turn before the model runs.
    """
    for name in (base, *fallbacks):
        if name not in taken:
            return name
    number = _FIRST_NUMBERED
    while f"{base}_{number}" in taken:
        number += 1
    return f"{base}_{number}"


@dataclass(slots=True)
class BuiltinTools:
    """A turn's built-ins keep their names even when a tool set changes its catalog between steps."""

    delivering: bool
    kept: Mapping[str, str]
    reserved: set[str] | frozenset[str]
    peer: Any = None
    offer_salience: bool = False
    warned: set[str] = field(default_factory=set)
    send_name: str | None = None
    peer_name: str | None = None
    salience_name: str | None = None
    send_offered: bool = False

    def offer(
        self,
        agent: Agent,
        turn: _AgentTurn,
        tools: list[Tool],
        names: set[str],
        policy: Any,
        offered: bool,
    ) -> list[Tool]:
        """Choose each name once from the complete catalog, including tools hidden by policy."""
        kept = self.kept
        peer = self.peer
        if offered and peer is not None and peer.current:
            if self.peer_name is None:
                self.peer_name = kept.get(SEND_TO_AGENT_NAME) or _unused_name(
                    SEND_TO_AGENT_NAME, _SEND_TO_AGENT_FALLBACKS, names
                )
            # Reserve the route even if this turn's policy disallows sending to it.
            tools = self._reserve(agent._path, tools, names, self.peer_name, "send to agents")
            send = peer.tool(agent, self.peer_name)
            if policy is None or agent._tool_allowed(send, policy):
                tools = [*tools, send]
                if policy is not None:
                    agent._record_allowed_tools(tools, policy)

        if self.delivering:
            # The prompt names the delivery tool even when the first step cannot offer it.
            self.send_offered = offered
            if self.send_name is None:
                self.send_name = kept.get(SEND_MESSAGE_NAME) or agent._send_tool_name(names)
                turn.system_prompt = with_delivery_note(turn.system_prompt, self.send_name)
            if offered:
                tools = self._reserve(agent._path, tools, names, self.send_name, "delivery tool")
                tools = [*tools, send_message_tool(agent, self.send_name)]

        if offered and self.offer_salience:
            if self.salience_name is None:
                self.salience_name = kept.get(MARK_SALIENT_NAME) or _unused_name(
                    MARK_SALIENT_NAME, _MARK_SALIENT_FALLBACKS, names
                )
            tools = self._reserve(agent._path, tools, names, self.salience_name, "salience tool")
            tools = [*tools, agent._mark_salient_tool(self.salience_name)]

        if self.reserved:
            tools = self._reserve_search_names(agent._path, tools)
        return tools

    def _reserve(self, path: str, tools: list[Tool], names: set[str], name: str, kind: str) -> list[Tool]:
        """A tool set can take a built-in name mid-turn or after a pause. Keep the binding and warn once."""
        if name not in names:
            return tools
        if name not in self.warned:
            logger.warning(f"A tool took the name of the {kind} mid-turn; it is not offered.", path=path, tool=name)
            self.warned.add(name)
        return [tool for tool in tools if tool.name != name]

    def _reserve_search_names(self, path: str, tools: list[Tool]) -> list[Tool]:
        """Keep the original search and dispatcher names even on a step that offers neither."""
        names = self.reserved.intersection(tool.name for tool in tools)
        if not names:
            return tools
        new = names - self.warned
        if new:
            logger.warning(
                "A tool has the name of one of the agent's own for this turn; it is not offered.",
                path=path,
                tools=sorted(new),
            )
            self.warned.update(new)
        return [tool for tool in tools if tool.name not in names]


_DEFAULT_GUARDRAIL_RESOLVER = Runnable._resolve_guardrail_runner


class StepTools:
    """Index the executable catalog and snapshot its result settings before the model runs.

    Rebuild on every step, after policy filtering and built-in name selection. A dynamic catalog can
    replace a tool without changing its name.
    """

    __slots__ = ("by_name", "limits", "neutral_tools", "pinned", "runners", "send_name")

    def __init__(self, agent: Agent, tools: list[Tool], builtins: BuiltinTools | None) -> None:
        # A delivery, salience mark or peer send leaves the denial streak and window alone.
        self.send_name = builtins.send_name if builtins is not None else None
        self.neutral_tools = (self.send_name, builtins.salience_name, builtins.peer_name) if builtins else ()
        pinned: set[str] | None = None
        self.by_name: dict[str, Tool] = {}
        self.limits: dict[str, ToolResultLimit] = {}
        self.runners: dict[str, Any] = {}
        default_limit, agent_runner = agent.tool_result_limit, agent._guardrail_runner
        default_resolver = agent_runner is None and Tool._resolve_guardrail_runner is _DEFAULT_GUARDRAIL_RESOLVER
        for tool in tools:
            name = tool.name
            self.by_name[name] = tool
            if type(tool) is Tool:
                pin, limit = tool.pin_result, tool.result_limit
                # A shared tool can carry an injected runner even if this agent has none.
                if (
                    tool.guardrails is None
                    and default_resolver
                    and tool._agent_guardrails is None
                    and "_resolve_guardrail_runner" not in tool.__dict__
                ):
                    if not pin and limit == "inherit" and default_limit is None:
                        continue
                    skip_runner = True
                else:
                    skip_runner = tool._guardrails_exempt
            else:
                pin = getattr(tool, "pin_result", False)
                limit = getattr(tool, "result_limit", "inherit")
                skip_runner = getattr(tool, "_guardrails_exempt", False)
            if pin:
                if pinned is None:
                    pinned = set()
                pinned.add(name)
            if limit == "inherit":
                limit = default_limit
            elif isinstance(limit, int):
                # A ToolSet can still return the integer shorthand.
                limit = ToolResultLimit(threshold=limit)
            if limit is not None:
                self.limits[name] = limit
            if not skip_runner:
                runner = tool._resolve_guardrail_runner(agent_runner)
                if runner is not None:
                    self.runners[name] = runner
        self.pinned = pinned or _NO_NAMES
