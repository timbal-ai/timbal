"""Deferred tool discovery and dispatch for one step.

Native search leaves discovery to the provider. Client search remembers the order in which
tools were loaded for the agent path. Dispatch returns schemas in the search result and
keeps the offered tools stable. All three use the current step's policy-filtered catalog.
"""

import contextlib
import json
import re
from collections.abc import Collection, Mapping
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from ..state import get_run_context
from ..types.content import CustomContent, TextContent, ToolResultContent, ToolUseContent
from ..types.message import Message
from .tool import Tool
from .tool_calls import IndexedCall
from .tool_catalog import _FIRST_NUMBERED, _READ_ONLY_BUILTINS, _unused_name
from .tool_set import ToolSet

if TYPE_CHECKING:
    from .agent import Agent


SEARCH_TOOLS_NAME = "search_tools"
# Used when an agent tool already has the name (e.g. an unprefixed MCP server's own search_tools).
_SEARCH_TOOLS_FALLBACKS = ("find_tools", "load_tools", "search_deferred_tools")
CALL_TOOL_NAME = "call_tool"
_CALL_TOOL_FALLBACKS = ("call_found_tool", "call_deferred_tool")


def is_dispatcher(tools: Any, name: Any) -> bool:
    """Whether ``name`` is the ``call_tool`` dispatcher among ``tools`` (one model call's), not a tool of the
    agent's own that took one of its names: the check :meth:`Agent._dispatched` makes, for code that sees the
    call but not the step."""
    return any(isinstance(tool, _CallTool) and tool.name == name for tool in tools or ())


def is_call_tool_name(name: Any) -> bool:
    """Whether ``name`` can be the ``call_tool`` dispatcher's: its usual name, a fallback, or a numbered one.

    Exactly the names :func:`_unused_name` can give it, no wider (``call_tool_2`` and up, as it writes
    them: not ``call_tool_1``, ``call_tool_02``). By name alone, so a first test only: an agent's own
    tool can carry any of these names when the dispatcher has another, and whoever has the tools
    (``Agent._dispatched``) still checks the one called is the dispatcher.
    """
    return _matches_name(name, CALL_TOOL_NAME, _CALL_TOOL_FALLBACKS)


def _is_search_tools_name(name: Any) -> bool:
    return _matches_name(name, SEARCH_TOOLS_NAME, _SEARCH_TOOLS_FALLBACKS)


def _matches_name(name: Any, base: str, fallbacks: tuple[str, ...]) -> bool:
    if not isinstance(name, str):
        return False
    if name == base or name in fallbacks:
        return True
    if not name.startswith(base + "_"):
        return False
    number = name[len(base) + 1 :]
    return number.isascii() and number.isdigit() and number[0] != "0" and int(number) >= _FIRST_NUMBERED


# Session key: tools search_tools loaded, per agent path, in load order.
_LOADED_TOOLS_KEY = "__loaded_tools"
# Models with provider-side tool search: Claude 4.5 and later; OpenAI gpt-5.4 and later (Responses API).
_NATIVE_TOOL_SEARCH_MODEL = re.compile(
    r"^(anthropic/claude-(opus|sonnet|haiku)-(4-[5-9]|[5-9])|openai/gpt-(5\.([4-9]|[1-9]\d)|[6-9]))"
)
_SEARCH_WORD = re.compile(r"[a-z0-9]+")
# Searches in one run that find nothing before search_tools tells the model to stop looking.
_FRUITLESS_SEARCHES = 2


class _CallTool(Tool):
    """``call_tool`` (``tool_search="dispatch"``): runs a deferred tool by name.

    The agent rewrites a call to it into the call itself before dispatch
    (:meth:`Agent._dispatched`), so its own handler only answers a call it
    could not rewrite.
    """

    @classmethod
    def build(cls, tool_name: str, search_name: str, path: str) -> "_CallTool":
        def call_tool(name: str, arguments: dict[str, Any] | None = None) -> str:  # noqa: ARG001
            """Run a tool found with the search tool.

            Args:
                name: The tool's name, as the search returned it.
                arguments: The tool's input, matching the input schema the search returned.
            """
            raise ValueError(f"No tool named {name!r} can be run here. Find one with {search_name} first.")

        tool = cls(
            name=tool_name,
            description=(
                f"Run a tool you found with {search_name}: pass its name and its arguments as the input "
                "schema the search returned describes."
            ),
            handler=call_tool,
        )
        tool.nest(path)
        tool._builtin = CALL_TOOL_NAME
        return tool


def dispatched(tools: Mapping[str, Tool], tool_call: ToolUseContent) -> ToolUseContent:
    """A ``call_tool`` call as the call it stands for (same id, so its result answers it); else unchanged."""
    if not is_call_tool_name(tool_call.name):
        return tool_call
    if not isinstance(tools.get(tool_call.name), _CallTool) or not isinstance(tool_call.input, dict):
        return tool_call
    name, arguments = tool_call.input.get("name"), tool_call.input.get("arguments")
    if isinstance(arguments, str):
        with contextlib.suppress(ValueError):
            arguments = json.loads(arguments)
    if arguments is None:
        arguments = {}  # left out or null (also as the JSON string "null"): a tool that needs no input
    target = tools.get(name) if isinstance(name, str) else None
    if target is None or isinstance(target, _CallTool) or not isinstance(arguments, dict):
        # Anything else that is not an object (a list, a number, an empty string) is a malformed
        # call, not one with no arguments: left to the dispatcher, whose own validation refuses it.
        return tool_call
    if type(tool_call) is IndexedCall:
        return tool_call.model_copy(update={"name": target.name, "input": arguments})
    return ToolUseContent(id=tool_call.id, name=target.name, input=arguments)


def _has_deferred(tools: list[Any], *, sources: bool = False) -> bool:
    """A tool set can introduce deferred tools on any step, even if its first catalog has none."""
    for tool in tools:
        if type(tool) is Tool:
            if tool.defer_loading:
                return True
        elif (sources and isinstance(tool, ToolSet)) or getattr(tool, "defer_loading", False):
            return True
    return False


def _record_tool_search(span: Any, mode: str, loaded: list[str], query: str | None = None) -> None:
    """``span.metadata.tool_search``: what each search (or direct call) loaded this run."""
    record = span.metadata.setdefault("tool_search", {"mode": mode, "loaded": [], "searches": []})
    record["loaded"].extend(name for name in loaded if name not in record["loaded"])
    record["searches"].append({"query": query, "loaded": list(loaded)})


def _native_tool_search(model: Any) -> bool:
    if not isinstance(model, str) or not _NATIVE_TOOL_SEARCH_MODEL.match(model):
        return False
    if model.startswith("openai/"):
        from .llm.registry import TIMBAL_OPENAI_API

        return TIMBAL_OPENAI_API == "responses"
    return True


def _schemas_found(memory: list[Message], tools: Mapping[str, Tool]) -> set[str]:
    """Tools whose schema a ``search_tools`` result in ``memory`` showed the model (``tool_search="dispatch"``)."""
    search_ids = {
        c.id
        for m in memory
        if m.role == "assistant"
        for c in m.content
        # Numbered ones too (_unused_name). Not a tool of the agent's own: the search never takes one's name.
        if isinstance(c, ToolUseContent)
        and _is_search_tools_name(c.name)
        and (c.name not in tools or getattr(tools[c.name], "_builtin", None))
    }
    found: set[str] = set()
    for m in memory:
        if m.role != "tool":
            continue
        for c in m.content:
            if not isinstance(c, ToolResultContent) or c.id not in search_ids:
                continue
            try:
                result = json.loads("".join(t.text for t in c.content if isinstance(t, TextContent)))
            except ValueError:
                continue
            # Only entries that show their schema count (the search lists each found tool's anthropic_schema).
            listed = result.get("found") if isinstance(result, dict) else None
            if isinstance(listed, list):
                found.update(
                    t["name"]
                    for t in listed
                    if isinstance(t, dict)
                    and isinstance(t.get("name"), str)
                    and isinstance(t.get("input_schema"), dict)
                )
    return found


def _native_search_finds(message: Message) -> list[str]:
    """Tool names a provider-side tool search returned in one assistant message."""
    names = []
    for content in message.content:
        value = content.value if isinstance(content, CustomContent) else None
        if not isinstance(value, dict):
            continue
        if value.get("type") == "tool_search_tool_result":  # Anthropic
            references = (value.get("content") or {}).get("tool_references") or []
            names.extend(ref.get("tool_name") for ref in references if ref.get("tool_name"))
        elif value.get("type") == "tool_search_output":  # OpenAI: functions, or namespaces of them
            for tool in value.get("tools") or []:
                inner = tool.get("tools") if tool.get("type") == "namespace" else [tool]
                names.extend(t.get("name") for t in inner or [] if t.get("name"))
    return names


def rank_tools(tools: list[Any], query: str) -> list[Any]:
    """Tools matching ``query``, best first: keyword hits weighted name > parameters > description."""
    return [tool for _, tool in _score_tools(tools, query)]


def _score_tools(tools: list[Any], query: str) -> list[tuple[int, Any]]:
    words = set(_SEARCH_WORD.findall(query.lower()))
    if not words:
        return []
    query_name = query.strip().lower()
    single = next(iter(words)) if len(words) == 1 else None
    # Keep one byte per tool for each query word that might still occur in every tool.
    # A single word always counts, even when shared by the whole catalog.
    shared = {word: bytearray() for word in words} if len(tools) > 1 and not single else {}
    scores = []
    for tool in tools:
        name = tool.name.lower()
        schema = getattr(tool, "input_schema", None) or getattr(tool, "params_model_schema", None) or {}
        params = " ".join(schema.get("properties", {})).lower()
        description = (tool.description or "").lower()
        score = 10 if name == query_name else 0
        if single:
            # Skip tokenization on a miss. A substring still has to match a whole word.
            if single in name and single in _SEARCH_WORD.findall(name):
                score += 3
            if single in params and single in _SEARCH_WORD.findall(params):
                score += 2
            if single in description and single in _SEARCH_WORD.findall(description):
                score += 1
            scores.append(score)
            continue

        name_hits = words.intersection(_SEARCH_WORD.findall(name))
        param_hits = words.intersection(_SEARCH_WORD.findall(params))
        description_hits = words.intersection(_SEARCH_WORD.findall(description))
        scores.append(score + 3 * len(name_hits) + 2 * len(param_hits) + len(description_hits))
        if shared:
            for word in tuple(shared):
                weight = 3 * (word in name_hits) + 2 * (word in param_hits) + (word in description_hits)
                if weight:
                    shared[word].append(weight)
                else:
                    del shared[word]

    # Ignore shared words (e.g. an MCP server prefix) unless that would discard the entire query.
    if len(shared) < len(words):
        for weights in shared.values():
            for i, weight in enumerate(weights):
                scores[i] -= weight

    ranked = [(score, tool) for score, tool in zip(scores, tools, strict=True) if score]
    ranked.sort(key=itemgetter(0), reverse=True)  # Stable on ties, preserving catalog order.
    return ranked


async def plan_tool_search(
    agent: "Agent", tools: list[Tool], model: Any, names: Collection[str], kept: Mapping[str, str] | None = None
) -> tuple[list[Tool], list[Tool], list[str] | None, set[str]]:
    """Split a step's tools for tool search (``tool_search``).

    Returns the tools offered to the model, the tools it may call (the same,
    plus every deferred one), the names Anthropic defers natively (or None),
    and the deferred names not loaded yet.

    ``names``: every tool name of the agent at this step (``Agent._resolve_step_tools``), those a
    tool policy hides from the run included (required: left out, the hidden names would be free to
    take again). The tools added here take none of them: the policy
    narrows what a run may call, not what a name means. Picked among the visible tools only, the
    dispatcher of a read-only wake took the name of the agent's own hidden ``call_tool``: one
    name, two tools in one conversation, and a call of it kept for a run without the policy (a
    resume) would reach the agent's tool with the dispatcher's input.

    ``kept``: the names the paused part of the turn gave these tools (``tool_names``, see
    ``resume.note_pause``), kept for the run that resumes it. The step has no other tool with one: the
    handler took those out (the name is the agent's for the turn, on a step that searches or not).
    """
    offered, deferred = [], []
    for tool in tools:
        if getattr(tool, "defer_loading", False) and tool.name not in _READ_ONLY_BUILTINS:
            deferred.append(tool)
        else:
            offered.append(tool)
    if agent.tool_search == "off" or not deferred:
        return tools, tools, None, set()
    if agent.tool_search == "auto" and _native_tool_search(model):
        return tools, tools, [tool.name for tool in deferred], set()
    restricted = get_run_context()._tool_policy is not None
    if agent.tool_search == "dispatch":
        taken = {tool.name for tool in tools}.union(names)
        search_name = (kept or {}).get(SEARCH_TOOLS_NAME) or _unused_name(
            SEARCH_TOOLS_NAME, _SEARCH_TOOLS_FALLBACKS, taken
        )
        call_name = (kept or {}).get(CALL_TOOL_NAME) or _unused_name(CALL_TOOL_NAME, _CALL_TOOL_FALLBACKS, taken)
        added = [
            _search_tools(agent, deferred, search_name, restricted=restricted, dispatch=call_name),
            _CallTool.build(call_name, search_name, agent._path),
        ]
        offered.extend(added)
        return offered, [*tools, *added], None, set()
    session = await get_run_context().get_session()
    loaded_names = session.get(_LOADED_TOOLS_KEY, {}).get(agent._path, [])
    hidden = deferred
    if loaded_names:
        # Keep session order, including tools that leave the catalog and later return.
        by_name = {tool.name: tool for tool in deferred}
        offered.extend(by_name[name] for name in loaded_names if name in by_name)
        loaded_set = set(loaded_names)
        hidden = [tool for tool in deferred if tool.name not in loaded_set]
    dispatch = list(tools)
    if hidden:
        taken = {tool.name for tool in tools}.union(names)
        name = (kept or {}).get(SEARCH_TOOLS_NAME) or _unused_name(SEARCH_TOOLS_NAME, _SEARCH_TOOLS_FALLBACKS, taken)
        search = _search_tools(agent, hidden, name, restricted=restricted)
        offered.append(search)
        dispatch.append(search)
    return offered, dispatch, None, {tool.name for tool in hidden}


async def prepare_deferred_calls(
    agent: "Agent", span: Any, tools: Mapping[str, Tool], calls: list[ToolUseContent], unloaded: Collection[str]
) -> dict[str, Tool] | None:
    """Return the tools whose validation errors should include a schema the model has yet to see."""
    if unloaded:
        names = [call.name for call in calls if call.name in unloaded]
        if names:
            unseen = {name: tools[name] for name in names if name in tools}
            await _load_tools(agent, names, span)
            return unseen
    if agent.tool_search != "dispatch":
        return None
    # Dispatch never loads a schema. Only a search result can have shown it to the model.
    called = {agent._dispatched(tools, call).name for call in calls}
    deferred = [tools[name] for name in called if name in tools and getattr(tools[name], "defer_loading", False)]
    if not deferred:
        return None
    shown = _schemas_found(span.memory, tools)
    return {tool.name: tool for tool in deferred if tool.name not in shown}


async def _load_tools(agent: "Agent", names: list[str], span: Any, query: str | None = None) -> None:
    """Keep tools search_tools found offered for the rest of the session."""
    session = await get_run_context().get_session()
    loaded = session.setdefault(_LOADED_TOOLS_KEY, {}).setdefault(agent._path, [])
    loaded.extend(name for name in names if name not in loaded)
    _record_tool_search(span, "client", names, query)


def _search_tools(
    agent: "Agent",
    hidden: list[Tool],
    name: str = SEARCH_TOOLS_NAME,
    *,
    restricted: bool = False,
    dispatch: str | None = None,
) -> Tool:
    """The ``search_tools`` tool over the deferred tools not loaded yet.

    ``restricted``: a tool policy narrowed this turn's tools, so the ones it
    hid can't be found either — said up front so the model stops looking.
    ``dispatch``: the name of the ``call_tool`` dispatcher (``tool_search="dispatch"``):
    finds return their schemas instead of loading, and the description never
    changes, so neither does the cached prefix.
    """
    names = [tool.name for tool in hidden[:80]]
    listing = ", ".join(names) + (f", and {len(hidden) - 80} more" if len(hidden) > 80 else "")
    scope = (
        " This turn may only use some of your tools (for example only ones that read); "
        "the others can't be found, so don't keep searching for them."
        if restricted
        else ""
    )

    async def search_tools(query: str, limit: int = 5) -> str:
        """Find tools by what they do; the ones found become callable from your next step."""
        scored = _score_tools(hidden, query)
        # Found tools stay loaded for the session: skip weak matches (one shared word like "create").
        matches = [tool for score, tool in scored if score * 2 >= scored[0][0]][: max(1, min(limit, 20))]
        agent_span = get_run_context().parent_span()
        mode = "client" if dispatch is None else "dispatch"
        if not matches:
            record = agent_span.metadata.setdefault("tool_search", {"mode": mode, "loaded": [], "searches": []})
            record["searches"].append({"query": query, "loaded": []})
            misses = sum(1 for search in record["searches"] if not search["loaded"])
            if misses >= _FRUITLESS_SEARCHES:
                return (
                    f"No tool matched {query!r}, and {misses} searches this turn found nothing: what you are "
                    f"looking for is not available{' in this turn' if restricted else ''}. Stop searching and "
                    "answer with the tools you have."
                )
            return f"No tool matched {query!r}. Try other words. Tools not loaded yet: {listing}.{scope}"
        if dispatch is not None:
            _record_tool_search(agent_span, mode, [tool.name for tool in matches], query)
            found = [tool.anthropic_schema for tool in matches]
            return json.dumps(
                {"found": found, "note": f'Run one with {dispatch}(name="<tool name>", arguments={{...}}).'}
            )
        await _load_tools(agent, [tool.name for tool in matches], agent_span, query)
        found = [{"name": tool.name, "description": tool.description or ""} for tool in matches]
        return json.dumps({"loaded": found, "note": "Call these from your next step."})

    if dispatch is None:
        description = (
            f"Load tools that are not loaded yet. {len(hidden)} more are available: {listing}. "
            "Search with a few words for what you need (or a tool's name); the matches become callable "
            f"from your next step.{scope}"
        )
    else:
        description = (
            f"Find more tools: {len(hidden)} are available through {dispatch}: {listing}. Search with a few "
            "words for what you need (or a tool's name); you get each match's input schema, then run it "
            f"with {dispatch}.{scope}"
        )
    tool = Tool(name=name, description=description, handler=search_tools, read_only=True)
    tool.nest(agent._path)
    tool._builtin = SEARCH_TOOLS_NAME
    return tool
