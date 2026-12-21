"""Identity and pause handling shared by model tool calls and slash commands.

A span needs the selected tool's binding and result policy before the first approval or question.
On resume, compare with the stored binding before allowing a tool to consume the answer.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..errors import _STOP_REASONS
from ..guardrails.types import GuardrailStage
from ..state.pending import approval_digest
from ..types.content import ToolUseContent

# Status reasons that mean a child paused and must bubble up to pause the run —
# an approval gate (approval_required) or a suspend() call (input_required).
PAUSE_REASONS = frozenset({"approval_required", "input_required"})
BATCH_STOPS = PAUSE_REASONS | _STOP_REASONS


class IndexedCall(ToolUseContent):
    """Runtime copy of a call whose provider ID repeats. Never put this copy in model history."""

    position: int
    key: str


def index_repeated(calls: list[ToolUseContent]) -> list[ToolUseContent]:
    """Identify siblings before filtering results, unwrapping dispatchers or rejecting changed targets."""
    ids = {call.id for call in calls}
    if len(ids) == len(calls):
        return calls
    seen: set[str] = set()
    repeated = set()
    for call in calls:
        if call.id in seen:
            repeated.add(call.id)
        seen.add(call.id)
    indexed = []
    for position, call in enumerate(calls):
        if call.id not in repeated:
            indexed.append(call)
            continue
        # A supplied history can reorder calls or replace the input at the same position.
        key = "occurrence:" + approval_digest([position, call.id, call.name, call.input])
        while key in ids:
            key += "_"
        indexed.append(IndexedCall.model_construct(**call.__dict__, position=position, key=key))
    return indexed


def call_key(call: ToolUseContent) -> str:
    """Key bindings and card ownership independently of the model's possibly repeated ID."""
    return call.key if type(call) is IndexedCall else call.id


def event_card_id(event: Any) -> str:
    """The id a resume answers a card by (an approval's, a question's)."""
    return getattr(event, "approval_id", None) or getattr(event, "interaction_id", None) or ""


def record_result_policy(span: Any, runner: Any) -> None:
    """Keep the original binding's policy before the tool can return or its end save can be interrupted."""
    span.metadata["tool_result_guarded"] = runner is not None and runner.has_enforcing_stage(GuardrailStage.TOOL_RESULT)


def tool_binding(tool: Any, providers: Mapping[int, str]) -> str:
    """Return the built-in kind, provider identity or the default for an application tool."""
    return span_binding(tool, providers) or "tool"


def span_binding(tool: Any, providers: Mapping[int, str]) -> str | None:
    """Stamp the actual target, including when a dispatcher selected it.

    Application tools keep their original approval and question IDs, so they need no extra
    binding on their spans. Read the instance dictionary directly on this per-call path.
    """
    kind = tool.__dict__.get("_builtin")
    if kind:
        return kind
    provider = providers.get(id(tool))
    return f"tool@{provider}" if provider else None


@dataclass(slots=True)
class ReplayApproval:
    """Keep a legacy replay pending until the operator approves its current route."""

    issued_cards: Sequence[str] = ()
    approved: bool = False


class StepProviders(dict[int, str]):
    """Canonical provider keys by tool and the legacy bindings this step can resume."""

    def __init__(self) -> None:
        super().__init__()
        self.legacy: dict[str, tuple[str, bool] | None] = {}
        # Per waiting call, the route-bound cards a previous replay actually showed. Empty on first migration.
        self.reapproval: dict[str, ReplayApproval] = {}

    def remember(self, key: str, old_key: str, needs_approval: bool) -> None:
        binding, legacy = f"tool@{key}", (f"tool@{old_key}", needs_approval)
        if self.legacy.setdefault(binding, legacy) != legacy:
            # Canonicalization combined previously distinct groups. Their old positions cannot be verified.
            self.legacy[binding] = None


def matches_binding(current: str | None, paused: dict, call_id: str, providers: Mapping[int, str]) -> bool:
    """Match the recorded provider and restore any requirement to answer a card for the current route."""
    bindings = paused["bindings"]
    if call_id not in bindings:
        return False
    recorded = bindings[call_id]
    if current != recorded:
        if current is None or recorded is None or not isinstance(providers, StepProviders):
            return False
        # Keep the dispatcher prefix and the place/catalog suffix of an indistinguishable set.
        prefix, _, target = current.rpartition(">")
        key, separator, layout = target.partition("#")
        legacy = providers.legacy.get(key)
        if legacy is None:
            return False
        old_target, needs_approval = legacy
        expected = f"{old_target}{separator}{layout}"
        if recorded != (f"{prefix}>{expected}" if prefix else expected):
            return False
        if needs_approval:
            providers.reapproval[call_id] = ReplayApproval()
            return True
    if isinstance(providers, StepProviders) and call_id in paused.get("reapproval", ()):
        providers.reapproval[call_id] = ReplayApproval((paused.get("waiting_on") or {}).get(call_id, ()))
    return True


def resume_bindings(paused: dict[str, Any]) -> dict[str, str | None] | None:
    """Legacy turns match by name (None). An unreadable turn authorizes no calls (empty mapping)."""
    if paused.get("unverified") is True:
        return {}
    bindings = paused.get("bindings")
    return bindings if isinstance(bindings, dict) and bindings else None
