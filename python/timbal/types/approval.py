from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

ApprovalScope = Literal["call", "session"]
"""How far an approval reaches.

- ``"call"``: this ``approval_id`` only — the exact runnable path + input. The default.
- ``"session"``: this call, and every later invocation in the same session (the chain of
  runs linked by ``parent_id``) whose gate resolves to the same ``grant_key``. The grant is
  stored in the run's session data (``RunContext.get_session()``), so it persists wherever
  the trace does and needs nothing from the tracing provider beyond ``get``/``put``.

Additional scopes (a user across sessions, an org) are additive: a client that sends
``"session"`` today keeps working when they exist.
"""

APPROVAL_GRANTS_SESSION_KEY = "approval_grants"
"""Key under which session-scoped grants live in ``RunContext.get_session()``:
``{grant_key: ApprovalGrant.model_dump()}``."""


class ApprovalPolicyDecision(BaseModel):
    """Normalized approval policy decision for a runnable invocation.

    The ``approval_id`` is derived from ``(runnable_path, validated_input)``, plus,
    inside an agent, whose tool the call runs on when it is a tool set's or one of
    the agent's own (an application's own tools have no binding): a single decision
    approves every invocation with the same path + input on the same tool. For
    irreversible operations (money movement, destructive deletes) include a
    unique value in the input (e.g. ``idempotency_key=uuid4()``) so each call
    derives a distinct ``approval_id`` and requires a fresh decision — and set
    ``grantable=False`` so a human cannot remember the decision either.
    """

    required: bool
    prompt: str | None = None
    description: str | None = None
    kind: str | None = None
    """Renderer discriminator the frontend uses to pick an approval card component
    (e.g. ``"create_project"``, ``"wire_transfer"``). Mirrors ``InteractionEvent.kind``."""
    ui: dict[str, Any] | None = None
    """Structured, presentation-only JSON for rendering a rich approval card
    (title, fields, severity, ...). Built from the *redacted* input, so secrets
    excluded via ``approval_redactor`` / ``approval_redact_keys`` never reach it."""
    grant_key: str | None = None
    """Identity a session-scoped approval is remembered under. Every later gate in the
    session that resolves to the same key is auto-approved. ``None`` means "this tool": the
    runnable's path, followed, for a tool set's tool or a tool of the agent's own, by ``@``
    and a digest of whose tool it is (an application's own tools keep the path alone). A
    tool that multiplexes subcommands sets one per subcommand
    (``"codegen:delete-workforce"``) so remembering one does not wave the others through.
    A key set here is used as given: two tools that resolve to it share one grant."""
    grantable: bool = True
    """Whether a human may answer this gate with ``scope="session"``. ``False`` for
    decisions that must be taken every time (money movement); the card should then not
    offer "don't ask again", and a resolution that asks for it is honoured for this call
    only, with ``span.metadata.approval.grant_refused`` set."""
    metadata: dict[str, Any] = Field(default_factory=dict)


GrantKeyOrigin = Literal["application", "bound", "explicit"]


class ApprovalGrant(BaseModel):
    """A remembered approval: what a ``scope="session"`` resolution leaves behind.

    Stored in the session under ``APPROVAL_GRANTS_SESSION_KEY`` keyed by ``key``. A later
    gate whose ``grant_key`` matches is approved without a card; the synthesized
    resolution carries ``metadata.granted_by`` = the ``approval_id`` recorded here, so an
    audit can walk from any auto-approved call back to the human decision.
    """

    key: str
    key_origin: GrantKeyOrigin | None = None
    """How the gate derived the stored key. Older grants have no origin."""
    runnable_path: str
    """The path of the tool it was given for. ``key`` may say more: whose tool it is, for a tool
    set's tool or one of the agent's own."""
    approval_id: str
    """The gate the human answered with ``scope="session"``."""
    run_id: str
    """The run in which that decision was applied."""
    granted_at: int
    """Unix ms."""
    expires_at: int | None = None
    """Copied from the resolution. An expired grant is ignored and the gate asks again."""
    approver_id: str | None = None
    comment: str | None = None

    def matches_origin(self, path: str, origin: GrantKeyOrigin) -> bool:
        """Check the provenance of a grant already found under the requested key."""
        if self.key_origin is None:
            # In the old format only an explicitly named key could differ from the granting runnable's path.
            return origin == "explicit" and self.key != self.runnable_path
        if origin == "explicit" or self.key_origin == "explicit":
            return True
        return origin == self.key_origin and path == self.runnable_path

    def is_expired(self, now_ms: int | None = None) -> bool:
        if self.expires_at is None:
            return False
        if now_ms is None:
            now_ms = int(time.time() * 1000)
        return now_ms >= self.expires_at


class ApprovalResolution(BaseModel):
    """Decision supplied by a human or caller to resume an approval gate.

    Resolutions can carry an optional ``expires_at`` (Unix ms). Stale resolutions
    are ignored at gate time and the gate emits a fresh ``ApprovalEvent``.

    Audit fields (``approver_id``, ``comment``, ``decided_at``) are first-class
    so traces serialize them verbatim and downstream queries
    (``span.metadata.approval.resolution.approver_id``) work without grepping
    a free-form ``metadata`` dict. ``metadata`` remains for org-specific extras.
    """

    approved: bool
    scope: ApprovalScope = "call"
    """How far an ``approved=True`` reaches — see :data:`ApprovalScope`. ``"session"`` is
    "yes, and don't ask again for this in this conversation": the gate stores an
    :class:`ApprovalGrant` under the decision's ``grant_key``. Ignored when
    ``approved=False`` (a decline is never remembered) and when the decision is not
    ``grantable``. Over the wire: ``{"approved": true, "scope": "session"}``."""
    reason: str | None = None
    override_input: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Edit-on-approve: when approved, these key/value pairs are merged over the "
            "originally-proposed input (override wins) and re-validated before the handler "
            "runs. Lets a human tweak the proposal (e.g. fix a recipient) without rejecting it. "
            "Ignored when approved is False. The resulting input is recorded in the trace audit."
        ),
    )
    expires_at: int | None = Field(
        default=None,
        description=(
            "Optional Unix-ms timestamp after which this resolution is no longer honoured. None means never expires."
        ),
    )
    approver_id: str | None = Field(
        default=None,
        description="Identifier of the human/caller who decided this resolution. Surfaced in trace audit.",
    )
    comment: str | None = Field(
        default=None,
        description="Free-form human reasoning for the decision. Surfaced in trace audit.",
    )
    decided_at: int | None = Field(
        default=None,
        description=(
            "Unix-ms timestamp when the decision was made. Defaults to construction time when not given. "
            "Pass an explicit value to preserve idempotency across replays."
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if self.decided_at is None:
            self.decided_at = int(time.time() * 1000)

    def is_expired(self, now_ms: int | None = None) -> bool:
        if self.expires_at is None:
            return False
        if now_ms is None:
            now_ms = int(time.time() * 1000)
        return now_ms >= self.expires_at


# Discriminator used to recognize a cancel sent as plain JSON over the wire
# (HTTP clients can't ship a Cancel instance). A resume value shaped like
# ``{"type": "timbal.cancel", "reason": "..."}`` is coerced to ``Cancel``.
CANCEL_TYPE = "timbal.cancel"


class Cancel(BaseModel):
    """Universal resume value that *aborts the whole run*.

    Pass it on the ``resume=`` channel keyed by any pending approval or
    suspension id — ``resume={pending_id: Cancel("user closed the dialog")}``.
    When that gate/suspension is reached the run terminates with status
    ``cancelled`` / reason ``cancelled`` and the handler never executes.

    This is distinct from a *decline*:

    - **decline** (approval ``approved=False`` / a handler-interpreted suspend
      value) feeds a result back to the model so the agent keeps going on a
      different path.
    - **cancel** stops the entire run. Nothing is fed back to the model.

    Over HTTP/JSON (where you can't pass a Python object) send the equivalent
    tagged dict: ``{"type": "timbal.cancel", "reason": "..."}``.
    """

    type: Literal["timbal.cancel"] = CANCEL_TYPE
    reason: str | None = Field(
        default=None,
        description="Optional human-readable reason, surfaced on the cancelled span/status.",
    )

    @classmethod
    def matches(cls, value: Any) -> bool:
        """Return True if a raw resume value is a cancel (instance or tagged dict)."""
        if isinstance(value, cls):
            return True
        return isinstance(value, dict) and value.get("type") == CANCEL_TYPE
