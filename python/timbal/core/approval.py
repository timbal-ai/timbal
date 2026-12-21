"""One approval decision and one durable claim for each gated invocation."""

from __future__ import annotations

import hashlib
import json
import time
from typing import TYPE_CHECKING, Any

from ..state import _VOLATILE_PROVIDER_PREFIX, _answered_unbound, _call_bindings
from ..state.pending import approval_digest
from ..types.approval import ApprovalGrant, ApprovalPolicyDecision, ApprovalResolution, Cancel, GrantKeyOrigin
from ..types.events import ApprovalEvent
from ..types.run_status import RunStatus
from ..utils import dump

if TYPE_CHECKING:
    from ..state.context import RunContext
    from ..state.tracing.span import Span
    from .runnable import Runnable


def _get_logger():
    from .runnable import _get_logger as logger

    return logger()


def _coerce_approval_resolution(value: Any) -> ApprovalResolution:
    """Coerce a resume value landing on an approval gate into an ``ApprovalResolution``.

    Accepts ``bool``, ``dict``, or ``ApprovalResolution``. Raises ``ValueError``
    for anything else so a misrouted resume value fails fast at the gate rather
    than silently approving/denying.
    """
    if isinstance(value, ApprovalResolution):
        return value
    if isinstance(value, bool):
        return ApprovalResolution(approved=value)
    if isinstance(value, dict):
        return ApprovalResolution.model_validate(value)
    raise ValueError(
        f"resume value for an approval gate must be a bool, dict, or ApprovalResolution; got {type(value).__name__}."
    )


def _approval_id_for(path: str, input_dump: Any, bound: dict[str, str] | None = None) -> str:
    """Compute a stable approval_id for an invocation.

    Hashes ``(path, validated_input)`` so the same decision resumes any retry
    of the same call. Treat the returned id as opaque: the derivation is an
    internal contract and may change across SDK versions, so do not persist
    ids beyond the lifetime of a single pending run.

    ``bound``: whose tools the call and the calls it runs in are (``state._call_bindings``: a tool set's provider,
    a tool of the agent's own), so the approval given for one tool set's ``lookup`` is not taken by another's at a
    resume, also one that has no run to check the call against (a caller's own history, no ``parent_id``). Left
    out for an application's own tools (none bound), whose ids are unchanged.
    """
    payload = {"path": path, "input": input_dump}
    if bound:
        payload["bound"] = bound
    return approval_digest(payload)[:32]


def _grant_bindings(bound: dict[str, str] | None) -> dict[str, str] | None:
    """A session grant follows the tool across calls. Only the card belongs to a specific occurrence."""
    if not bound or not any(value.startswith("occurrence:") for value in bound.values()):
        return bound
    grants = {}
    for path, value in bound.items():
        if value.startswith("occurrence:"):
            value = value.partition("|")[2]
            if value == "tool":
                continue
        grants[path] = value
    return grants or None


def _grant_key_for(path: str, bound: dict[str, str] | None = None) -> str:
    """What a session grant ("don't ask again") of a call is remembered under when the application named no key
    of its own (``ApprovalPolicyDecision.grant_key``, ``Runnable.approval_grant_key``): "this tool".

    An application's own tool (``bound`` None): its path, as before. A tool set's tool, or a tool of the agent's
    own (``bound``, :func:`state._call_bindings`, as in :func:`_approval_id_for`): its path, ``@``, and a digest
    of whose tools the call and the calls it runs in are. So a grant given for one tool set's ``lookup`` is not
    taken by another tool set's ``lookup`` (two MCP servers), nor by a tool of the agent's own under a name an
    application's tool had, in a later turn of the session (#398). A binding is the same in every process (a
    tool set's provider digest, a built-in's kind), so the grant holds wherever the later turns run. A tool set
    whose identity changes (a rotated credential in its headers) asks again once.
    """
    if not bound:
        return path
    return f"{path}@{hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()[:16]}"


def _answer(
    ctx: RunContext, span: Span, key: str, bound: dict | None, inputs: Any
) -> ApprovalResolution | Cancel | None:
    """Only an answer to a card issued for this route can approve the call."""
    route = span._reapproval
    values = ctx._resume_values
    if key not in values or (route is not None and key not in route.issued_cards):
        if bound and values:
            _answered_unbound(values, _approval_id_for(span.path, inputs), key, span.path)
        return None
    ctx._used_resume_ids.add(key)
    value = values[key]
    if isinstance(value, Cancel):
        return value
    answer = _coerce_approval_resolution(value)
    if not answer.is_expired():
        return answer
    span.metadata["approval"].update(expired=True, expired_at=answer.expires_at)
    ctx.update_usage("approvals:expired", 1)
    return None


async def _grant(
    runnable: Runnable, ctx: RunContext, span: Span, key: str, origin: GrantKeyOrigin
) -> ApprovalResolution | None:
    grant = await runnable._find_approval_grant(ctx, key)
    if grant is not None and grant.matches_origin(span.path, origin):
        span.metadata["approval"]["granted"] = grant.model_dump(mode="json")
        ctx.update_usage("approvals:granted", 1)
        return ApprovalResolution(
            approved=True,
            scope="session",
            reason="Approved by a session grant.",
            approver_id=grant.approver_id,
            comment=grant.comment,
            decided_at=grant.granted_at,
            expires_at=grant.expires_at,
            metadata={"granted_by": grant.approval_id, "grant_key": grant.key},
        )
    if origin == "bound" and (old := await runnable._find_approval_grant(ctx, span.path)) is not None:
        _get_logger().warning(
            "A session grant under this tool's path, without its tool's binding, is not used for this "
            "call: it was given for another tool of this name, or before an upgrade.",
            path=span.path,
            grant_key=key,
            granted_by=old.approval_id,
        )
    return None


async def _stop(span: Span, key: str, status: str, message: str, **extra: Any) -> None:
    span.status = RunStatus(code="cancelled", reason=status, message=message)
    span.output = {"approval_id": key, "status": status, **extra}
    span._output_dump = await dump(span.output)


def card_fields(runnable: Runnable, ctx: RunContext, span: Span) -> dict:
    """Common event fields for both kinds of human decision."""
    return {
        "run_id": ctx.id,
        "parent_run_id": ctx.parent_id,
        "path": span.path,
        "call_id": span.call_id,
        "parent_call_id": span.parent_call_id,
        "t0": int(time.time() * 1000),
        "runnable_path": span.path,
        "runnable_name": runnable.name,
        "runnable_type": runnable.metadata.get("type", type(runnable).__name__),
    }


async def apply_approval_gate(
    self: Runnable,
    approval_decision: ApprovalPolicyDecision,
    validated_input: dict[str, Any],
    span: Span,
    run_context: RunContext,
) -> tuple[bool, ApprovalEvent | None, dict[str, Any]]:
    """Return whether to proceed, a pending card if needed, and the final validated arguments.

    A human answer takes precedence over a grant or review. All three settle the same outstanding
    claim. A fresh grant or review has no competing answer to claim. Persist the status and the
    original claim before exposing a pending card, even when the caller closes at the yield.
    """
    ctx, decision = run_context, approval_decision
    inputs = await dump(validated_input)
    bound = _call_bindings(span, ctx._trace)
    key = _approval_id_for(span.path, inputs, bound)
    public = self._redact_validated_input(validated_input)
    redacting = self.approval_redactor is not None or bool(self.approval_redact_keys)
    if redacting:
        span.input = public
        span._input_dump = await dump(public)
    try:
        schema = self.format_params_model_schema()
    except Exception:
        schema = None
    call = span.metadata.get("tool_call_id")
    origin: GrantKeyOrigin
    if decision.grant_key:
        grant_key, origin = decision.grant_key, "explicit"
    else:
        bindings = _grant_bindings(bound)
        grant_key = _grant_key_for(span.path, bindings)
        origin = "bound" if bindings else "application"
        if bindings and any(v.startswith(f"tool@{_VOLATILE_PROVIDER_PREFIX}") for v in bindings.values()):
            decision = decision.model_copy(update={"grantable": False})

    fields = dict(
        prompt=decision.prompt,
        description=decision.description,
        kind=decision.kind,
        ui=decision.ui,
        input_schema=schema,
        tool_call_id=call,
        grant_key=grant_key,
        grantable=decision.grantable,
        input=public,
    )
    audit = span.metadata["approval"] = {"id": key, "required": True, **fields, "metadata": decision.metadata}
    answer = _answer(ctx, span, key, bound, inputs)
    explicit = answer is not None
    review = None
    route = span._reapproval
    if not explicit and route is None:
        if decision.grantable:
            answer = await _grant(self, ctx, span, grant_key, origin)
        if answer is None:
            hidden = redacting and span._input_dump != inputs
            review = await self._review_gate(decision, public, span, ctx, hidden=hidden)
            if review is not None:
                audit["review"] = review.record()
                ctx.update_usage(f"approvals:reviewer_{review.verdict}", 1)
                if review.verdict != "escalate":
                    approved = review.verdict == "approve"
                    answer = ApprovalResolution(
                        approved=approved,
                        reason=review.reason if approved else f"Denied by the approval reviewer: {review.reason}",
                        approver_id=review.reviewer,
                        decided_at=int(time.time() * 1000),
                        metadata={"reviewed": True},
                    )

    waiting = await ctx._left_waiting()
    claim = waiting.get((key, call))
    if claim is None and bound and waiting:
        # A legacy ID recovers the claim alone. Answers must use the current ID.
        claim = waiting.get((_approval_id_for(span.path, inputs), call))
    # A denial or grant covers the shared card. A one-call approval goes
    # to its reserved invocation only, even if a later step reuses the ID.
    if explicit and call is not None and isinstance(answer, ApprovalResolution) and answer.approved:
        if answer.scope == "call" or not decision.grantable:
            targets = ctx._approval_targets
            if targets.get(key, call) == call:
                targets[key] = None
            else:
                # Ask again without consulting the reviewer or carrying over the spent claim.
                answer = claim = None
    if answer is None:
        # Re-approval stops the call before it can re-ask its question. Keep the original claim.
        questions = ctx.__dict__.get("_gated_questions")
        if questions and (question := questions.get((key, call))):
            if origin_run := ctx._question_origin(question):
                audit["pending_question"] = {"id": question, "pending_since": origin_run}
        if claim is not None:
            audit["pending_since"] = claim[0]
            if claim[1] != key:
                audit["claim_id"] = claim[1]
        await _stop(
            span, key, "approval_required", "Approval required before runnable execution.", prompt=decision.prompt
        )
        event = ApprovalEvent(
            **card_fields(self, ctx, span),
            approval_id=key,
            metadata={**(decision.metadata or {}), "review": review.record()}
            if review is not None
            else decision.metadata,
            **fields,
        )
        ctx.update_usage("approvals:required", 1)
        return False, event, validated_input

    # Invalid edits must leave the card available for correction and must never create a session grant.
    edits = answer.override_input if isinstance(answer, ApprovalResolution) and answer.approved else None
    if edits:
        validated_input = dict(iter(self.params_model.model_validate({**validated_input, **edits})))

    provider = ctx._tracing_provider
    if provider is not None and (explicit or claim is not None):
        parent = str(ctx.parent_id) if ctx.parent_id else None
        owner, claim_id = claim or (parent, key)
        if not await provider.claim_approval(owner, claim_id, str(ctx.id)):
            audit["claim"] = {"claimed": False, "parent_id": parent}
            await _stop(span, key, "approval_already_claimed", "Approval was already claimed by another resume run.")
            return False, None, validated_input

    if isinstance(answer, Cancel):
        ctx.update_usage("approvals:cancelled", 1)
        audit["cancelled"] = True
        message = answer.reason or "Run cancelled by user."
        await _stop(span, key, "cancelled", message, reason=message)
        return False, None, validated_input

    audit["resolution"] = {name: getattr(answer, name) for name in ApprovalResolution.model_fields}
    if not answer.approved:
        ctx.update_usage("approvals:denied", 1)
        await _stop(span, key, "approval_denied", answer.reason or "Approval denied.", reason=answer.reason)
        return False, None, validated_input

    ctx.update_usage("approvals:approved", 1)
    if explicit and answer.scope == "session":
        if decision.grantable:
            grant = ApprovalGrant(
                key=grant_key,
                key_origin=origin,
                runnable_path=span.path,
                approval_id=key,
                run_id=str(ctx.id),
                granted_at=answer.decided_at or int(time.time() * 1000),
                expires_at=answer.expires_at,
                approver_id=answer.approver_id,
                comment=answer.comment,
            )
            await self._store_approval_grant(ctx, grant)
            ctx.update_usage("approvals:remembered", 1)
        else:
            audit["grant_refused"] = True
            _get_logger().warning(
                "Approval resolution asked for scope='session' on a gate that is not grantable; "
                "approving this call only.",
                runnable_path=span.path,
                approval_id=key,
            )
    if edits:
        span.input = self._redact_validated_input(validated_input)
        span._input_dump = await dump(span.input)
        audit["effective_input"] = span.input
    if route is not None:
        route.approved = True
        span._reapproval = None
    return True, None, validated_input
