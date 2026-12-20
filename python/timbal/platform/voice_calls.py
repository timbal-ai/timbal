"""Outbound voice calls placed through the Timbal platform.

A workflow (or an agent) asks the platform to dial someone through a voice
workforce, hands it the business context the agent needs before its first
turn, and later receives the call's result::

    from timbal.platform.voice_calls import start_voice_call, wait_for_voice_call

    call = await start_voice_call(
        workforce="receptionist",
        to=customer.phone,
        context={"customer_name": customer.name, "appointment": {"at": appt.at}},
        outcome=AppointmentOutcome,
        idempotency_key=f"appt:{appt.id}:reminder",
    )
    result = await wait_for_voice_call(call)
    if result.outcome_status == "reported" and result.outcome.outcome == "confirmed":
        ...

``wait_for_voice_call`` suspends the run with ``suspend(..., kind="voice_call")``
until the platform resumes it with the final call view, so no worker or HTTP
request is held open while the phone rings.

Carrier credentials, dial policy, authorization and billing stay on the
platform. This module only speaks the platform contract:

* ``POST /orgs/{org}/projects/{project}/workforce/{workforce}/voice/calls``
* ``GET  /orgs/{org}/projects/{project}/workforce/{workforce}/voice/calls/{id}``
* ``POST /orgs/{org}/projects/{project}/workforce/{workforce}/voice/calls/{id}/cancel``
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError
from pydantic_core import to_jsonable_python

from ..errors import PlatformError, Suspend
from ..state import _UNANSWERED, _resume_answer, get_or_create_run_context, get_run_context
from .utils import _request

logger = structlog.get_logger("timbal.platform.voice_calls")

VOICE_CALL_KIND = "voice_call"
"""``suspend()`` kind for a wait on a call. The platform resumes these, not a human."""

RESERVED_CONTEXT_KEYS = frozenset({"call_id", "direction", "from", "to", "user_number", "agent_number"})
"""Keys the platform writes into the agent's call context. A caller may not send them."""

MAX_CONTEXT_KEYS = 64
MAX_JSON_BYTES = 16 * 1024

_CONTEXT_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class VoiceCallError(PlatformError):
    """A call could not be started, read or cancelled."""


class VoiceCallsUnavailable(VoiceCallError):
    """The platform cannot place outbound calls for this project (disabled, or too old)."""


class IdempotencyKeyReused(VoiceCallError):
    """The idempotency key was already used for a different dial."""


class VoiceCall(BaseModel):
    """Handle to a call the platform accepted. Pass it to :func:`wait_for_voice_call`."""

    model_config = ConfigDict(extra="allow")

    id: str
    status: str
    workforce: str
    org_id: str
    project_id: str
    rev: str | None = None
    idempotency_key: str
    replayed: bool = False
    """True when the platform (or the parent run) already had this call: nothing was dialed."""

    _outcome_model: type[BaseModel] | None = PrivateAttr(default=None)


class VoiceCallResult(BaseModel):
    """Final state of a call: telephony status and business outcome, kept apart.

    A completed call is not a confirmed outcome. Branch on ``outcome_status``
    first: ``"reported"`` means the agent reported an outcome, ``"unavailable"``
    means none arrived (no answer, hangup before reporting, or the 15 s
    reporting window after hangup closed).
    """

    model_config = ConfigDict(extra="allow")

    id: str
    status: str
    direction: str | None = None
    end_reason: str | None = None
    failure_reason: str | None = None
    sip_status_code: int | None = None
    answered_at: datetime | None = None
    ended_at: datetime | None = None
    outcome_status: Literal["pending", "reported", "unavailable"] = "pending"
    outcome: Any = None
    outcome_reported_at: datetime | None = None
    finalized_at: datetime | None = None
    session_id: str | None = None
    origin: dict[str, Any] | None = None

    @property
    def is_final(self) -> bool:
        return self.finalized_at is not None and self.outcome_status != "pending"


def _subject() -> Any:
    ctx = get_or_create_run_context()
    return ctx.platform_config.subject if ctx.platform_config else None


def _resolve_scope(org_id: str | None, project_id: str | None, rev: str | None) -> tuple[str, str, str | None]:
    """Explicit argument, then the run's platform subject, then ``TIMBAL_*`` env vars."""
    subject = _subject()
    org = org_id or (subject.org_id if subject else None) or os.environ.get("TIMBAL_ORG_ID")
    project = project_id or (subject.project_id if subject else None) or os.environ.get("TIMBAL_PROJECT_ID")
    revision = rev or (subject.rev if subject else None) or os.environ.get("TIMBAL_PROJECT_REV") or None
    if not org:
        raise ValueError("org_id is required. Pass org_id=, run on the platform, or set TIMBAL_ORG_ID.")
    if not project:
        raise ValueError("project_id is required. Pass project_id=, run on the platform, or set TIMBAL_PROJECT_ID.")
    return str(org), str(project), revision


def _calls_path(org: str, project: str, workforce: str) -> str:
    return f"orgs/{org}/projects/{project}/workforce/{workforce}/voice/calls"


def normalize_context(context: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate the per-call business context the way the platform will, and drop nulls."""
    if context is None:
        return None
    if not isinstance(context, dict):
        raise ValueError("context must be a JSON object.")
    cleaned = {key: value for key, value in context.items() if value is not None}
    for key in cleaned:
        if not isinstance(key, str) or not _CONTEXT_KEY.match(key):
            raise ValueError(f"context key {key!r} must be identifier-like (letters, digits, underscore).")
        if key in RESERVED_CONTEXT_KEYS:
            raise ValueError(f"context key {key!r} is reserved: the platform sets it on every call.")
    if len(cleaned) > MAX_CONTEXT_KEYS:
        raise ValueError(f"context has {len(cleaned)} keys; at most {MAX_CONTEXT_KEYS} are allowed.")
    encoded = json.dumps(cleaned, separators=(",", ":"), default=str).encode()
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError(f"context is larger than {MAX_JSON_BYTES} bytes once serialized.")
    return json.loads(encoded)


def _external_refs(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#"):
            found.append(ref)
        for value in node.values():
            found.extend(_external_refs(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_external_refs(value))
    return found


def outcome_schema_for(outcome: type[BaseModel] | dict[str, Any] | None) -> dict[str, Any] | None:
    """JSON Schema for ``outcome=``: a Pydantic model or a schema dict with ``"type": "object"``."""
    if outcome is None:
        return None
    if isinstance(outcome, type) and issubclass(outcome, BaseModel):
        schema = outcome.model_json_schema()
    elif isinstance(outcome, dict):
        schema = outcome
    else:
        raise TypeError("outcome must be a Pydantic model class or a JSON Schema dict.")
    if schema.get("type") != "object":
        raise ValueError('outcome schema must have "type": "object".')
    encoded = json.dumps(schema, separators=(",", ":")).encode()
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError(f"outcome schema is larger than {MAX_JSON_BYTES} bytes once serialized.")
    _check_schema(encoded)
    return schema


@lru_cache(maxsize=32)
def _check_schema(encoded: bytes) -> None:
    """Validate a schema once per distinct JSON value. Never cache call inputs or results."""
    schema = json.loads(encoded)
    external = _external_refs(schema)
    if external:
        raise ValueError(f"outcome schema may only reference itself; found {external[0]!r}.")
    try:
        import jsonschema
    except ImportError:
        return
    validator = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    try:
        validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        raise ValueError(f"outcome schema is not a valid JSON Schema: {exc.message}") from exc


def _replay(ctx: Any, span: Any, key: str) -> dict[str, Any] | None:
    """Only the previous pause can supply a replay. New calls still use platform idempotency."""
    if not ctx.parent_id:
        return None
    origin, previous = ctx._pause_for_root()
    if not origin:
        if ctx._resume_values or not ctx._parent_state_known():
            raise VoiceCallError("Cannot verify the parent pause. Nothing was dialled. Retry with a readable parent.")
        return None
    if previous is None:
        raise VoiceCallError("The stored voice pause has changed. Nothing was dialled.")
    if key not in previous:
        return None
    owners, record = previous[key]
    if span.parent_call_id is not None:
        _remember_call(ctx, span, key, record, owners)
    return record


def _remember_call(ctx: Any, span: Any, key: str, record: dict, previous_owners: list[str] | None = None) -> None:
    # Siblings can share one business key. Step names survive a resume.
    while span.parent_call_id is not None and span.parent_call_id != ctx._trace._root_call_id:
        span = ctx.parent_of(span)
    owner = span.runnable.name
    if previous_owners and owner in previous_owners:
        return
    calls = ctx.__dict__.setdefault("_voice_pause", {})
    owners = calls[key][0] if key in calls else previous_owners or []
    if owner not in owners:
        owners = [*owners, owner]
    calls[key] = [owners, record]


def _current_span() -> Any:
    ctx = get_run_context()
    if ctx is None:
        return None
    try:
        return ctx.current_span()
    except RuntimeError:
        return None


async def default_idempotency_key(attempt: int = 0) -> str:
    """``sha256(root run id, span path, tool call id or occurrence, attempt)``.

    Stable across resume and retries of the same handler, distinct for each
    call site and for each call the same site makes in one run.
    """
    ctx = get_or_create_run_context()
    span = _current_span()
    path = span.path if span is not None else ""
    tool_call_id = (span.metadata or {}).get("tool_call_id") if span is not None else None
    counters: dict[str, int] = getattr(ctx, "_voice_call_occurrences", None) or {}
    ctx._voice_call_occurrences = counters
    site = f"{path}\0{tool_call_id or ''}"
    occurrence = counters.get(site, 0)
    counters[site] = occurrence + 1
    origin = ctx._pause_for_root()[0] if span is not None else None
    raw = "\0".join([origin or ctx.id, path, tool_call_id or "", str(occurrence), str(attempt)])
    return hashlib.sha256(raw.encode()).hexdigest()


def _normalize_trunk_id(trunk_id: int | str | None) -> int | None:
    if trunk_id is None:
        return None
    if isinstance(trunk_id, bool):
        raise ValueError("trunk_id must be an integer.")
    if isinstance(trunk_id, int):
        return trunk_id
    if isinstance(trunk_id, str):
        stripped = trunk_id.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError(f"trunk_id must be an integer, got {trunk_id!r}.") from exc
    raise ValueError(f"trunk_id must be an integer, got {trunk_id!r}.")


def _dial_fingerprint(
    workforce: str,
    explicit_rev: str | None,
    to: str,
    from_number: str | None,
    trunk_id: int | None,
    greeting: str | None,
) -> list[Any]:
    """Dial identity checked on parent-trace replay.

    Matches the platform's ``OutboundFingerprint``: ``context`` and
    ``outcome_schema`` are intentionally excluded so a handler that re-executes
    from the top on resume and rebuilds dynamic context fields (such as
    timestamps) does not trigger a false ``IdempotencyKeyReused``. Only an
    explicitly passed ``rev=`` is pinned so an ambient project revision change
    between the initial run and a resume does not break replay.
    """
    return [
        workforce,
        explicit_rev or None,
        to,
        from_number or None,
        trunk_id,
        greeting or None,
    ]


def _scoped(org: str, project: str, key: str) -> str:
    """Calls in another org or project never match."""
    return f"{org}/{project}/{key}"


def _platform_error(exc: PlatformError, action: str, *, starting: bool = False) -> VoiceCallError:
    status = getattr(exc, "status_code", None)
    text = str(exc)
    if status == 422 and "IDEMPOTENCY_KEY_REUSED" in text:
        return IdempotencyKeyReused(
            f"{action}: the idempotency key was already used for a different dial "
            "(workforce, rev, to, from, trunk or greeting). Use a new key or bump attempt=.\n" + text,
            status_code=status,
        )
    if status == 501 or (status == 409 and "not enabled" in text.lower()) or (starting and status == 404):
        return VoiceCallsUnavailable(
            f"{action}: outbound voice calls are not available here.\n{text}", status_code=status
        )
    return VoiceCallError(f"{action}:\n{text}", status_code=status)


async def start_voice_call(
    workforce: str,
    to: str,
    *,
    context: dict[str, Any] | None = None,
    outcome: type[BaseModel] | dict[str, Any] | None = None,
    greeting: str | None = None,
    from_number: str | None = None,
    trunk_id: int | str | None = None,
    idempotency_key: str | None = None,
    attempt: int = 0,
    rev: str | None = None,
    org_id: str | None = None,
    project_id: str | None = None,
) -> VoiceCall:
    """Ask the platform to dial ``to`` through the voice workforce ``workforce``.

    Returns as soon as the platform accepts the call. ``context`` reaches the
    agent before its first turn (read it with :func:`timbal.voice.call_context`);
    ``greeting`` only replaces the spoken opener. ``outcome`` (a Pydantic model or
    a JSON Schema) gives the agent a ``report_call_outcome`` tool and types the
    result.

    Idempotent: the same ``idempotency_key`` never dials twice. The default key
    is stable across retries and resume of the same handler. Pass a business key
    (``f"appt:{appt.id}:reminder"``) when duplicate triggers start separate runs,
    and a new key or ``attempt=`` to redial on purpose.
    """
    if not workforce:
        raise ValueError("workforce is required.")
    if not to:
        raise ValueError("to is required.")
    org, project, revision = _resolve_scope(org_id, project_id, rev)
    trunk = _normalize_trunk_id(trunk_id)
    outcome_model = outcome if isinstance(outcome, type) and issubclass(outcome, BaseModel) else None
    key = idempotency_key or await default_idempotency_key(attempt)
    fingerprint = _dial_fingerprint(workforce, rev, to, from_number, trunk, greeting)

    ctx = get_or_create_run_context()
    span = _current_span()
    record_key = "start:" + _scoped(org, project, key)
    if span is not None and (prior := _replay(ctx, span, record_key)) is not None:
        if prior["fingerprint"] != fingerprint:
            raise IdempotencyKeyReused(
                "Starting the voice call failed: the idempotency key was already used for a different dial "
                "(workforce, rev, to, from, trunk or greeting). Use a new key or bump attempt=.",
                status_code=422,
            )
        call = VoiceCall.model_validate(prior["call"])
        call.replayed = True
        call._outcome_model = outcome_model
        return call

    # Only a new start needs a request body. A replay already has the accepted call and its schema.
    body_context = normalize_context(context)
    schema = outcome_schema_for(outcome)
    body: dict[str, Any] = {"to": to}
    if from_number:
        body["from_number"] = from_number
    if trunk is not None:
        body["trunk_id"] = trunk
    if greeting:
        body["greeting"] = greeting
    if body_context:
        body["context"] = body_context
    if schema is not None:
        body["outcome_schema"] = schema
    subject = _subject()
    app_id = (subject.app_id if subject else None) or os.environ.get("TIMBAL_APP_ID")
    origin = {"run_id": ctx.id, **({"app_id": app_id} if app_id else {})}
    body["origin"] = origin

    params = {"rev": revision} if revision else None
    try:
        res = await _request(
            "POST",
            _calls_path(org, project, workforce),
            headers={"Idempotency-Key": key},
            params=params,
            json=body,
        )
    except PlatformError as exc:
        raise _platform_error(exc, "Starting the voice call failed", starting=True) from exc
    view = res.json()
    if not isinstance(view, dict) or not view.get("id"):
        raise VoiceCallError("Starting the voice call failed: the platform returned no call id.")
    if "outcome_status" not in view:
        raise VoiceCallsUnavailable(
            "The platform accepted the call but predates call results (no outcome_status), "
            "so a wait would never resume. Upgrade the platform before using wait_for_voice_call."
        )
    replayed = str(res.headers.get("idempotent-replayed", "")).lower() == "true"
    call = VoiceCall(
        id=str(view["id"]),
        status=str(view.get("status") or "queued"),
        workforce=workforce,
        org_id=org,
        project_id=project,
        rev=revision,
        idempotency_key=key,
        replayed=replayed,
    )
    call._outcome_model = outcome_model
    if span is not None:
        record = {"call": call.model_dump(exclude={"replayed"}), "fingerprint": fingerprint}
        _remember_call(ctx, span, record_key, record)
    logger.info("voice_call_started", call_id=call.id, workforce=workforce, replayed=replayed)
    return call


def _handle(call: VoiceCall | dict[str, Any]) -> VoiceCall:
    if isinstance(call, VoiceCall):
        return call
    if isinstance(call, dict):
        return VoiceCall.model_validate(call)
    raise TypeError("call must be the VoiceCall returned by start_voice_call (or its dict form).")


def _result(view: Any, call: VoiceCall, outcome_model: type[BaseModel] | None) -> VoiceCallResult:
    if not isinstance(view, dict):
        raise VoiceCallError(f"The call view for {call.id} is not an object.")
    if str(view.get("id")) != call.id:
        raise VoiceCallError(f"Received the result of call {view.get('id')!r} while waiting for {call.id!r}.")
    result = VoiceCallResult.model_validate(view)
    if outcome_model is not None and result.outcome_status == "reported":
        try:
            # User validators may edit the input in place. Keep the platform response intact for replay.
            result.outcome = outcome_model.model_validate(deepcopy(result.outcome))
        except ValidationError as exc:
            raise VoiceCallError(
                f"Call {call.id} reported an outcome that does not match {outcome_model.__name__}: {exc}"
            ) from exc
    return result


async def _read_view(handle: VoiceCall) -> dict[str, Any]:
    params = {"rev": handle.rev} if handle.rev else None
    try:
        res = await _request(
            "GET",
            f"{_calls_path(handle.org_id, handle.project_id, handle.workforce)}/{handle.id}",
            params=params,
        )
    except PlatformError as exc:
        raise _platform_error(exc, f"Reading voice call {handle.id} failed") from exc
    return res.json()


async def get_voice_call(
    call: VoiceCall | dict[str, Any],
    *,
    outcome: type[BaseModel] | None = None,
) -> VoiceCallResult:
    """Read where a call stands now. Does not wait."""
    handle = _handle(call)
    return _result(await _read_view(handle), handle, outcome or handle._outcome_model)


async def cancel_voice_call(call: VoiceCall | dict[str, Any]) -> VoiceCallResult:
    """Cancel a call that has not ended. Does not schedule another one."""
    handle = _handle(call)
    params = {"rev": handle.rev} if handle.rev else None
    try:
        res = await _request(
            "POST",
            f"{_calls_path(handle.org_id, handle.project_id, handle.workforce)}/{handle.id}/cancel",
            params=params,
            json={},
        )
    except PlatformError as exc:
        raise _platform_error(exc, f"Cancelling voice call {handle.id} failed") from exc
    body = res.json() if res.content else {"id": handle.id, "status": "cancelled"}
    return _result(body, handle, handle._outcome_model)


async def wait_for_voice_call(
    call: VoiceCall | dict[str, Any],
    *,
    outcome: type[BaseModel] | None = None,
) -> VoiceCallResult:
    """Wait for the call's final result without holding a worker.

    Returns at once when the call is already final. Otherwise the run suspends
    (status ``cancelled`` / ``input_required``, kind ``"voice_call"``) and the
    platform resumes it with the final call view, which is validated here: a
    result for another call, or one that is not final, is rejected.

    The parked run is found through its trace, so tracing must reach the
    platform. A run with tracing off is never resumed.
    """
    handle = _handle(call)
    model = outcome or handle._outcome_model
    payload = {"call_id": handle.id}
    ctx = get_run_context()
    span = _current_span()
    if ctx is None or span is None:
        result = await get_voice_call(handle, outcome=model)
        if not result.is_final:
            raise RuntimeError("Waiting for an unfinished voice call requires a running handler.")
        return result

    def validate(view: Any, *, require_final: bool = True) -> tuple[dict[str, Any], VoiceCallResult]:
        result = _result(view, handle, model)
        if require_final and not result.is_final:
            raise VoiceCallError(f"Resumed with call {handle.id} before its result was final.")
        return view, result

    record_key = "result:" + _scoped(handle.org_id, handle.project_id, handle.id)
    prior = _replay(ctx, span, record_key)
    interaction_id, answer = _resume_answer(ctx, payload, validate)
    if answer is _UNANSWERED:
        # A partial resume may have answered a sibling. Keep the original question pending,
        # even if a status read would now find the call final and skip the claim.
        if ctx.parent_id and ctx._question_origin(interaction_id) is not None:
            raise Suspend(interaction_id, payload, VOICE_CALL_KIND)
        if prior is not None:
            # A caller may mutate the result. Never share the stored view with another resume.
            return validate(to_jsonable_python(prior))[1]
        answer = validate(await _read_view(handle), require_final=False)
    view, result = answer
    if not result.is_final:
        if ctx._tracing_provider is None:
            logger.warning("voice_call_wait_untraced", call_id=handle.id)
        raise Suspend(interaction_id, payload, VOICE_CALL_KIND)
    # Snapshot the wire input. A typed outcome's serializer or aliases can produce a different shape.
    _remember_call(ctx, span, record_key, to_jsonable_python(view))
    return result
