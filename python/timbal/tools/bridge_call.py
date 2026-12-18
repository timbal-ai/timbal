"""Hand a live phone call to a person while the platform stays in the call.

``BridgeCall`` dials a person (an operator's desk, an internal extension) and,
once they answer, hands the caller over to them. Unlike a cold transfer
(``transfer_call``), the call never leaves the platform: the caller's carrier
doesn't have to accept a transfer, and the person can be anything the call's
outbound trunk reaches.

It works on phone calls whose audio the platform runs. The platform gives each
of the agent's turns a call-scoped handle on the run context
(:func:`get_call_control`), and the tool asks the platform's ``bridge``
operation under it. The model picks one of the destinations configured here by
name, and never dials a number of its own::

    from timbal import Agent
    from timbal.tools import BridgeCall

    agent = Agent(
        name="reception",
        model="...",
        tools=[
            BridgeCall(destinations={
                "operator": {"to": "<extension>", "trunk_id": 1, "ringing_timeout_secs": 20,
                             "description": "the operator on duty"},
            }),
        ],
    )

The tool's result tells the model what happened (:data:`OUTCOMES`). After
``bridged``, ``call_ended`` or ``unresolved`` the agent must say nothing more:
the voice session recognizes the tool by its name (:data:`BRIDGE_TOOL_NAME`)
and stops the agent itself, even where it only sees the agent's events.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field

from ..core.tool import Tool
from ..state import get_run_context

logger = structlog.get_logger("timbal.tools.bridge_call")

#: The tool's name. The voice session recognizes the tool by it: on a call
#: whose audio the platform runs, the session sees only the agent's events.
BRIDGE_TOOL_NAME = "bridge_call"

#: Outcomes after which the agent is out of the call, or may be: it must say
#: nothing more.
HANDOVER_STATUSES = frozenset({"bridged", "call_ended", "unresolved"})

#: The longest ring the platform accepts.
MAX_RINGING_SECS = 60
#: The platform answers once the dial has settled: the ring, then up to this.
SETTLE_SECS = 20
#: The longest a bridge can keep the agent's turn waiting.
MAX_BRIDGE_SECS = MAX_RINGING_SECS + SETTLE_SECS

#: Header carrying the call-scoped token, as for the other call controls.
CALL_TOKEN_HEADER = "X-Timbal-Sip-Call-Token"

#: What each outcome means, as the model is told.
OUTCOMES: dict[str, str] = {
    "bridged": "The caller is now talking to {who}. You are no longer in the call: say nothing more.",
    "no_answer": "Nobody answered at {who}. The caller is still with you: tell them, and help another way.",
    "busy": "{who} is busy or rejected the call. The caller is still with you: tell them, and help another way.",
    "failed": "{who} could not be reached. The caller is still with you: tell them, and help another way.",
    "call_ended": "The caller hung up. Say nothing more.",
    "unresolved": (
        "It is not known yet whether the caller was passed to {who}. Someone else may be on the line: say nothing more."
    ),
    "unavailable": (
        "Passing the caller to a person is not available on this call. The caller is still with you: help another way."
    ),
}


class CallControl(BaseModel):
    """The call-scoped handle the platform gives a phone call's turns: where to ask, and the token to ask with."""

    model_config = ConfigDict(frozen=True)

    url: str
    token: str = Field(repr=False)


def get_call_control(run_context: Any = None) -> CallControl | None:
    """The current phone call's control handle, from the run context's ``call_control``. None off a phone call.

    The platform puts ``{"url": ..., "token": ...}`` there for each turn of a call whose audio it runs.
    """
    ctx = run_context if run_context is not None else get_run_context()
    raw = getattr(ctx, "call_control", None) if ctx is not None else None
    if isinstance(raw, CallControl):
        return raw
    if isinstance(raw, Mapping):
        url, token = raw.get("url"), raw.get("token")
    else:
        url, token = getattr(raw, "url", None), getattr(raw, "token", None)
    if isinstance(url, str) and url.strip() and isinstance(token, str) and token.strip():
        return CallControl(url=url.strip(), token=token.strip())
    return None


def handover_status(output: Any) -> str | None:
    """The outcome a ``bridge_call`` result reports when it means the agent must say nothing more, else None."""
    if isinstance(output, Mapping):
        status = output.get("status")
    elif hasattr(output, "status"):
        status = output.status
    else:
        return None
    # A remote tool can bypass _ask_platform. An unrecognized outcome is no assurance that the line is free.
    if not isinstance(status, str) or status not in OUTCOMES:
        return "unresolved"
    return status if status in HANDOVER_STATUSES else None


class BridgeDestination(BaseModel):
    """Someone the agent may hand the caller to."""

    model_config = ConfigDict(extra="forbid")

    to: str = Field(min_length=1, description="An E.164 number, or one of the outbound trunk's internal extensions.")
    trunk_id: int | None = Field(
        default=None, description="The outbound trunk to dial through. None: the account's only ready one."
    )
    ringing_timeout_secs: int = Field(default=30, ge=5, le=MAX_RINGING_SECS, description="How long to let it ring.")
    description: str | None = Field(default=None, description="Who this is, as the model is told.")


def _http_client(timeout_secs: float) -> Any:
    """The HTTP client for one request. Its own function so tests can replace it."""
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_secs, connect=5.0))


async def _ask_platform(control: CallControl, body: dict[str, Any], timeout_secs: float) -> dict[str, Any]:
    """POST the bridge and read how it ended. Never raises: every failure is an outcome.

    Once the request may have reached the platform, a failure is ``unresolved``: the dial may be under way, and
    asking again would dial twice.
    """
    import httpx

    url = f"{control.url.rstrip('/')}/bridge"
    try:
        async with _http_client(timeout_secs) as client:
            response = await client.post(url, json=body, headers={CALL_TOKEN_HEADER: control.token})
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
        return {"status": "failed", "detail": f"the platform could not be reached: {type(e).__name__}"}
    except httpx.HTTPError as e:
        return {"status": "unresolved", "detail": f"no answer from the platform: {type(e).__name__}"}

    if response.status_code == 200:
        try:
            answer = response.json()
        except ValueError:
            answer = None
        status = answer.get("status") if isinstance(answer, dict) else None
        if not isinstance(status, str) or status not in OUTCOMES or status == "unavailable":
            return {"status": "unresolved", "detail": "the platform's answer could not be read"}
        outcome: dict[str, Any] = {"status": status}
        if isinstance(answer.get("sip_status_code"), int):
            outcome["sip_status_code"] = answer["sip_status_code"]
        if isinstance(answer.get("detail"), str):
            outcome["detail"] = answer["detail"]
        return outcome
    if not 400 <= response.status_code < 500:
        # Only a refusal rules out a dial. A 202 may still be ringing and a 204 gives no final outcome.
        return {"status": "unresolved", "detail": f"the platform answered {response.status_code}"}
    # Refused before any dial: not available on this call (409), or a configuration the platform does not accept.
    if response.status_code != 409:
        logger.error(
            "bridge_call_refused",
            status_code=response.status_code,
            detail=response.text[:300],
            hint="check the destination's 'to', 'trunk_id' and 'ringing_timeout_secs'",
        )
    return {"status": "unavailable", "detail": f"the platform answered {response.status_code}"}


class BridgeCall(Tool):
    """Hand the phone caller to one of the configured destinations, staying in the call.

    ``destinations`` maps the names the model may choose from to :class:`BridgeDestination` settings (or dicts of
    them). On any call but a phone call whose audio the platform runs, the tool answers ``unavailable`` without a
    request.
    """

    def __init__(self, destinations: Mapping[str, BridgeDestination | Mapping[str, Any]], **kwargs: Any) -> None:
        if not destinations:
            raise ValueError("BridgeCall needs at least one destination")
        resolved = {
            str(name): value if isinstance(value, BridgeDestination) else BridgeDestination.model_validate(value)
            for name, value in destinations.items()
        }
        if any(not name.strip() for name in resolved):
            raise ValueError("BridgeCall destination names must not be empty")
        names = tuple(resolved)

        async def _bridge_call(destination: str, reason: str | None = None) -> dict[str, Any]:
            """Hand the phone caller over to a person, and stay in the call while it rings.

            Tell the caller you are putting them through before you call this. Afterwards, follow the result's
            ``message``.

            Args:
                destination: Who to hand the caller to.
                reason: Why, in a few words, for the record.
            """
            target = resolved.get(destination)
            if target is None:
                outcome: dict[str, Any] = {"status": "unavailable", "detail": f"unknown destination {destination!r}"}
            elif (control := get_call_control()) is None:
                outcome = {"status": "unavailable", "detail": "not a phone call the platform runs"}
            else:
                body: dict[str, Any] = {"to": target.to, "ringing_timeout_secs": target.ringing_timeout_secs}
                if target.trunk_id is not None:
                    body["trunk_id"] = target.trunk_id
                outcome = await _ask_platform(control, body, target.ringing_timeout_secs + SETTLE_SECS)
            who = (target.description if target is not None else None) or destination
            logger.info(
                "bridge_call",
                destination=destination,
                status=outcome["status"],
                sip_status_code=outcome.get("sip_status_code"),
                reason=reason,
            )
            return {**outcome, "destination": destination, "message": OUTCOMES[outcome["status"]].format(who=who)}

        # The model chooses among the configured names, never a number of its own.
        _bridge_call.__annotations__ = {
            "destination": Literal[names],  # type: ignore[valid-type]
            "reason": str | None,
            "return": dict[str, Any],
        }
        listed = "\n".join(
            f"- {name}: {target.description}" if target.description else f"- {name}"
            for name, target in resolved.items()
        )
        kwargs.setdefault("interruption_mode", "disable_during_tool")
        super().__init__(
            name=BRIDGE_TOOL_NAME,
            description=(
                "Hand the phone caller over to a person, staying in the call. Tell the caller you are putting "
                "them through first. When it ends, follow the result's message: after 'bridged', 'call_ended' "
                f"or 'unresolved' say nothing more.\nDestinations:\n{listed}"
            ),
            handler=_bridge_call,
            **kwargs,
        )
