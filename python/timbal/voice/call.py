"""What a phone call tells the agent: who is on the line, why we called, and how to report back.

``call_context()`` is the one accessor for every transport:

* platform media: each ``/stream`` turn carries ``context.call_context``;
* runtimes that join LiveKit themselves: the SIP participant's attributes,
  merged with the platform's ``timbal.call_context`` attribute;
* Twilio / Telnyx: the start frame's identity parameters.

The map holds the caller's business ``context`` (values kept as JSON) plus
``call_id``, ``direction``, ``from`` / ``to`` (named by call direction, as in
SIP) and ``user_number`` / ``agent_number`` (the person on the line and our
line, the same in both directions). Prompts should use ``user_number`` and
``agent_number`` so they never branch on direction.

When the call was started with an outcome schema, the agent gets a
``report_call_outcome`` tool whose parameters are that schema.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from pydantic import BaseModel

from ..core.voice_context import CALL_TOKEN_HEADER, CURRENT_VOICE_SESSION, CallControl, get_call_control
from ..state import get_parent_call_id, get_run_context

logger = structlog.get_logger("timbal.voice.call")

REPORT_CALL_OUTCOME = "report_call_outcome"
_REPORT_UNAVAILABLE = "Reporting is not available for this call. Do not report again; continue the conversation."

REPORT_CALL_OUTCOME_DESCRIPTION = (
    "Report the outcome of this phone call in the required structure. "
    "Call it as soon as the outcome is clear and BEFORE saying goodbye, hanging up or transferring: "
    "reports only count until shortly after the line closes, and without one the result is 'unavailable'. "
    "If the report is rejected, correct the listed fields and call it again. "
    "A later report replaces an earlier one."
)


def call_context() -> dict[str, Any]:
    """The current call's context, or ``{}`` outside a phone call.

    Safe to call from a callable ``system_prompt``, a tool, or a hook.
    """
    ctx = get_run_context()
    if ctx is not None:
        extra = getattr(ctx, "call_context", None)
        if isinstance(extra, dict):
            return dict(extra)
    session = CURRENT_VOICE_SESSION.get()
    if session is not None:
        stored = getattr(session, "call_context", None)
        if isinstance(stored, dict) and stored:
            return dict(stored)
    return {}


def _owns_outcome(agent: Any, session: Any) -> bool:
    """Select one reporter from the endpoint definition, independent of branch execution order."""
    if session is not None:
        return getattr(session, "agent", None) is agent
    ctx = get_run_context()
    root = ctx.root_span() if ctx is not None else None
    if root is None:  # Tool resolution before the first turn.
        return "." not in agent._path
    if root.runnable is agent:
        return True

    from ..core import Agent, Workflow

    workflow = root.runnable
    if not isinstance(workflow, Workflow) or get_parent_call_id() != root.call_id:
        return False
    if workflow.call_outcome_agent is not None:
        return workflow._steps.get(workflow.call_outcome_agent) is agent
    return workflow._steps.get(agent.name) is agent and not any(
        isinstance(step, Agent) and step is not agent for step in workflow._steps.values()
    )


def current_call_control(agent: Any = None) -> CallControl | None:
    """Return the call handle, optionally restricted to its reporting agent."""
    session = CURRENT_VOICE_SESSION.get()
    if agent is not None and not _owns_outcome(agent, session):
        return None
    return get_call_control() or getattr(session, "call_control", None)


def _outcome_client() -> Any:
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(10.0))


async def _post_outcome(control: CallControl, outcome: dict[str, Any]) -> str:
    import httpx

    url = f"{control.url.rstrip('/')}/result"
    headers = {CALL_TOKEN_HEADER: control.token}
    if not url.lower().startswith(("https://", "http://")):
        from ..platform.utils import _resolve_url_and_headers

        try:
            url, headers = _resolve_url_and_headers(None, url.lstrip("/"), headers)
        except ValueError:
            logger.warning("voice_call_outcome_missing_platform_config")
            return _REPORT_UNAVAILABLE
    try:
        async with _outcome_client() as client:
            response = await client.post(url, headers=headers, json={"outcome": outcome})
    except httpx.HTTPError as exc:
        logger.warning("voice_call_outcome_unreachable", error=type(exc).__name__)
        return "The outcome could not be sent right now. Try report_call_outcome once more."
    status = response.status_code
    if 200 <= status < 300:
        return "Outcome recorded."
    detail = _error_detail(response)
    if status == 422:
        return f"The outcome was rejected. Fix these fields and call report_call_outcome again: {detail}"
    if status == 409:
        return "The call result is already final. Do not report again."
    if status in (401, 403):
        logger.warning("voice_call_outcome_forbidden", status=status)
        return _REPORT_UNAVAILABLE
    logger.warning("voice_call_outcome_failed", status=status)
    return f"The outcome could not be recorded ({status}). Try report_call_outcome once more."


def _error_detail(response: Any) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(body, dict):
        for key in ("message", "error", "detail"):
            value = body.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, list):
                return "; ".join(str(item) for item in value)
    return json.dumps(body)[:500]


class ReportCallOutcomeParams(BaseModel, extra="allow"):
    """All calls accept keyword arguments. The platform validates each call against its own schema."""


def report_call_outcome_tool(control: CallControl) -> Any:
    """A tool whose parameters are the call's outcome schema; it posts the report to the platform."""
    from ..core.tool import Tool

    async def report_call_outcome(**outcome: Any) -> str:
        return await _post_outcome(control, outcome)

    tool = Tool(
        name=REPORT_CALL_OUTCOME,
        description=REPORT_CALL_OUTCOME_DESCRIPTION,
        handler=report_call_outcome,
    )
    tool.__dict__["params_model"] = ReportCallOutcomeParams
    schema = dict(control.outcome_schema or {})
    schema.setdefault("properties", {})
    tool.__dict__["params_model_schema"] = schema
    return tool
