"""Call control and the live voice session, available without importing ``timbal.voice``.

``timbal.voice.session`` sets it for everything a running call starts (its turns, their tools, tasks
spawned from either). Core code checks it first, so a run outside a call pays one ``ContextVar.get``.
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..state import get_run_context

CURRENT_VOICE_SESSION: contextvars.ContextVar[Any] = contextvars.ContextVar("timbal_voice_session", default=None)

CALL_TOKEN_HEADER = "X-Timbal-Sip-Call-Token"


class CallControl(BaseModel):
    """The call-scoped handle the platform gives a phone call's turns: where to ask, and the token to ask with."""

    model_config = ConfigDict(frozen=True)

    url: str
    token: str = Field(repr=False, exclude=True)
    outcome_schema: dict[str, Any] | None = None

    def report_tool(self) -> Any:
        """Create a fresh tool per agent so nesting never mutates a shared tool."""
        if not self.outcome_schema:
            return None
        from ..voice.call import report_call_outcome_tool

        return report_call_outcome_tool(self)


def get_call_control(run_context: Any = None) -> CallControl | None:
    """The current phone call's control handle, from the run context's ``call_control``. None off a phone call.

    The platform puts ``{"url": ..., "token": ...}`` there for each turn of a call whose audio it runs.
    """
    ctx = run_context if run_context is not None else get_run_context()
    raw = getattr(ctx, "call_control", None) if ctx is not None else None
    if isinstance(raw, CallControl):
        return raw
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        url, token, schema = raw.get("url"), raw.get("token"), raw.get("outcome_schema")
    else:
        url, token = getattr(raw, "url", None), getattr(raw, "token", None)
        schema = getattr(raw, "outcome_schema", None)
    if isinstance(url, str) and url.strip() and isinstance(token, str) and token.strip():
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except ValueError:
                schema = None
        return CallControl(
            url=url.strip(), token=token.strip(), outcome_schema=schema if isinstance(schema, dict) else None
        )
    return None
