"""Call control and the live voice session, available without importing ``timbal.voice``.

``timbal.voice.session`` sets it for everything a running call starts (its turns, their tools, tasks
spawned from either). Core code checks it first, so a run outside a call pays one ``ContextVar.get``.
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Mapping
from hashlib import blake2b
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


# A remote agent gets no call-ended event. Keep refusals for this process's lifetime
# so another call can't evict a live one. Retain only a fixed-size fingerprint per call.
_REFUSED_CALLS: set[bytes] = set()


def _call_key(url: str) -> bytes:
    return blake2b(url.encode(), digest_size=16).digest()


def note_recording_refused(control: CallControl) -> None:
    _REFUSED_CALLS.add(_call_key(control.url))


def recording_refused() -> bool:
    """Whether what runs here belongs to a call whose caller refused to be recorded (``refuse_recording()``)."""
    if (session := CURRENT_VOICE_SESSION.get()) is not None:
        return getattr(session, "recording_refused", False)
    context = get_run_context() if _REFUSED_CALLS else None
    while context is not None:
        # Logging needs the call identity, without parsing the outcome schema on every event.
        address = _call_address(getattr(context, "call_control", None))
        if address is not None:
            return _call_key(address[0]) in _REFUSED_CALLS
        invoker = context.__dict__.get("_invoker")  # an agent that a tool of the call's agent runs by itself
        context = invoker[0] if invoker else None
    return False


def raw_outcome_schema(control: Any) -> Any:
    """Check for reporting on a wire or session handle before loading voice tools."""
    return control.get("outcome_schema") if isinstance(control, Mapping) else getattr(control, "outcome_schema", None)


def _call_address(raw: Any) -> tuple[str, str] | None:
    if raw is None:
        return None
    if isinstance(raw, CallControl):
        return raw.url, raw.token
    if isinstance(raw, Mapping):
        url, token = raw.get("url"), raw.get("token")
    else:
        url, token = getattr(raw, "url", None), getattr(raw, "token", None)
    if isinstance(url, str) and url.strip() and isinstance(token, str) and token.strip():
        return url.strip(), token.strip()
    return None


def get_call_control(run_context: Any = None) -> CallControl | None:
    """The current phone call's control handle, from the run context's ``call_control``. None off a phone call.

    The platform puts ``{"url": ..., "token": ...}`` there for each turn of a call whose audio it runs.
    """
    ctx = run_context if run_context is not None else get_run_context()
    raw = getattr(ctx, "call_control", None) if ctx is not None else None
    if isinstance(raw, CallControl):
        return raw
    if (address := _call_address(raw)) is not None:
        url, token = address
        schema = raw_outcome_schema(raw)
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except ValueError:
                schema = None
        return CallControl(url=url, token=token, outcome_schema=schema if isinstance(schema, dict) else None)
    return None
