"""Carries out what an agent in another process asks of its call's session (``timbal.voice.remote_session``).

The platform passes each request on as a LiveKit RPC to the participant that runs the session. Anybody in the room can
send one, so each carries the token of the call, which only the platform and the agent have.
"""

from __future__ import annotations

import hmac
import json
from collections.abc import Callable
from typing import Any

import structlog

logger = structlog.get_logger("timbal.server.session_requests")

SESSION_RPC_METHOD = "timbal.voice.session"

#: Each method's arguments and their types. All of them may be left out, except ``notify``'s text.
_ARGUMENTS: dict[str, dict[str, tuple[type, ...]]] = {
    "commit_hangup": {},
    "end_call": {"grace_secs": (int, float)},
    "notify": {"text": (str,), "key": (str,), "announce": (str,)},
    "set_language": {"language": (str,)},
}


def _refused(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def _read(raw: Any, token: str) -> tuple[str, dict[str, Any]] | dict[str, Any]:
    try:
        request = json.loads(raw)
    except (TypeError, ValueError):
        request = None
    if not isinstance(request, dict):
        return _refused("invalid", "the request is not a JSON object")
    given = request.get("token")
    if not token or not isinstance(given, str) or not hmac.compare_digest(given.encode(), token.encode()):
        logger.warning("voice_session_request_forbidden")
        return _refused("forbidden", "not this call's token")
    method, args = request.get("method"), request.get("args") or {}
    if not isinstance(method, str) or method not in _ARGUMENTS:
        return _refused("unsupported", f"unknown method {method!r}")
    if not isinstance(args, dict):
        return _refused("invalid", "args must be an object")
    for name, value in args.items():
        types = _ARGUMENTS[method].get(name)
        if types is None:
            return _refused("invalid", f"{method} takes no {name!r}")
        if isinstance(value, bool) or not isinstance(value, types):
            return _refused("invalid", f"{method}: {name!r} has the wrong type")
    if method == "notify" and not str(args.get("text") or "").strip():
        return _refused("invalid", "notify needs a text")
    return method, args


def _count_hangup_request(session: Any) -> None:
    """The agent decides on this hang-up itself: a platform that hangs up when a tool named ``end_call`` succeeds must
    not, since the tool also succeeds when the caller chose to stay."""
    session.hangup_requests = getattr(session, "hangup_requests", 0) + 1


async def answer_session_request(session: Any, raw: Any, *, token: str) -> dict[str, Any]:
    """``{"result": ...}``, or ``{"error": {"code", "message"}}`` with ``forbidden``, ``invalid``, ``unsupported``,
    ``closed`` or ``failed``. Never raises."""
    request = _read(raw, token)
    if isinstance(request, dict):
        return request
    method, args = request
    if session is None or getattr(session, "closed", False):
        return _refused("closed", "the call has ended")
    run = getattr(session, method, None)
    if run is None:
        return _refused("unsupported", f"this call's session has no {method}")
    logger.info("voice_session_request", method=method)
    try:
        if method == "end_call":
            run(**args)
            _count_hangup_request(session)
            return {"result": None}
        if method == "notify":
            event = await run(args.pop("text"), **args)
            return {"result": {"id": getattr(event, "id", None), "key": getattr(event, "key", None)}}
        if method == "set_language":
            applied = bool(await run(args.get("language") or None))
            # The platform tells the agent's process to answer in it from the next turn on.
            session.language_requests = getattr(session, "language_requests", 0) + 1
            return {"result": applied}
        _count_hangup_request(session)
        return {"result": bool(await run())}
    except (TypeError, ValueError) as e:
        return _refused("invalid", str(e))
    except Exception as e:  # noqa: BLE001 - a request must not end the call
        if getattr(session, "closed", False):
            return _refused("closed", "the call has ended")
        logger.error("voice_session_request_failed", method=method, error=str(e), exc_info=True)
        return _refused("failed", str(e))


def serve_session_requests(room: Any, session: Callable[[], Any], *, token: str) -> bool:
    """Answer the requests that reach this participant. False when there is no token to check, or no RPC to answer."""
    register = getattr(getattr(room, "local_participant", None), "register_rpc_method", None)
    if not token or register is None:
        return False

    async def answer(invocation: Any) -> str:
        return json.dumps(await answer_session_request(session(), invocation.payload, token=token))

    register(SESSION_RPC_METHOD, answer)
    return True
