"""Carries out what an agent in another process asks of its call's session (``timbal.voice.remote_session``).

The platform passes each request on as a LiveKit RPC to the participant that runs the session. Anybody in the room can
send one, so each carries the token of the call, which only the platform and the agent have.
"""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import Callable
from typing import Any

import structlog

logger = structlog.get_logger("timbal.server.session_requests")

SESSION_RPC_METHOD = "timbal.voice.session"

#: Each method's arguments and their types. All of them may be left out, except ``notify``'s text. A request also has a
#: ``request_id``: with the same one, it is the same request.
_ARGUMENTS: dict[str, dict[str, tuple[type, ...]]] = {
    "commit_hangup": {"call_ids": (list,), "run_id": (str,)},
    "end_call": {"grace_secs": (int, float), "call_ids": (list,), "run_id": (str,)},
    "notify": {"text": (str,), "key": (str,), "announce": (str,)},
    "set_language": {"language": (str,)},
}

#: How long a request is waited for before it is answered ``{"pending": True}``, to be asked for again. LiveKit delivers
#: an RPC a second time after 3 s without an answer, and gives up after 15 s, whatever it was asked for. A goodbye with
#: its quiet window can take longer than that.
_HOLD_SECS = 2.0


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
    if not isinstance(args.get("request_id"), str) or not args["request_id"]:
        return _refused("invalid", "a request needs a request_id")
    for name, value in args.items():
        if name == "request_id":
            continue
        types = _ARGUMENTS[method].get(name)
        if types is None:
            return _refused("invalid", f"{method} takes no {name!r}")
        if isinstance(value, bool) or not isinstance(value, types):
            return _refused("invalid", f"{method}: {name!r} has the wrong type")
    if method == "notify" and not str(args.get("text") or "").strip():
        return _refused("invalid", "notify needs a text")
    return method, args


def _note_hangup_asked(session: Any, call_ids: list[Any]) -> None:
    """These tool calls decide on their hang-up themselves: a platform that hangs up when a tool named ``end_call``
    succeeds must not for them, since the tool also succeeds when the caller chose to stay."""
    session.hangup_call_ids = getattr(session, "hangup_call_ids", frozenset()) | {str(call_id) for call_id in call_ids}


def _cut_with_the_turn(session: Any, run_id: str) -> None:
    """Cut the current task when the caller cuts the turn that asked, as a tool of that turn is in the same process.

    ``commit_hangup`` may be saying a goodbye of its own, which must not come out after the reply that follows. A turn
    that just ends cuts nothing: a job it left behind may have asked.
    """
    turn, task = getattr(session, "_current_turn_task", None), asyncio.current_task()
    if turn is not None and task is not None and not turn.done():
        turn.add_done_callback(lambda _turn: task.cancel() if session.superseded(run_id) else None)


async def answer_session_request(session: Any, raw: Any, *, token: str) -> dict[str, Any]:
    """``{"result": ...}``, or ``{"error": {"code", "message"}}`` with ``forbidden``, ``invalid``, ``unsupported``,
    ``closed`` or ``failed``. Never raises.

    The result is ``{"pending": True}`` while the session is still at it: the same request again waits for that one.
    """
    request = _read(raw, token)
    if isinstance(request, dict):
        return request
    method, args = request
    request_id = args.pop("request_id")
    started: dict[str, asyncio.Task[dict[str, Any]]] = {}
    if session is not None:
        started = session.__dict__.setdefault("_remote_requests", {})
    task = started.get(request_id)
    if task is None:
        if session is None or getattr(session, "closed", False):
            return _refused("closed", "the call has ended")
        if getattr(session, method, None) is None:
            return _refused("unsupported", f"this call's session has no {method}")
        logger.info("voice_session_request", method=method)
        task = asyncio.create_task(_carry_out(session, method, args), name=f"voice-remote-{method}")
        started[request_id] = task
    await asyncio.wait({task}, timeout=_HOLD_SECS)
    if not task.done():
        return {"result": {"pending": True}}
    if task.cancelled():
        # The caller spoke over the goodbye, so nobody hangs up. Anything else is only cut when the call ends.
        return {"result": False} if method == "commit_hangup" else _refused("closed", "the call has ended")
    return task.result()


async def _carry_out(session: Any, method: str, args: dict[str, Any]) -> dict[str, Any]:
    run = getattr(session, method)
    call_ids, run_id = args.pop("call_ids", []), args.pop("run_id", None)
    try:
        if method in ("commit_hangup", "end_call") and run_id is not None:
            if session.superseded(run_id):
                # It was on its way while the caller went on: here, their words would have called it off.
                logger.info("voice_session_request_late", method=method, run_id=run_id)
                _note_hangup_asked(session, call_ids)
                return {"result": False if method == "commit_hangup" else None}
            if method == "commit_hangup":
                _cut_with_the_turn(session, run_id)
        if method == "end_call":
            run(**args)
            _note_hangup_asked(session, call_ids)
            return {"result": None}
        if method == "notify":
            event = await run(args.pop("text"), **args)
            return {"result": {"id": getattr(event, "id", None), "key": getattr(event, "key", None)}}
        if method == "set_language":
            applied = bool(await run(args.get("language") or None))
            # The platform tells the agent's process to answer in it from the next turn on.
            session.language_requests = getattr(session, "language_requests", 0) + 1
            return {"result": applied}
        _note_hangup_asked(session, call_ids)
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
