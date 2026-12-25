"""The voice session of a call whose audio the platform runs, as the agent's own process sees it.

There the :class:`~timbal.voice.VoiceSession` lives in the platform's process, and the agent only gets the turns. Each
turn of a phone call carries a handle for that one call (:class:`~timbal.core.voice_context.CallControl`), and a
request sent through it is carried out by the real session. ``current_voice_session()`` returns this object in that
case, so a tool is written once and works in both places.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any

import structlog

from ..core.voice_context import CALL_TOKEN_HEADER, CallControl, note_recording_refused
from .config import HANGUP_GRACE_MAX_SECS, normalize_hangup_grace_secs

logger = structlog.get_logger("timbal.voice.remote_session")

#: What the session does for an agent in another process. ``timbal.server.session_requests`` carries them out.
REMOTE_METHODS = ("commit_hangup", "end_call", "notify", "refuse_recording", "set_language")

#: Longer than the platform waits for the session, so that it is the one to say what went wrong.
_TIMEOUT_SECS = 20.0
#: The longest a request can take: a hang-up is decided once the goodbye has played (up to ``END_CALL_MAX_WAIT_SECS``)
#: and the window has passed. It is asked for again while it is pending (``timbal.server.session_requests``).
_MAX_SECS = HANGUP_GRACE_MAX_SECS + 45.0
# A connection that fails is tried again this often: one lost hang-up leaves the line open.
_RETRIES = 2
_RETRY_SECS = 0.3


def _http_client() -> Any:
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(_TIMEOUT_SECS, connect=5.0))


#: Hang-ups on their way, which nobody else holds on to.
_SENDING: set[asyncio.Task[None] | Future[None]] = set()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_lock = threading.Lock()


def _sending_loop() -> asyncio.AbstractEventLoop:
    """The loop that sends for a tool that runs in a worker thread, which has none and must not wait for the answer."""
    global _loop, _loop_thread
    with _loop_lock:
        if _loop is None or _loop_thread is None or not _loop_thread.is_alive():
            _loop = asyncio.new_event_loop()
            _loop_thread = threading.Thread(target=_loop.run_forever, name="voice-remote-session", daemon=True)
            _loop_thread.start()
        return _loop


def _note_hangup_request() -> dict[str, Any]:
    """The tool call this runs in and the calls around it, by the ids their events carry, and the turn's run.

    No run once the turn is over: a job it left behind asks for itself, whatever the caller has said since.
    """
    from ..state import get_run_context

    context = get_run_context()
    try:
        stack = [] if context is None else list(context.call_stack())
    except RuntimeError:  # not inside a call
        stack = []
    if not stack:
        return {}
    # The tool's OUTPUT can reach the media host before the RPC (end_call never waits).
    # Stamp the live invocation, including an enclosing end_call tool, before scheduling it.
    for _, span in stack:
        if span.t1 is None and span.path.rsplit(".", 1)[-1] == "end_call":
            span.metadata["voice_hangup_call_id"] = span.call_id
    top, root = stack[-1]
    return {"call_ids": [span.call_id for _, span in stack], "run_id": top.id if root.t1 is None else None}


def _endpoint(control: CallControl) -> tuple[str, dict[str, str]]:
    url, headers = f"{control.url.rstrip('/')}/session", {CALL_TOKEN_HEADER: control.token}
    if url.lower().startswith(("https://", "http://")):
        return url, headers
    from ..platform.utils import _resolve_url_and_headers

    return _resolve_url_and_headers(None, url.lstrip("/"), headers)


class RemoteEvent:
    """Receipt of an event sent to the call. Whether a turn delivered it is only known where the session runs."""

    def __init__(self, id: str, key: str | None, text: str) -> None:
        self.id, self.key, self.text = id, key, text

    async def settled(self) -> str:
        raise NotImplementedError("When an event is delivered is not known here: the platform runs this call.")


class RemoteVoiceSession:
    """Stands for the call's session in the agent's process. See the module docstring.

    Same names and meaning as on :class:`~timbal.voice.VoiceSession`, for the methods in :data:`REMOTE_METHODS`. Any
    other attribute raises ``AttributeError`` with a message that says so, and ``hasattr`` is False.
    """

    def __init__(self, control: CallControl) -> None:
        self._control = control

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{name!r} is not available on this call: the platform runs its audio, and the session is in another "
            f"process. Available here: {', '.join(REMOTE_METHODS)}."
        )

    def __repr__(self) -> str:
        return f"RemoteVoiceSession({self._control.url!r})"

    async def _ask(self, method: str, **args: Any) -> Any:
        """Have the session do it. ``ValueError`` for an argument it refuses, ``RuntimeError`` for all else."""
        import httpx

        url, headers = _endpoint(self._control)
        given = {name: value for name, value in args.items() if value is not None}
        body = {"method": method, "args": {**given, "request_id": uuid.uuid4().hex}}
        give_up, failures = time.monotonic() + _MAX_SECS, 0
        async with _http_client() as client:
            while time.monotonic() < give_up:
                try:
                    response = await client.post(url, json=body, headers=headers)
                except httpx.HTTPError as e:
                    failures += 1
                    if failures > _RETRIES or not isinstance(e, httpx.TransportError):
                        raise RuntimeError(f"{method}: no answer from the platform ({type(e).__name__}).") from e
                    # Asking again is safe: the session carries out each ``request_id`` once.
                    await asyncio.sleep(_RETRY_SECS * failures)
                    continue
                result = self._read(method, response)
                if result != {"pending": True}:
                    return result
        raise RuntimeError(f"{method}: the session did not finish in time.")

    @staticmethod
    def _read(method: str, response: Any) -> Any:
        from .call import _error_detail

        status = response.status_code
        if status == 200:
            try:
                return response.json()["result"]
            except (ValueError, LookupError, TypeError) as e:
                raise RuntimeError(f"{method}: the platform's answer could not be read.") from e
        if status == 409:
            raise CallOver("The call has ended.")
        if status == 422:
            raise ValueError(_error_detail(response))
        if status == 501:
            raise RuntimeError(f"{method}: not supported on this call. {_error_detail(response)[:300]}")
        if status in (404, 405):
            raise RuntimeError(f"{method}: the platform that runs this call does not support it yet.")
        raise RuntimeError(f"{method}: the platform answered {status}. {_error_detail(response)[:300]}")

    async def _ask_yes_or_no(self, method: str, **args: Any) -> bool:
        answer = await self._ask(method, **args)
        if not isinstance(answer, bool):
            raise RuntimeError(f"{method}: the platform answered {str(answer)[:100]!r}, not whether it did it.")
        return answer

    def end_call(self, *, grace_secs: float | None = None) -> None:
        """Hang up once what the agent is saying has been heard. See :meth:`VoiceSession.end_call`.

        Returns at once, like there, and refuses a window out of range. A request that fails is logged.
        """
        if grace_secs is not None:
            grace_secs = normalize_hangup_grace_secs(grace_secs)
        who = _note_hangup_request()

        async def send() -> None:
            try:
                await self._ask("end_call", grace_secs=grace_secs, **who)
            except CallOver:
                pass
            except Exception as e:  # noqa: BLE001 - nobody is waiting for it
                logger.error("remote_end_call_failed", error=str(e))

        sending: asyncio.Task[None] | Future[None]
        try:
            sending = asyncio.get_running_loop().create_task(send(), name="voice-remote-end-call")
        except RuntimeError:
            sending = asyncio.run_coroutine_threadsafe(send(), _sending_loop())
        _SENDING.add(sending)
        sending.add_done_callback(_SENDING.discard)

    async def commit_hangup(self) -> bool:
        """Hang up only if the caller wants to and stays quiet. See :meth:`VoiceSession.commit_hangup`."""
        try:
            return await self._ask_yes_or_no("commit_hangup", **_note_hangup_request())
        except CallOver:
            return False

    async def refuse_recording(self) -> bool:
        """The caller does not want to be recorded. See :meth:`VoiceSession.refuse_recording`.

        True only once the platform says that nothing is left. ``RuntimeError`` for all else, a call that has
        ended included.
        """
        if not await self._ask_yes_or_no("refuse_recording"):
            raise RuntimeError("refuse_recording: the platform did not do it.")
        note_recording_refused(self._control)
        return True

    async def set_language(self, language: str | None) -> bool:
        """Change the language of the call. See :meth:`VoiceSession.set_language`."""
        # "" clears it there too, and an absent argument is not sent.
        return await self._ask_yes_or_no("set_language", language="" if language is None else str(language))

    async def notify(self, text: str, *, key: str | None = None, announce: str | None = None) -> RemoteEvent:
        """Tell the agent something happened, so that it can speak up. See :meth:`VoiceSession.notify`."""
        event = await self._ask("notify", text=text, key=key, announce=announce)
        if not isinstance(event, dict) or not isinstance(event.get("id"), str) or not event["id"]:
            raise RuntimeError(f"notify: the platform answered {str(event)[:100]!r}, not the event's receipt.")
        return RemoteEvent(event["id"], event.get("key"), text)


class CallOver(RuntimeError):
    """The call ended before the request reached its session."""
