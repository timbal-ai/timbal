"""Voice over LiveKit — the agent dials out to a room the monolith already created.

Sibling of :mod:`timbal.server.rtc`. ``rtc.py`` is untouched — it is the
rollback rung. Two ways in, one driver:

* **Boot env** (serverless): the platform spawns one server per call, so the
  lifespan starts the driver when ``TIMBAL_VOICE_TRANSPORT=livekit`` and the
  dial rides the process env. See :func:`maybe_start_livekit_session`.
* **Per-request** (ECS / on-premise / any long-lived server): the dial rides
  ``POST /voice/rtc`` as ``{"transport": "livekit", "url", "token", …}``,
  the same route the SDP offer uses, and the process serves room after room
  without exiting. See :func:`start_livekit_session`.

Env contract for the boot-env path (all platform-owned):

* ``TIMBAL_VOICE_TRANSPORT=livekit`` selects this driver; unset/``webrtc``
  keeps ``rtc.py``. **Never set it on a long-lived deployment** — joining at
  boot would pin one stale token for the process's whole life.
* ``TIMBAL_LIVEKIT_URL`` — ``ws://<sfu-private-ip>:7880``
* ``TIMBAL_LIVEKIT_TOKEN`` — agent join token (the room is already pinned)
* ``TIMBAL_LIVEKIT_ROOM`` — informational; the token already pins it
* ``TIMBAL_LIVEKIT_CALLER_IDENTITY`` — logging hint only; the human is the
  first eligible remote participant (STANDARD/SIP), not a prefix match
* ``TIMBAL_LIVEKIT_AGENT_IDENTITY`` — this box's identity (exclude from caller resolution)
* ``TIMBAL_VOICE_CALL_ID`` — platform call id for SIP transfer API paths
* ``TIMBAL_VOICE_CLIENT_CONFIG`` — JSON, same keys as the WS hello / rtc config.
  Overlay: the driver accepts an untyped data-message hello (playground
  dropdowns) for up to 2s after the caller connects and merges it on top; the
  session is still built only once their mic is subscribed.
* ``TIMBAL_VOICE_PARENT_RUN_ID`` — run id this call continues (text → voice).
  Session identity, not a voice knob: it is read here (and off the dial body
  on the per-request path), never off the data-channel hello.
* ``TIMBAL_VOICE_ABANDON_SECS`` — default 45; see ``SingleSessionGuard``
* ``TIMBAL_VOICE_HELLO_WAIT_SECS`` / ``TIMBAL_VOICE_SIP_HELLO_WAIT_SECS`` —
  the config-hello window for browser (default 2) and SIP (default 0) callers;
  see ``hello_wait_secs``.
* ``TIMBAL_VOICE_CALLER_WAIT_SECS`` — default 120; how long the agent waits in
  the room for the caller's microphone before ending the session. ``0``
  waits indefinitely. See ``caller_wait_secs``.

Env contract for the per-request path (both optional, both recommended on
anything long-lived — the dial tells the process where to connect and what to
spend, so an open ``POST /voice/rtc`` is a way to make someone else's box
place calls for you):

* ``TIMBAL_LIVEKIT_URL`` — when set, a dial to any *other* url is 403'd. On
  the boot-env path this is already the dial's url, so pinning it costs
  nothing there.
* ``TIMBAL_VOICE_DIAL_SECRET`` — when set, a dial must present it in
  ``X-Timbal-Dial-Secret``. See :mod:`timbal.server.rtc`.

On the per-request path the process may hold several rooms at once. Every
session holds a :mod:`timbal.server.capacity` slot until its driver task ends.
Admission is uncapped unless the operator configures a limit; a full process
answers 503 rather than degrading the calls it already has.

``TIMBAL_VOICE_SINGLE_SESSION=1`` still applies where it is set (serverless).
``claim()`` happens at room-join rather than offer-receipt; ``mark_connected()``
fires on the caller's mic track being subscribed. Session + TTS track are built
only after that subscribe (and the hello window), so playground config actually
applies. Without the guard (the per-request path) nothing exits the process:
one room ends, the next request starts another.

Every terminal path ends the driver task, which is what releases the slot and
the room key on a long-lived process: the room or SFU connection going away
(before or after the session is built), the caller abandoning (the guard's
window, or ``TIMBAL_VOICE_ABANDON_SECS`` when there is no guard), and a caller
whose microphone never arrives (``TIMBAL_VOICE_CALLER_WAIT_SECS``). Each
teardown step is bounded, so a stalled disconnect cannot hold the slot.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import time
import uuid
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

import structlog

from ..state.background import ANNOUNCE_POLICIES, MAX_SESSION_EVENT_CHARS
from ..voice.config import VoiceConfig
from .capacity import acquire_session_slot, max_concurrent_sessions, release_session_slot
from .session_requests import serve_session_requests
from .voice import (
    build_voice_session,
    event_to_payloads,
    filter_client_voice_config,
    voice_media_owned_by_platform,
)

logger = structlog.get_logger("timbal.server.livekit_session")

_MAX_RELIABLE_BYTES = 12 * 1024
_EVENTS_TOPIC = "timbal.events"
# The hello window opens when the caller *connects* (they can't send data
# before that), not when their mic track lands. Browsers send the hello
# immediately after joining, so the window usually elapses while the mic is
# still being published — anchoring it after the mic subscribe instead would
# put a flat 2s on top of every hello-less call's setup.
_HELLO_WAIT_SECS = 2.0
# A SIP caller has no data channel to say hello on, so the window can only
# expire for them: measured live, 2.0s of dead air on every inbound PSTN call.
# Zero by default; a deployment whose SIP bridge does deliver a hello (or that
# wants a settle beat before build) can raise it.
_SIP_HELLO_WAIT_SECS = 0.0


#: The agent's own attribute that tells the platform the session only listens (``VoiceSession.listen``).
AGENT_MODE_ATTRIBUTE = "timbal.agent_mode"
AGENT_MODE_LISTENING = "listening"


def hello_wait_secs(*, caller_is_sip: bool, defaults: Any = None) -> float:
    """The config-hello window for this caller.

    Precedence: the agent's own ``voice_config`` (``hello_wait_secs`` /
    ``sip_hello_wait_secs`` on ``defaults`` — what ``agent.py`` or
    ``codegen set-config`` wrote), then env ``TIMBAL_VOICE_HELLO_WAIT_SECS`` /
    ``TIMBAL_VOICE_SIP_HELLO_WAIT_SECS`` (operator tuning, read per call, not
    at import), then 2.0 for browser callers and 0 for SIP. A bad env value
    logs and falls back.
    """
    field = "sip_hello_wait_secs" if caller_is_sip else "hello_wait_secs"
    declared = getattr(defaults, field, None)
    if declared is not None:
        return max(0.0, float(declared))
    name = "TIMBAL_VOICE_SIP_HELLO_WAIT_SECS" if caller_is_sip else "TIMBAL_VOICE_HELLO_WAIT_SECS"
    default = _SIP_HELLO_WAIT_SECS if caller_is_sip else _HELLO_WAIT_SECS
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            logger.warning("livekit_bad_hello_wait_secs", env=name, value=raw)
    return default


# How long a per-request join may take before the caller gets a 504. The SFU is
# in the same VPC, so this covers the FFI import on a cold process, not a WAN
# round trip.
_JOIN_TIMEOUT_SECS = 15.0

# Joined, but no caller microphone yet. Covers a browser's permission prompt
# and an outbound SIP leg ringing out (its audio lands on answer). Past this,
# nobody is coming, and the session would hold its slot for nothing.
_CALLER_WAIT_SECS = 120.0

# A browser caller's rejoin window when no guard owns their lifetime — the
# same default ``SingleSessionGuard`` gives them on a single-session box.
_ABANDON_SECS = 45.0

# Upper bound on each teardown step. The slot and room key are released only
# when the driver task ends, so one stalled await must not hold them forever.
_TEARDOWN_STEP_SECS = 10.0


def _env_secs(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        logger.warning("livekit_bad_env_secs", env=name, value=raw)
        return default
    return max(0.0, value)


def caller_wait_secs() -> float | None:
    """How long to wait for the caller's mic after joining; ``None`` = forever.

    ``TIMBAL_VOICE_CALLER_WAIT_SECS``, read per call. ``0`` disables the bound.
    """
    secs = _env_secs("TIMBAL_VOICE_CALLER_WAIT_SECS", _CALLER_WAIT_SECS)
    return secs or None


def guardless_abandon_secs() -> float:
    """A browser caller's rejoin window on a host without a session guard."""
    return _env_secs("TIMBAL_VOICE_ABANDON_SECS", _ABANDON_SECS)


async def _bounded_teardown_step(step: str, awaitable: Any) -> None:
    try:
        await asyncio.wait_for(awaitable, _TEARDOWN_STEP_SECS)
    except TimeoutError:
        logger.warning("voice_livekit_teardown_step_timeout", step=step, timeout=_TEARDOWN_STEP_SECS)


@dataclass(frozen=True)
class LivekitDial:
    """One room's join parameters, however they arrived.

    The token already pins the room and the grants; ``room`` is carried for
    logging and for keying concurrent sessions on a long-lived server.
    """

    url: str
    token: str
    room: str = ""
    caller_identity: str = ""
    agent_identity: str = ""
    call_id: str = ""
    call_control_url: str = ""
    call_control_token: str = ""
    # JSON string (not a dict) so the env and body paths share one type.
    client_config: str = "{}"
    # Run id this call continues (text → voice). Session identity, not a voice
    # knob, so it rides the dial — minted by whoever authorized the call — and
    # never the data-channel hello, which the browser controls.
    parent_id: str = ""


def dial_from_env() -> LivekitDial:
    """The boot-env dial (serverless: one process per call)."""
    return LivekitDial(
        url=os.environ.get("TIMBAL_LIVEKIT_URL", "").strip(),
        token=os.environ.get("TIMBAL_LIVEKIT_TOKEN", "").strip(),
        room=os.environ.get("TIMBAL_LIVEKIT_ROOM", "").strip(),
        caller_identity=os.environ.get("TIMBAL_LIVEKIT_CALLER_IDENTITY", "").strip(),
        agent_identity=os.environ.get("TIMBAL_LIVEKIT_AGENT_IDENTITY", "").strip(),
        call_id=os.environ.get("TIMBAL_VOICE_CALL_ID", "").strip(),
        call_control_url=os.environ.get("TIMBAL_VOICE_CALL_CONTROL_URL", "").strip(),
        call_control_token=os.environ.get("TIMBAL_VOICE_CALL_CONTROL_TOKEN", "").strip(),
        client_config=os.environ.get("TIMBAL_VOICE_CLIENT_CONFIG") or "{}",
        parent_id=os.environ.get("TIMBAL_VOICE_PARENT_RUN_ID", "").strip(),
    )


def is_livekit_dial(body: Any) -> bool:
    """Body discriminator for ``POST /voice/rtc``. Anything else is an SDP offer."""
    return isinstance(body, dict) and body.get("transport") == "livekit"


def room_from_token(token: str) -> str:
    """The room the token actually pins, from its ``video.room`` grant.

    Parsed, not verified: the SFU is what validates the signature, and a
    forged claim only ever keys a session that the SFU will then refuse. The
    point is that the *token* pins the room while the body's ``room`` field is
    just a label — keying on the label lets one token join the same real room
    twice under two names, putting two agents in it talking over each other.
    """
    parts = token.split(".")
    if len(parts) < 2:
        return ""
    # Real JWT segments are unpadded base64url.
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        # binascii.Error subclasses ValueError, so one except covers both the
        # decode and the parse.
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except ValueError:
        return ""
    if not isinstance(claims, dict):
        return ""
    video = claims.get("video")
    return str(video.get("room") or "") if isinstance(video, dict) else ""


def dial_from_body(body: dict[str, Any]) -> LivekitDial:
    """The per-request dial. ``config`` keys match the WS hello / rtc config."""
    config = body.get("config")
    return LivekitDial(
        url=str(body.get("url") or "").strip(),
        token=str(body.get("token") or "").strip(),
        room=str(body.get("room") or "").strip(),
        caller_identity=str(body.get("caller_identity") or "").strip(),
        agent_identity=str(body.get("agent_identity") or "").strip(),
        call_id=str(body.get("call_id") or "").strip(),
        call_control_url=str(body.get("call_control_url") or "").strip(),
        call_control_token=str(body.get("call_control_token") or "").strip(),
        client_config=json.dumps(config) if isinstance(config, dict) else "{}",
        parent_id=str(body.get("parent_id") or "").strip(),
    )


class _Join:
    """Handshake between a per-request caller and the driver task.

    The request must not answer 200 until the agent is actually in the room —
    that is the whole readiness contract the platform relies on (it replaces
    the SDP answer). ``status`` is the HTTP status the failure should surface.
    """

    def __init__(self) -> None:
        self.done = asyncio.Event()
        self.error: str | None = None
        self.status = 502

    def ok(self) -> None:
        self.done.set()

    def fail(self, reason: str, status: int = 502) -> None:
        if self.done.is_set():
            return
        self.error = reason
        self.status = status
        self.done.set()


def _sessions(app: Any) -> dict[str, asyncio.Task]:
    """Live per-request sessions keyed by room. Absent on the boot-env path."""
    existing = getattr(app.state, "livekit_sessions", None)
    if existing is None:
        existing = {}
        app.state.livekit_sessions = existing
    return existing


def maybe_start_livekit_session(app: Any) -> asyncio.Task | None:
    """Lifespan hook: start the dial-out driver when the transport is LiveKit.

    No-op when ``TIMBAL_VOICE_MEDIA_OWNER=platform``: STT/TTS run in the
    sidecar and this process is headless ``/stream``. A leftover ProjectVar
    ``TIMBAL_VOICE_TRANSPORT=livekit`` must not join a room from here.
    """
    if voice_media_owned_by_platform():
        return None
    if os.environ.get("TIMBAL_VOICE_TRANSPORT", "").strip().lower() != "livekit":
        return None
    return asyncio.create_task(_run_livekit_session(app), name="voice-livekit-session")


async def start_livekit_session(
    app: Any,
    dial: LivekitDial,
    *,
    timeout: float = _JOIN_TIMEOUT_SECS,
) -> tuple[int, dict[str, Any]]:
    """Join one room on behalf of a request. Returns ``(status, body)``.

    Returns only once the agent is in the room (or the join failed), so a 200
    means the caller can connect and expect a participant to already be there.
    The session then outlives this request — it ends when the caller leaves
    (or the platform deletes the room), not when this coroutine returns.
    """
    if not dial.url or not dial.token:
        return 400, {"error": "livekit dial requires 'url' and 'token'"}

    pinned = os.environ.get("TIMBAL_LIVEKIT_URL", "").strip()
    if pinned and dial.url != pinned:
        logger.warning("voice_livekit_url_not_pinned", url=dial.url)
        return 403, {"error": "livekit url is not the one this deployment is pinned to"}

    sessions = _sessions(app)
    # The token's grant, not the body's label — see `room_from_token`.
    key = room_from_token(dial.token) or dial.room or dial.token
    live = sessions.get(key)
    if live is not None and not live.done():
        return 409, {"error": f"a voice session is already live for room {dial.room or key}"}

    # Admission is uncapped unless the operator configured a limit. Track
    # every session so diagnostics and explicit caps use the same counter.
    if not acquire_session_slot():
        return 503, {"error": f"server is at its voice session capacity ({max_concurrent_sessions()} concurrent)"}

    join = _Join()
    task = asyncio.create_task(
        _run_livekit_session(app, dial, join),
        name=f"voice-livekit-session:{dial.room or 'unnamed'}",
    )
    sessions[key] = task

    def _forget(finished: asyncio.Task) -> None:
        # The slot belongs to the *session*, not to this request: it is held
        # until the driver task ends, however it ends (call over, join
        # failed, cancelled by the timeout below).
        release_session_slot()
        # Only clear our own entry: a later join for the same room may have
        # already replaced it.
        if sessions.get(key) is finished:
            sessions.pop(key, None)

    task.add_done_callback(_forget)

    try:
        await asyncio.wait_for(join.done.wait(), timeout=timeout)
    except TimeoutError:
        task.cancel()
        # This session is abandoned, but its teardown still has awaits to get
        # through (sender, room.disconnect, guard.finish), so the task is not
        # done yet. Free the key now or the caller's retry — the obvious
        # response to a 504 — is answered 409 for a room nobody is serving.
        # `_forget` only clears its own entry, so the replacement survives.
        if sessions.get(key) is task:
            sessions.pop(key, None)
        logger.error("voice_livekit_join_timeout", room=dial.room, timeout=timeout)
        return 504, {"error": f"agent did not join room {dial.room} within {timeout:g}s"}

    if join.error is not None:
        return join.status, {"error": join.error}
    return 200, {"transport": "livekit", "room": dial.room, "status": "joined"}


def chunk_data_payloads(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split payloads that would exceed LiveKit's ~15 KiB reliable-data cap.

    Two chunkers, because there are two client contracts:

    * ``session_transcript`` keeps its entry-wise split — chunks are
      ``{"type":"session_transcript","seq":i,"total":n,"entries":[...]}`` and
      every client that already reassembles by ``seq`` is unaffected.
    * Anything else is wrapped in a generic
      ``{"type":"chunk","chunk_id","msg_type","seq","total","data"}`` envelope,
      where ``data`` is a base64 slice of the whole encoded payload. A client
      concatenates by ``seq``, base64-decodes and parses one message.

    The generic envelope exists because an ``agent_approval`` carrying a build
    brief in ``ui``/``input`` blows past 12 KiB routinely, and sending it whole
    means LiveKit rejects it — indistinguishable, from the client, from never
    emitting approvals at all. Splitting bytes rather than fields keeps it
    payload-agnostic: it works for any event we add later.
    """
    out: list[dict[str, Any]] = []
    for payload in payloads:
        raw = _dumps(payload)
        if len(raw) <= _MAX_RELIABLE_BYTES:
            out.append(payload)
            continue
        if payload.get("type") == "session_transcript":
            out.extend(_chunk_transcript(payload))
            continue
        out.extend(_chunk_opaque(payload, raw))
    return out


def _chunk_opaque(payload: dict[str, Any], raw: bytes) -> list[dict[str, Any]]:
    """Wrap one oversized payload in ``chunk`` envelopes carrying base64 slices.

    Base64 rather than raw JSON text so a slice boundary can never land inside a
    multi-byte codepoint or need escaping: the encoded form is ASCII, so byte
    length is character length and any cut is valid.
    """
    chunk_id = uuid.uuid4().hex
    msg_type = payload.get("type")
    data = base64.b64encode(raw).decode("ascii")

    def _envelope(seq: int, total: int, body: str) -> dict[str, Any]:
        return {
            "type": "chunk",
            "chunk_id": chunk_id,
            "msg_type": msg_type,
            "seq": seq,
            "total": total,
            "data": body,
        }

    # Size the body against a worst-case header (counters far wider than any
    # real chunk count) so no envelope can overshoot once seq/total are filled in.
    capacity = _MAX_RELIABLE_BYTES - len(_dumps(_envelope(10**9, 10**9, "")))
    if capacity <= 0:
        logger.warning("livekit_payload_unchunkable", msg_type=msg_type, bytes=len(raw))
        return [payload]

    slices = [data[i : i + capacity] for i in range(0, len(data), capacity)]
    total = len(slices)
    logger.debug("livekit_payload_chunked", msg_type=msg_type, bytes=len(raw), chunks=total)
    return [_envelope(i, total, body) for i, body in enumerate(slices)]


def _chunk_transcript(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries = list(payload.get("entries") or [])
    started_at = payload.get("started_at")

    def _size(ents: list[Any], *, seq: int = 0, total: int = 1) -> int:
        body: dict[str, Any] = {
            "type": "session_transcript",
            "seq": seq,
            "total": total,
            "entries": ents,
        }
        if started_at is not None:
            body["started_at"] = started_at
        return len(_dumps(body))

    packed: list[list[Any]] = []
    current: list[Any] = []
    for entry in entries:
        trial = current + [entry]
        if current and _size(trial) > _MAX_RELIABLE_BYTES:
            packed.append(current)
            current = [entry]
        else:
            current = trial
    if current or not packed:
        packed.append(current)
    total = len(packed)
    chunks: list[dict[str, Any]] = []
    for i, ents in enumerate(packed):
        chunk: dict[str, Any] = {
            "type": "session_transcript",
            "seq": i,
            "total": total,
            "entries": ents,
        }
        if started_at is not None:
            chunk["started_at"] = started_at
        chunks.append(chunk)
    return chunks


def _dumps(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode()


def is_config_hello(data: dict[str, Any]) -> bool:
    """Untyped JSON object — same rule as the WS hello (`type` absent or null)."""
    return data.get("type") is None


def parse_interaction_answer(data: dict[str, Any]) -> tuple[str, str, str | None] | None:
    """Client tap on a parked ``ask_user`` (``timbal.events`` / ``interaction_answer``).

    Returns ``(interaction_id, value, run_id)`` or ``None`` when the frame is
    not this event or is missing the fields a resume needs. ``run_id`` may
    be ``None`` — the parked run on the session is the source of truth.
    """
    if data.get("type") != "interaction_answer":
        return None
    interaction_id = str(data.get("interaction_id") or "").strip()
    value = str(data.get("value") or "").strip()
    if not interaction_id or not value:
        return None
    raw_run = data.get("run_id")
    run_id = str(raw_run).strip() if raw_run else ""
    return interaction_id, value, run_id or None


def parse_notify(data: dict[str, Any]) -> tuple[str, str | None, str | None] | None:
    """Event the agent should speak up about (``notify``): ``(text, key, announce)``.

    ``announce`` is ``"when_idle"``, ``"silent"``, ``"interrupt"`` or absent
    (the session's default); the legacy ``policy: "when_idle"`` reads the same.
    ``None`` when the frame is not this event, has no text or more than
    ``MAX_SESSION_EVENT_CHARS`` of it, a non-string ``key``, or an unknown policy;
    a ``notify`` frame refused here is answered with :func:`invalid_notify_ack`.
    """
    if data.get("type") != "notify":
        return None
    text = data.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_SESSION_EVENT_CHARS:
        return None
    key = data.get("key")
    if key is not None and not isinstance(key, str):
        return None
    if data.get("policy") not in (None, "when_idle"):
        return None
    announce = data.get("announce", data.get("policy"))
    if announce is not None and announce not in ANNOUNCE_POLICIES:
        return None
    return text.strip(), (key or "").strip() or None, announce


def notify_ack(key: str | None, *, event: Any = None, reason: str | None = None) -> dict[str, Any]:
    """Reply to a ``notify`` frame: the event's receipt, or ``state="rejected"`` with a ``reason``."""
    if event is not None:
        return {"type": "notify_ack", **event.receipt()}
    return {"type": "notify_ack", "key": key, "state": "rejected", "reason": reason}


def invalid_notify_ack(data: dict[str, Any]) -> dict[str, Any]:
    """Reply to a ``notify`` frame :func:`parse_notify` refused, echoing its key when it has a usable one."""
    key = data.get("key")
    return notify_ack(key.strip() or None if isinstance(key, str) else None, reason="invalid")


async def deliver_notify(
    session: Any, text: str, key: str | None, *, source: str, announce: str | None = None
) -> dict[str, Any]:
    """Post a ``notify`` frame's event on ``session``; returns the ack to send back.

    ``source="client"`` (the caller's device) needs the session's
    ``client_events``, may not ``interrupt``, and its text goes through the
    agent's input guardrails.
    """
    if source == "client" and not getattr(session, "client_events", False):
        return notify_ack(key, reason="not_enabled")
    if source == "client" and announce == "interrupt":
        return notify_ack(key, reason="not_allowed")
    try:
        event = await session.notify(text, key=key, source=source, announce=announce)
    except PermissionError:
        return notify_ack(key, reason="blocked")
    except NotImplementedError:
        # A session without event turns.
        return notify_ack(key, reason="not_supported")
    except RuntimeError:
        return notify_ack(key, reason="closed")
    except (TypeError, ValueError):
        return notify_ack(key, reason="invalid")
    return notify_ack(key, event=event)


def merge_client_config(env_raw: str, hello: dict[str, Any] | None, *, caller_is_sip: bool = False) -> dict[str, Any]:
    """The dial can carry forwarded client settings. Filter it separately
    from the browser hello so only phone signaling can supply direction.
    """
    config: dict[str, Any] = {}
    try:
        parsed = json.loads(env_raw or "{}")
        if isinstance(parsed, dict):
            config = parsed
    except ValueError:
        logger.warning("voice_livekit_bad_client_config")
    config = filter_client_voice_config(config, phone_call=caller_is_sip)
    if hello:
        config = {**config, **filter_client_voice_config(hello)}
    return config


def _local_identity(room: Any, dial: LivekitDial) -> str:
    if dial.agent_identity:
        return dial.agent_identity
    local = getattr(room, "local_participant", None)
    if local is None:
        return ""
    return getattr(local, "identity", "") or ""


def _resolve_call_id(dial: LivekitDial, sip_attributes: dict[str, str] | None) -> str:
    if dial.call_id:
        return dial.call_id
    from .livekit_sip import SIP_ATTR_CALL_ID, call_id_from_env, platform_call_context

    env = call_id_from_env()
    if env:
        return env
    if sip_attributes:
        platform_id = platform_call_context(sip_attributes).get("call_id")
        if isinstance(platform_id, str) and platform_id:
            return platform_id
        val = sip_attributes.get(SIP_ATTR_CALL_ID)
        if isinstance(val, str) and val:
            return val
    return ""


async def _run_livekit_session(
    app: Any,
    dial: LivekitDial | None = None,
    join: _Join | None = None,
) -> None:
    """Drive one room to completion. ``dial=None`` reads the boot env."""
    if dial is None:
        dial = dial_from_env()

    def _reject(reason: str, status: int = 502) -> None:
        if join is not None:
            join.fail(reason, status)

    try:
        from livekit import rtc
    except ImportError:
        logger.error(
            "voice_livekit_missing_extra",
            hint="the livekit voice transport requires timbal[voice-livekit]",
        )
        _reject("the livekit voice transport requires timbal[voice-livekit]", 501)
        return

    from ..core.agent import Agent
    from ..voice import AudioOutput
    from ..voice.listening import StreamStart
    from ..voice.livekit import LkPacedSource, audio_stream_to_pcm
    from .livekit_call_control import LivekitCallControl, livekit_call_control_tools, with_call_tools
    from .livekit_sip import (
        CallerDisconnectAction,
        caller_disconnect_action,
        dtmf_code,
        dtmf_event_payload,
        find_eligible_caller,
        is_eligible_caller,
        is_sip_participant,
        phone_tuned_voice_config,
        platform_outcome_schema,
        sip_abandon_secs,
        sip_call_context,
        sip_recording_meta,
    )

    url = dial.url
    token = dial.token
    if not url or not token:
        logger.error("voice_livekit_missing_env", has_url=bool(url), has_token=bool(token))
        _reject("livekit dial requires 'url' and 'token'", 400)
        return

    runnable = app.state.runnable
    if not isinstance(runnable, Agent):
        logger.error(
            "voice_livekit_rejected",
            reason="runnable is not an Agent",
            type=type(runnable).__name__,
        )
        _reject("voice requires an Agent runnable", 400)
        return

    guard = getattr(app.state, "single_session_guard", None)
    if guard is not None and not guard.claim():
        logger.info("voice_livekit_rejected", reason="single-session server already served its session")
        _reject("single-session server: a voice session was already served", 409)
        return

    caller_hint = dial.caller_identity
    room_name = dial.room
    local_identity = dial.agent_identity

    # Room constructed on this loop — see voice/livekit.py docstring.
    # Session + paced source wait until the caller is in (and the config hello
    # window closes) so playground STT/TTS/turn-detector dropdowns apply.
    room = rtc.Room()
    session_holder: dict[str, Any] = {}
    caller_participant: Any | None = None
    caller_identity: str | None = None
    caller_is_sip = False
    # When the caller was first seen in the room — the hello window is
    # measured from here (see _HELLO_WAIT_SECS).
    caller_seen_at: dict[str, float] = {}
    mic_tracks: asyncio.Queue[Any] = asyncio.Queue()
    caller_ready = asyncio.Event()
    session_aborted = asyncio.Event()
    hello_holder: dict[str, Any] = {"hello": None}
    hello_event = asyncio.Event()
    send_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    call_control_holder: dict[str, LivekitCallControl | None] = {"c": None}
    pending_disconnect: asyncio.Task | None = None
    # A bridge can publish before handover. Keep just the current track per line until the platform picks one.
    other_tracks: dict[str, Any] = {}
    listened_tracks: asyncio.Queue[Any] | None = None
    listened_identity: str | None = None
    listened_call_ended = False
    # The loop keeps only weak references to its tasks, and the agent's last turn can take a while.
    listening_tasks: set[asyncio.Task[None]] = set()

    def _spawn_listening(coro: Any, name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        listening_tasks.add(task)
        task.add_done_callback(listening_tasks.discard)

    async def _send(payload: dict[str, Any]) -> None:
        dest = [caller_identity] if caller_identity else None
        kwargs: dict[str, Any] = {"reliable": True, "topic": _EVENTS_TOPIC}
        if dest:
            kwargs["destination_identities"] = dest
        try:
            await room.local_participant.publish_data(_dumps(payload), **kwargs)
        except Exception as e:
            logger.debug("voice_livekit_send_failed", error=str(e), msg_type=payload.get("type"))

    async def _sender() -> None:
        while True:
            payload = await send_q.get()
            if payload is None:
                return
            await _send(payload)

    def _cancel_pending_disconnect() -> None:
        nonlocal pending_disconnect
        if pending_disconnect is not None:
            pending_disconnect.cancel()
            pending_disconnect = None

    def _abort() -> None:
        # Single stop flag. Early _note_caller can run before media; a later
        # BYE / short-abandon must unblock every wait (caller_ready, hello)
        # and prevent build — even if a late track_subscribed flips caller_ready.
        session_aborted.set()

    def _release_if_never_connected() -> None:
        if guard is not None and not caller_ready.is_set():
            guard.release()

    async def _close_session_later(delay: float) -> None:
        await asyncio.sleep(delay)
        sess = session_holder.get("s")
        if sess is not None:
            await sess.close()
            return
        _abort()

    async def _wait_event_or_abort(
        event: asyncio.Event,
        *,
        timeout: float | None = None,
    ) -> None:
        if event.is_set() or session_aborted.is_set():
            return
        event_task = asyncio.create_task(event.wait())
        abort_task = asyncio.create_task(session_aborted.wait())
        _done, pending = await asyncio.wait(
            {event_task, abort_task},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _arm_caller_disconnect(participant: Any) -> None:
        nonlocal pending_disconnect
        action = caller_disconnect_action(participant)
        logger.info(
            "voice_livekit_caller_disconnected",
            identity=getattr(participant, "identity", ""),
            kind=getattr(participant, "kind", None),
            reason=getattr(participant, "disconnect_reason", None),
            action=action.value,
        )
        if action is CallerDisconnectAction.CLOSE:
            _cancel_pending_disconnect()
            sess = session_holder.get("s")
            if sess is not None:
                asyncio.create_task(sess.close())
            else:
                _abort()
            return
        if action is CallerDisconnectAction.SHORT_ABANDON:
            _cancel_pending_disconnect()
            pending_disconnect = asyncio.create_task(
                _close_session_later(sip_abandon_secs()),
                name="voice-livekit-sip-abandon",
            )
            return
        if guard is not None:
            guard.mark_disconnected(on_abandon=_close_session_if_any)
            return
        # No guard owns this caller's lifetime (a long-lived per-request
        # host): give them the window to rejoin, then end the call. A rejoin
        # cancels it in `_on_participant_connected`.
        _cancel_pending_disconnect()
        pending_disconnect = asyncio.create_task(
            _close_session_later(guardless_abandon_secs()),
            name="voice-livekit-abandon",
        )

    def _note_caller(participant: Any) -> None:
        nonlocal caller_participant, caller_identity, caller_is_sip
        if caller_participant is not None:
            return
        local_id = _local_identity(room, dial) or local_identity
        if not is_eligible_caller(participant, local_identity=local_id, caller_hint=caller_hint):
            return
        caller_participant = participant
        caller_identity = getattr(participant, "identity", "") or ""
        caller_is_sip = is_sip_participant(participant)
        caller_seen_at["t"] = time.monotonic()
        attrs = dict(getattr(participant, "attributes", None) or {})
        call_control_holder["c"] = LivekitCallControl(
            room=room,
            room_name=room_name or getattr(room, "name", "") or "",
            caller_identity=caller_identity,
            call_id=_resolve_call_id(dial, attrs),
            is_sip=caller_is_sip,
            call_control_url=dial.call_control_url,
            call_control_token=dial.call_control_token,
        )

    def _on_sub(track: Any, _pub: Any, participant: Any) -> None:
        if session_aborted.is_set():
            return
        _note_caller(participant)
        kind = getattr(track, "kind", None)
        audio_kind = getattr(rtc.TrackKind, "KIND_AUDIO", 1)
        if kind != audio_kind:
            return
        if caller_participant is not participant:
            identity = getattr(participant, "identity", "") or ""
            if identity and listened_identity is None:
                other_tracks[identity] = track
            elif identity == listened_identity and listened_tracks is not None and not listened_call_ended:
                listened_tracks.put_nowait(track)
            return
        mic_tracks.put_nowait(track)
        if guard is not None:
            guard.mark_connected()
            guard.mark_reconnected()
        caller_ready.set()

    def _close_session_if_any() -> Any:
        # The guard's abandon callback. Before the session is built there is
        # nothing to close, so stop the startup waits instead: otherwise the
        # driver waits on a microphone that is not coming back.
        sess = session_holder.get("s")
        if sess is None:
            _abort()
            return None
        return sess.close()

    def _start_listening(identity: str) -> None:
        """A person a bridge dialed in has the call now: stay, silent, and listen to both of them.

        The attribute is the answer the platform waits for. Without it the agent is taken out of the room, so every
        way of not listening ends there: nothing here may set it early, or make up for not setting it.
        """
        nonlocal listened_identity, listened_tracks
        if listened_identity is not None or session_aborted.is_set():
            return
        sess = session_holder.get("s")
        if sess is None or not hasattr(sess, "listen"):
            logger.warning("voice_livekit_cannot_listen", reason="no_session" if sess is None else "pipeline")
            return
        tracks: asyncio.Queue[Any] = asyncio.Queue()
        if identity in other_tracks:
            tracks.put_nowait(other_tracks[identity])

        async def _person_pcm() -> Any:
            # A new track on the same line is still the same person.
            while True:
                stream = rtc.AudioStream(await tracks.get(), sample_rate=sess.audio_input.sample_rate, num_channels=1)
                yield StreamStart(time.monotonic())
                async for chunk in audio_stream_to_pcm(stream):
                    yield chunk

        # A participant can leave in the very next room callback, before any task runs.
        # Register both sides now. Only the network acknowledgement needs to wait.
        try:
            sess.listen(_person_pcm())
        except Exception as e:  # noqa: BLE001 - the platform takes the agent out
            logger.error("voice_livekit_listen_failed", error=str(e), exc_info=True)
            return
        if not sess.listening:
            return
        listened_identity = identity
        listened_tracks = tracks
        other_tracks.clear()

        async def confirm() -> None:
            if listened_call_ended or session_aborted.is_set() or sess.closed:
                return
            try:
                await room.local_participant.set_attributes({AGENT_MODE_ATTRIBUTE: AGENT_MODE_LISTENING})
            except Exception as e:  # noqa: BLE001 - the platform takes the agent out
                logger.error("voice_livekit_listen_failed", error=str(e), exc_info=True)
                return
            logger.info("voice_livekit_listening", identity=identity)

        _spawn_listening(confirm(), "voice-livekit-listen")

    def _listened_call_over(ended_by: str | None) -> bool:
        """The call the session listens to is over. False when it was not listening to one."""
        nonlocal listened_call_ended
        sess = session_holder.get("s")
        if not getattr(sess, "listening", False):
            return False
        # The first one to leave ended it. What follows is the platform closing the room, and changes nothing.
        if not listened_call_ended:
            listened_call_ended = True
            _spawn_listening(sess.finish_listening(ended_by=ended_by), "voice-livekit-listened-call-over")
        return True

    def _on_participant_disconnected(participant: Any) -> None:
        identity = getattr(participant, "identity", "") or ""
        other_tracks.pop(identity, None)
        if caller_identity and identity == caller_identity:
            if not _listened_call_over("caller"):
                _arm_caller_disconnect(participant)
        elif listened_identity is not None and identity == listened_identity:
            _listened_call_over("operator")

    def _on_participant_connected(participant: Any) -> None:
        identity = getattr(participant, "identity", "") or ""
        _note_caller(participant)
        if caller_identity and identity == caller_identity:
            logger.info("voice_livekit_caller_reconnected", identity=identity)
            _cancel_pending_disconnect()
            if guard is not None:
                guard.mark_reconnected()

    def _on_disconnected(*args: object) -> None:
        logger.warning("voice_livekit_sfu_disconnected", reason=str(args[0]) if args else None)
        # Terminal: the room was deleted, or the SDK gave up reconnecting.
        # Before the session exists, the startup waits must end too.
        _abort()
        removed = getattr(getattr(rtc, "DisconnectReason", None), "PARTICIPANT_REMOVED", None)
        taken_out = removed is not None and bool(args) and args[0] == removed
        if not taken_out and _listened_call_over(None):
            # The agent's last turn needs no room.
            return
        sess = session_holder.get("s")
        if sess is not None:
            asyncio.create_task(sess.close())

    def _on_data(pkt: Any) -> None:
        try:
            data = json.loads(bytes(pkt.data))
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        if (
            getattr(pkt, "topic", "") == "timbal.sip.control"
            and getattr(pkt, "participant", None) is None
            and data.get("type") == "timbal.sip.send_dtmf"
        ):
            digits = str(data.get("digits") or "").strip().upper()
            target = str(data.get("participant_identity") or "")
            if (
                caller_is_sip
                and caller_identity
                and target == caller_identity
                and 0 < len(digits) <= 32
                and all(ch in "0123456789*#ABCD" for ch in digits)
            ):

                async def _publish_control_dtmf() -> None:
                    publish = getattr(room.local_participant, "publish_dtmf", None)
                    if publish is None:
                        logger.error("voice_livekit_publish_dtmf_unavailable")
                        return
                    for digit in digits:
                        await publish(code=dtmf_code(digit), digit=digit)

                asyncio.create_task(_publish_control_dtmf(), name="voice-livekit-control-dtmf")
            else:
                logger.warning("voice_livekit_rejected_dtmf_control")
            return
        if (
            getattr(pkt, "topic", "") == "timbal.sip.control"
            and getattr(pkt, "participant", None) is None
            and data.get("type") == "timbal.sip.listen"
        ):
            # Only the server can send without a participant: nobody in the room can silence the agent.
            identity = str(data.get("participant_identity") or "")
            if identity and identity != caller_identity:
                _start_listening(identity)
            else:
                logger.warning("voice_livekit_rejected_listen_control")
            return
        if is_config_hello(data):
            hello_holder["hello"] = data
            hello_event.set()
            return
        typ = data.get("type")
        sess = session_holder.get("s")
        if typ == "playback" and sess is not None:
            try:
                sess.playback.on_playback_ack(float(data["played_ms"]))
            except (KeyError, TypeError, ValueError):
                logger.debug("voice_livekit_bad_playback_ack", data=str(data)[:120])
            return
        if typ == "notify":
            note = parse_notify(data)
            sender = getattr(getattr(pkt, "participant", None), "identity", "") or ""
            # No participant: the server API's SendData, i.e. the app's own backend.
            if not sender:
                source = "app"
            elif not caller_identity or sender == caller_identity:
                source = "client"
            else:
                logger.debug("voice_livekit_notify_ignored", reason="not_caller")
                return
            if sess is None:
                logger.info("voice_livekit_notify_dropped", reason="no_session")
                return

            async def _notify() -> None:
                if note is None:
                    await send_q.put(invalid_notify_ack(data))
                    return
                text, key, announce = note
                try:
                    ack = await deliver_notify(sess, text, key, source=source, announce=announce)
                except Exception as e:  # noqa: BLE001 — an event must not kill the call
                    logger.warning("voice_livekit_notify_failed", error=str(e))
                    return
                await send_q.put(ack)

            asyncio.create_task(_notify(), name="voice-livekit-notify")
            return
        parsed = parse_interaction_answer(data)
        if parsed is not None:
            interaction_id, value, run_id = parsed
            if caller_identity:
                ident = getattr(getattr(pkt, "participant", None), "identity", "") or ""
                if ident and ident != caller_identity:
                    logger.debug("voice_livekit_interaction_answer_ignored", reason="not_caller")
                    return
            if sess is None:
                logger.info("voice_livekit_interaction_answer_dropped", reason="no_session")
                return

            async def _submit_tap() -> None:
                try:
                    ok = await sess.submit_user_text(value, interaction_id=interaction_id, run_id=run_id)
                except Exception as e:  # noqa: BLE001 — a tap must not kill the call
                    logger.warning("voice_livekit_interaction_answer_failed", error=str(e))
                    return
                if ok:
                    await send_q.put({"type": "interaction_answer_ack", "interaction_id": interaction_id})

            asyncio.create_task(_submit_tap(), name="voice-livekit-interaction-answer")

    def _on_sip_dtmf(dtmf: Any) -> None:
        digit = getattr(dtmf, "digit", "") or ""
        code = getattr(dtmf, "code", None)
        sender = getattr(getattr(dtmf, "participant", None), "identity", "")
        identity = sender or caller_identity or ""
        if not digit:
            return
        # Never the key itself: it can be part of a card number or a PIN.
        logger.info("voice_livekit_dtmf_received", identity=identity)
        payload = dtmf_event_payload(
            digit=str(digit),
            code=int(code) if code is not None else 0,
            identity=identity,
        )
        asyncio.create_task(send_q.put(payload))
        # The caller's keys are input for the agent (``dtmf_timeout_secs``). A
        # person bridged into the call is not the caller and cannot type turns.
        sess = session_holder.get("s")
        submit = getattr(sess, "submit_dtmf", None)
        if callable(submit) and sender and sender == caller_identity:
            submit(str(digit))

    room.on("track_subscribed", _on_sub)
    room.on("participant_disconnected", _on_participant_disconnected)
    room.on("participant_connected", _on_participant_connected)
    room.on("disconnected", _on_disconnected)
    room.on("data_received", _on_data)
    if hasattr(room, "on"):
        with contextlib.suppress(Exception):
            room.on("sip_dtmf_received", _on_sip_dtmf)

    sender_task = asyncio.create_task(_sender(), name="voice-livekit-sender")
    downlink = None
    try:
        await room.connect(url, token)
        local_identity = _local_identity(room, dial) or local_identity
        remotes = getattr(room, "remote_participants", None)
        if remotes is not None:
            values = remotes.values() if hasattr(remotes, "values") else remotes
            found = find_eligible_caller(values, local_identity=local_identity, caller_hint=caller_hint)
            if found is not None:
                _note_caller(found)
        logger.info(
            "voice_livekit_joined",
            url=url,
            room=room_name or getattr(room, "name", None),
            caller_identity=caller_identity,
            caller_is_sip=caller_is_sip,
        )
        # In the room — this is the readiness proof a per-request caller waits
        # on. Everything below (caller mic, hello, session build) happens after
        # the platform has already answered 200.
        if join is not None:
            join.ok()
        caller_wait = caller_wait_secs()
        await _wait_event_or_abort(caller_ready, timeout=caller_wait)
        if not caller_ready.is_set() and not session_aborted.is_set():
            logger.warning(
                "voice_livekit_caller_never_arrived",
                room=room_name or getattr(room, "name", None),
                caller_identity=caller_identity,
                waited_secs=caller_wait,
            )
            _abort()
        if session_aborted.is_set():
            _release_if_never_connected()
            return
        # Only the part of the hello window the caller's own mic setup didn't
        # already consume is waited out here — usually nothing, because the
        # hello rides the data channel the moment the caller connects while
        # the mic subscribe takes a getUserMedia + publish round trip.
        #
        # For a SIP caller the window is 0 by default (see ``hello_wait_secs``):
        # a phone has no data channel to say hello on, so it could only expire
        # — measured live as 2.0s of dead air between "agent joined" and
        # "session built", before a single byte of STT or greeting.
        defaults = getattr(app.state, "voice_config", None) or VoiceConfig()
        window = hello_wait_secs(caller_is_sip=caller_is_sip, defaults=defaults)
        seen_at = caller_seen_at.get("t")
        hello_wait = max(0.0, window - (time.monotonic() - seen_at)) if seen_at is not None else window
        await _wait_event_or_abort(hello_event, timeout=hello_wait)
        if session_aborted.is_set():
            _release_if_never_connected()
            return
        config = merge_client_config(dial.client_config, hello_holder["hello"], caller_is_sip=caller_is_sip)
        if caller_is_sip:
            config = phone_tuned_voice_config(config)
        sip_ctx: dict[str, Any] = {}
        sip_meta: dict[str, str] = {}
        outcome_schema: dict[str, Any] | None = None
        if caller_is_sip:
            sip_meta["transport_detail"] = "livekit_sip"
            if caller_participant is not None:
                attrs = dict(getattr(caller_participant, "attributes", None) or {})
                cfg_direction = config.get("direction")
                sip_ctx = sip_call_context(
                    attrs,
                    direction=cfg_direction if isinstance(cfg_direction, str) and cfg_direction else None,
                )
                if not cfg_direction and isinstance(sip_ctx.get("direction"), str) and sip_ctx["direction"]:
                    config = {**config, "direction": sip_ctx["direction"]}
                sip_meta.update(sip_recording_meta(attrs))
                outcome_schema = platform_outcome_schema(attrs)

        session_runnable = runnable
        if caller_is_sip and isinstance(runnable, Agent):
            session_runnable = with_call_tools(
                runnable,
                livekit_call_control_tools(call_control_holder["c"]),
            )
        session, meta = build_voice_session(
            session_runnable,
            defaults,
            config,
            paced=True,
            call_context=sip_ctx or None,
            # From the dial only — server-minted. The data-channel hello is the
            # browser's, and a browser must not pick the thread it joins.
            parent_run_id=dial.parent_id or None,
        )
        # GPT-Live can reject the format and fall back to cascaded at a different rate.
        live = meta.get("pipeline") == "live"
        downlink = LkPacedSource(sample_rate=session.audio_output.sample_rate)
        if not live:
            session.playback = downlink.tracker
        session_holder["s"] = session
        if call_control_holder["c"] is not None:
            serve_session_requests(room, lambda: session_holder.get("s"), token=call_control_holder["c"].token)
            session.call_control = call_control_holder["c"].outcome_control(outcome_schema)
        if session_aborted.is_set() or session.closed:
            with contextlib.suppress(BaseException):
                await session.close()
            return
        meta = {
            "playback_acks": "native",
            "transport": "livekit",
            "caller_is_sip": caller_is_sip,
            **sip_meta,
            **meta,
        }
        session.recording_meta = {**(session.recording_meta or {}), **meta}

        if caller_is_sip:
            # Publishing our track is what makes livekit-sip send the 200 OK,
            # so on a phone call "answered" must mean "listening". Open the
            # STT/TTS connections first (idempotent; ``run()`` skips them) —
            # otherwise the callee hears the line go live ~0.5s before the
            # first word can be heard, and the first "hola" is lost.
            try:
                await session.prepare()
            except BaseException:
                with contextlib.suppress(BaseException):
                    await session.close()
                raise
            # The connects took real time; a BYE / short-abandon may have
            # landed meanwhile. Once ``session_holder`` is set that path goes
            # through ``session.close()`` rather than ``_abort()``, so check
            # both: never publish (and so never answer) a call whose caller is
            # already gone.
            if session_aborted.is_set() or session.closed:
                with contextlib.suppress(BaseException):
                    await session.close()
                return

        track = rtc.LocalAudioTrack.create_audio_track("agent", downlink.source)
        await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        await downlink.start()
        logger.info(
            "voice_livekit_session_ready",
            room=room_name or getattr(room, "name", None),
            transport="livekit",
        )

        async def _mic_pcm() -> Any:
            # Stay open across caller blips: a rejoin publishes a new track and
            # we pick it up here instead of ending the session's audio_in.
            rejoined = False
            while True:
                remote = await mic_tracks.get()
                stream_kwargs: dict[str, Any] = {"sample_rate": session.audio_input.sample_rate, "num_channels": 1}
                if live:
                    # GPT-Live's own frames are 100 ms; 10 ms LiveKit ticks
                    # never produced an input transcript in the playground.
                    stream_kwargs["frame_size_ms"] = 100
                stream = rtc.AudioStream(remote, **stream_kwargs)
                if rejoined and not live:
                    yield StreamStart(time.monotonic())
                rejoined = True
                async for chunk in audio_stream_to_pcm(stream):
                    yield chunk

        try:
            async with aclosing(session.run(_mic_pcm())) as events:
                async for event in events:
                    if isinstance(event, AudioOutput):
                        downlink.write(event.data)
                        continue
                    for payload in chunk_data_payloads(event_to_payloads(event, session, meta)):
                        await send_q.put(payload)
        except Exception as e:
            logger.error("voice_livekit_session_error", error=str(e), exc_info=True)
    except BaseException as e:
        # Joining the room is not the end of startup: provider preparation
        # and track publication can still fail before session.run can report
        # an error. Keep internal details in logs and notify connected clients.
        if not isinstance(e, asyncio.CancelledError):
            if join is not None and not join.done.is_set():
                logger.error("voice_livekit_join_failed", room=room_name, error=str(e), exc_info=True)
            else:
                logger.error("voice_livekit_startup_failed", room=room_name, error=str(e), exc_info=True)
                send_q.put_nowait({"type": "error", "message": "Voice session could not start. Please try again."})
        _reject("the agent could not join the room")
        # Before the caller's mic subscribed, the idle timer is still armed —
        # release the claim and let it own the exit. After subscribe,
        # mark_connected disarmed it, so any failure (build_voice_session,
        # publish_track, …) must exit through finish() in the finally below;
        # release() here would leave the box unclaimed, idle-disarmed and
        # alive forever.
        if guard is not None and not caller_ready.is_set():
            guard.release()
        raise
    finally:
        # Never leave a per-request caller waiting on a handshake that can no
        # longer complete (cancelled task, driver returned early).
        _reject("livekit session ended before the agent joined")
        _cancel_pending_disconnect()
        # Every await below is a cancellation point: a (re-)delivered
        # CancelledError is not an Exception, and letting it out of any step
        # would skip the rest — room left connected, guard.finish never runs.
        # Suppress BaseException per step so the whole tail always executes;
        # the original unwind (if any) re-raises when the finally completes.
        # The media steps are also bounded: this task ending is what frees the
        # slot. ``guard.finish`` is not — a single-session box drains its
        # recording uploads there before it exits.
        # A SIP session may already have a paid socket when publishing the
        # agent track fails, before run() can take ownership of its cleanup.
        if caller_is_sip and (session := session_holder.get("s")) is not None:
            with contextlib.suppress(BaseException):
                await _bounded_teardown_step("session", session.close())
        if downlink is not None:
            with contextlib.suppress(BaseException):
                await _bounded_teardown_step("downlink", downlink.aclose())
        send_q.put_nowait(None)  # unbounded queue — no cancellation point
        with contextlib.suppress(BaseException):
            await _bounded_teardown_step("sender", sender_task)
        with contextlib.suppress(BaseException):
            await _bounded_teardown_step("room_disconnect", room.disconnect())
        logger.info("voice_livekit_disconnected")
        if guard is not None and caller_ready.is_set():
            with contextlib.suppress(BaseException):
                await guard.finish()
