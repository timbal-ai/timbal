"""Telephony routes — phone calls bridged into voice sessions.

Providers (Twilio, Telnyx) answer a call, then open a WebSocket to this server
and stream the caller's audio as base64 G.711 μ-law at 8kHz inside JSON
frames. The bridge decodes/resamples into a regular :class:`VoiceSession` and
sends TTS audio back the same way — barge-in maps to the provider's ``clear``
message, playback tracking to ``mark`` echoes.

Routes (per provider ``{p}`` in ``twilio`` | ``telnyx``):

- ``POST /voice/{p}/incoming`` — the number's voice webhook. Returns
  TwiML/TeXML that connects the call to the media WebSocket below.
- ``WS /voice/{p}/stream`` — the bidirectional media stream.

Embedding the bridge elsewhere: :func:`serve_media_ws` (with
:func:`dialect_for` / :data:`TWILIO` / :data:`TELNYX`) runs one call against
a caller-supplied runnable and :class:`VoiceConfig`, with an
``on_session_built`` seam — for a process that terminates the carrier
socket for many tenants and owns the media on their behalf.

The two providers speak near-identical protocols with different spellings
(Twilio camelCase / ``streamSid``; Telnyx snake_case / ``stream_id``), so one
handler runs both via a small dialect table.

Signature validation: set ``TWILIO_AUTH_TOKEN`` (HMAC-SHA1 of the webhook URL
+ params) and/or ``TELNYX_PUBLIC_KEY`` (Ed25519 over ``timestamp|body``) to
enforce webhook authenticity; without them webhooks are accepted with a
warning (dev mode).

Transfers: with the provider's API credentials in the environment
(``TWILIO_AUTH_TOKEN``; ``TELNYX_API_KEY``) the bridge gives the session a
``call_transferer``, so ``session.transfer_call(number)`` hands the call on.
Both calls are answered with ``<Connect><Stream>``, and both providers leave
that the same way: the call's instructions are replaced with a ``<Dial>``
through their REST API, which ends the stream.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import json
import os
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from typing import Any
from urllib.parse import parse_qsl, quote
from xml.sax.saxutils import escape, quoteattr

import httpx
import structlog
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect

from ..voice.config import VoiceConfig
from .capacity import acquire_session_slot, release_session_slot

logger = structlog.get_logger("timbal.server.telephony")

__all__ = [
    "DIALECTS",
    "TELNYX",
    "TWILIO",
    "TelnyxDialect",
    "TwilioDialect",
    "dialect_for",
    "router",
    "serve_media_ws",
]

router = APIRouter(prefix="/voice", tags=["telephony"])

# Custom <Parameter> names a webhook may pass through to the session config.
# Same trust level as the browser hello, but telephony parameters are set by
# whoever controls the TwiML/TeXML — still allowlist to names, never callables.
# ``greeting`` is a plain string here (what the callee hears first); the
# ``VoiceConfig`` merge coerces it into a GreetingConfig — see
# ``_merge_client_greeting``.
_CONFIG_PARAM_KEYS = (
    "turn_detector",
    "stt_provider",
    "stt_model",
    "tts_model",
    "model",
    "language",
    "voice",
    "greeting",
    "outbound_greeting",
    # Who placed the call — the webhook that dialled knows, the session does
    # not; ``build_voice_session`` reads it to pick the outbound opener.
    "direction",
)

# First-party identity on *our* incoming URL — not Telnyx-logged PII (name,
# phone, notes). Explicit allowlist so a random query key never becomes a
# TeXML ``<Parameter>``. ``rev`` / ``t`` stay off the Stream; they are proxy
# routing, not session. These must not land in ``VoiceConfig``.
#
# Set ``TIMBAL_VOICE_IDENTITY_PARAMS`` (comma-separated) to replace the
# defaults with your own keys. Env rather than ``VoiceConfig`` on purpose: the
# webhook resolves this before any session exists, and the allowlist is the
# only thing standing between a query string and the prompt — a channel a
# client can reach must never widen it.
_DEFAULT_IDENTITY_PARAM_KEYS = ("rep_id", "task")


def _identity_param_keys() -> tuple[str, ...]:
    raw = os.environ.get("TIMBAL_VOICE_IDENTITY_PARAMS")
    if not raw:
        return _DEFAULT_IDENTITY_PARAM_KEYS
    keys = tuple(k.strip() for k in raw.split(",") if k.strip())
    return keys or _DEFAULT_IDENTITY_PARAM_KEYS


# Start-frame parameters the bridge reads for itself (which account a transfer is asked of). Not the call's
# identity: they stay out of ``session.call_context``.
_BRIDGE_PARAM_KEYS = ("account_sid",)

_ULAW_ENCODINGS = {"audio/x-mulaw", "pcmu"}

# Telnyx rejects RTP media chunks under 20ms; Twilio takes any size. Batch
# the downlink to >=20ms for both (fewer frames is also just cheaper).
_MIN_MEDIA_BYTES = 160  # 20ms of mulaw @ 8kHz


# ---------------------------------------------------------------------------
# Transfers (replace the call's instructions with a <Dial>)
# ---------------------------------------------------------------------------

_TRANSFER_TIMEOUT_SECS = 10.0


def _http_client() -> httpx.AsyncClient:
    """The client a transfer is sent with: one per transfer, there is at most one in a call."""
    return httpx.AsyncClient(timeout=_TRANSFER_TIMEOUT_SECS)


def _dial_xml(to: str) -> str:
    """TwiML/TeXML that dials ``to``: a phone number, or a ``sip:`` address."""
    target = to.strip()
    noun = "Sip" if target.lower().startswith(("sip:", "sips:")) else "Number"
    return f'<?xml version="1.0" encoding="UTF-8"?><Response><Dial><{noun}>{escape(target)}</{noun}></Dial></Response>'


async def _replace_call_instructions(provider: str, url: str, **request: Any) -> None:
    """POST new instructions for a live call. Raises when the provider does not take them."""
    async with _http_client() as client:
        response = await client.post(url, **request)
    if not response.is_success:
        raise RuntimeError(f"{provider} refused the transfer: HTTP {response.status_code} {response.text[:300]}")


# ---------------------------------------------------------------------------
# Provider dialects
# ---------------------------------------------------------------------------


class TwilioDialect:
    """Twilio Media Streams: camelCase frames keyed by ``streamSid``."""

    name = "twilio"

    def stream_id(self, frame: dict) -> str | None:
        return frame.get("streamSid")

    def start_info(self, frame: dict) -> dict[str, Any]:
        start = frame.get("start") or {}
        media_format = start.get("mediaFormat") or {}
        custom = start.get("customParameters") or {}
        return {
            "call_id": start.get("callSid"),
            "account_id": start.get("accountSid"),
            # Twilio's start frame has no From/To; our TwiML forwards them
            # as custom parameters (see twilio_incoming).
            "from": custom.get("from"),
            "to": custom.get("to"),
            "custom": custom,
            "encoding": media_format.get("encoding"),
            "sample_rate": media_format.get("sampleRate"),
        }

    def transferer(self, info: dict[str, Any]) -> Callable[[str], Awaitable[None]] | None:
        """How to hand the call of ``info`` (:meth:`start_info`) to another number, or ``None``.

        Needs ``TWILIO_AUTH_TOKEN``; the account is the start frame's (else
        ``TWILIO_ACCOUNT_SID``). The transfer updates the call with
        ``<Dial>`` TwiML, which is how a call leaves ``<Connect><Stream>``.
        """
        account = info.get("account_id") or os.environ.get("TWILIO_ACCOUNT_SID")
        token = os.environ.get("TWILIO_AUTH_TOKEN")
        call = info.get("call_id")
        if not (account and token and call):
            return None
        url = f"https://api.twilio.com/2010-04-01/Accounts/{quote(account, safe='')}/Calls/{quote(call, safe='')}.json"

        async def transfer(to: str) -> None:
            await _replace_call_instructions("Twilio", url, data={"Twiml": _dial_xml(to)}, auth=(account, token))

        return transfer

    def media_bytes(self, frame: dict) -> bytes | None:
        media = frame.get("media") or {}
        track = media.get("track")
        if track not in (None, "inbound"):
            return None
        payload = media.get("payload")
        return base64.b64decode(payload) if payload else None

    def mark_name(self, frame: dict) -> str | None:
        return (frame.get("mark") or {}).get("name")

    def dtmf_digit(self, frame: dict) -> str | None:
        return (frame.get("dtmf") or {}).get("digit")

    def media_frame(self, stream_id: str, payload_b64: str) -> dict:
        return {"event": "media", "streamSid": stream_id, "media": {"payload": payload_b64}}

    def mark_frame(self, stream_id: str, name: str) -> dict:
        return {"event": "mark", "streamSid": stream_id, "mark": {"name": name}}

    def clear_frame(self, stream_id: str) -> dict:
        return {"event": "clear", "streamSid": stream_id}


class TelnyxDialect:
    """Telnyx bidirectional streaming: snake_case frames keyed by ``stream_id``.

    Client → Telnyx frames carry no stream id (one stream per socket).
    """

    name = "telnyx"

    def stream_id(self, frame: dict) -> str | None:
        return frame.get("stream_id")

    def start_info(self, frame: dict) -> dict[str, Any]:
        start = frame.get("start") or {}
        media_format = start.get("media_format") or {}
        return {
            "call_id": start.get("call_control_id"),
            "from": start.get("from"),
            "to": start.get("to"),
            "custom": start.get("custom_parameters") or {},
            "encoding": media_format.get("encoding"),
            "sample_rate": media_format.get("sample_rate"),
        }

    def transferer(self, info: dict[str, Any]) -> Callable[[str], Awaitable[None]] | None:
        """How to hand the call of ``info`` (:meth:`start_info`) to another number, or ``None``.

        Needs ``TELNYX_API_KEY``. The call was answered with TeXML, so it is
        transferred the TeXML way, an update of the call with ``<Dial>``:
        Telnyx warns against Call Control commands (``actions/transfer``) on
        a call TeXML is running. That API names the call by the ``CallSid``
        and ``AccountSid`` of the webhook, which ``telnyx_incoming`` passes
        on as stream parameters. For a stream started some other way: the
        call control id, and ``TELNYX_ACCOUNT_SID``.
        """
        custom = info.get("custom") or {}
        account = custom.get("account_sid") or os.environ.get("TELNYX_ACCOUNT_SID")
        key = os.environ.get("TELNYX_API_KEY")
        call = custom.get("call_sid") or info.get("call_id")
        if not (account and key and call):
            return None
        # The ``:`` of a ``v3:…`` id stays as Telnyx writes it in its own URIs.
        url = f"https://api.telnyx.com/v2/texml/Accounts/{quote(account, safe='')}/Calls/{quote(call, safe=':')}"

        async def transfer(to: str) -> None:
            await _replace_call_instructions(
                "Telnyx", url, data={"Texml": _dial_xml(to)}, headers={"Authorization": f"Bearer {key}"}
            )

        return transfer

    def media_bytes(self, frame: dict) -> bytes | None:
        media = frame.get("media") or {}
        track = media.get("track")
        if track not in (None, "inbound"):
            return None
        payload = media.get("payload")
        return base64.b64decode(payload) if payload else None

    def mark_name(self, frame: dict) -> str | None:
        return (frame.get("mark") or {}).get("name")

    def dtmf_digit(self, frame: dict) -> str | None:
        dtmf = frame.get("dtmf") or frame.get("payload") or {}
        return dtmf.get("digit") if isinstance(dtmf, dict) else None

    def media_frame(self, stream_id: str, payload_b64: str) -> dict:  # noqa: ARG002
        return {"event": "media", "media": {"payload": payload_b64}}

    def mark_frame(self, stream_id: str, name: str) -> dict:  # noqa: ARG002
        return {"event": "mark", "mark": {"name": name}}

    def clear_frame(self, stream_id: str) -> dict:  # noqa: ARG002
        return {"event": "clear"}


TWILIO = TwilioDialect()
TELNYX = TelnyxDialect()

Dialect = TwilioDialect | TelnyxDialect

#: Provider name → dialect. Public so a platform that terminates the carrier
#: socket elsewhere (and only knows the provider by name) can pick one.
DIALECTS: dict[str, Dialect] = {TWILIO.name: TWILIO, TELNYX.name: TELNYX}


def dialect_for(provider: str) -> Dialect:
    """The dialect for ``"twilio"`` / ``"telnyx"``; ``KeyError`` otherwise."""
    return DIALECTS[provider.strip().lower()]


# Pre-2.7.17 spellings. Same objects; kept so out-of-tree callers that
# reached for the underscored names keep working.
_TwilioDialect = TwilioDialect
_TelnyxDialect = TelnyxDialect
_TWILIO = TWILIO
_TELNYX = TELNYX


# ---------------------------------------------------------------------------
# Webhooks (call answer → connect the media stream)
# ---------------------------------------------------------------------------


def _external_base(request: Request) -> tuple[str, str]:
    """(scheme, host) as the outside world sees this server (proxy-aware)."""
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return proto, host


def _external_url(request: Request) -> str:
    proto, host = _external_base(request)
    url = f"{proto}://{host}{request.url.path}"
    if request.url.query:
        url += f"?{request.url.query}"
    return url


def _stream_ws_url(request: Request, path: str) -> str:
    proto, host = _external_base(request)
    ws_proto = "wss" if proto == "https" else "ws"
    return f"{ws_proto}://{host}{path}"


def _identity_params(query: Any) -> dict[str, str]:
    """Pull the allowlisted identity keys off the incoming webhook query string."""
    if query is None:
        return {}
    out: dict[str, str] = {}
    for key in _identity_param_keys():
        val = query.get(key)
        if isinstance(val, str) and val:
            out[key] = val
    return out


def _call_context_from_start(info: dict[str, Any], custom: dict[str, Any]) -> dict[str, str]:
    """Leftover string custom params + from/to/call_id → session bag.

    ``_CONFIG_PARAM_KEYS`` is the VoiceConfig allowlist (greeting, STT, …).
    Everything else string-valued on the start frame is call identity and
    rides ``session.call_context`` so a callable ``system_prompt`` can read
    it via ``get_run_context().get_session()``. Extra RunContext attrs are
    dropped when turn 2 forks; the session bag is not.
    """
    ctx: dict[str, str] = {}
    for k, v in custom.items():
        if k in _CONFIG_PARAM_KEYS or k in _BRIDGE_PARAM_KEYS:
            continue
        if isinstance(v, str) and v:
            ctx[k] = v
    for key in ("from", "to", "call_id"):
        val = info.get(key)
        if key not in ctx and isinstance(val, str) and val:
            ctx[key] = val
    if custom.get("direction") in ("inbound", "outbound"):
        ctx["direction"] = custom["direction"]
    user, agent = ("to", "from") if ctx.get("direction") == "outbound" else ("from", "to")
    if user in ctx:
        ctx.setdefault("user_number", ctx[user])
    if agent in ctx:
        ctx.setdefault("agent_number", ctx[agent])
    return ctx


def _stream_xml(ws_url: str, params: dict[str, str], *, telnyx: bool) -> str:
    """TwiML/TeXML that answers the call into the bidirectional media WS."""
    attrs = f"url={quoteattr(ws_url)}"
    if telnyx:
        # Default TeXML mode is mp3 playback; RTP is the raw-audio mode. Pin
        # PCMU both ways so the bridge never has to sniff codecs.
        attrs += ' bidirectionalMode="rtp" codec="PCMU" bidirectionalCodec="PCMU"'
    children = "".join(
        f"<Parameter name={quoteattr(k)} value={quoteattr(v)} />" for k, v in params.items() if v
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Connect><Stream {attrs}>{children}</Stream></Connect></Response>"
    )


def _twilio_signature_ok(url: str, params: dict[str, str], signature: str, auth_token: str) -> bool:
    """Twilio request validation: base64(HMAC-SHA1(token, url + sorted params))."""
    payload = url + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()
    return hmac.compare_digest(base64.b64encode(digest).decode(), signature)


def _telnyx_signature_ok(body: bytes, timestamp: str, signature_b64: str, public_key_b64: str) -> bool:
    """Telnyx webhook validation: Ed25519 over ``{timestamp}|{raw body}``."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        # Fail closed: the operator explicitly asked for verification by
        # setting TELNYX_PUBLIC_KEY — accepting unverified webhooks here
        # would turn a missing dependency into an auth bypass. (cryptography
        # ships with timbal[voice] via aiortc, so this is a broken install.)
        logger.error(
            "telnyx_signature_unverifiable",
            hint="TELNYX_PUBLIC_KEY is set but the cryptography package is missing; rejecting webhook",
        )
        return False
    try:
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64))
        key.verify(base64.b64decode(signature_b64), f"{timestamp}|".encode() + body)
        return True
    except (InvalidSignature, ValueError):
        return False


@router.post("/twilio/incoming")
async def twilio_incoming(request: Request) -> Response:
    body = await request.body()
    params = dict(parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True))
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
    if auth_token:
        signature = request.headers.get("x-twilio-signature", "")
        if not _twilio_signature_ok(_external_url(request), params, signature, auth_token):
            logger.warning("twilio_webhook_rejected", reason="bad signature")
            raise HTTPException(status_code=403, detail="Invalid Twilio signature")
    else:
        logger.warning("twilio_webhook_unverified", hint="set TWILIO_AUTH_TOKEN to verify webhook signatures")
    logger.info("twilio_incoming_call", call_sid=params.get("CallSid"), from_=params.get("From"), to=params.get("To"))
    xml = _stream_xml(
        _stream_ws_url(request, "/voice/twilio/stream"),
        # Twilio's WS start frame carries no caller metadata; tunnel it.
        # Identity (rep_id/task) rides the same Parameter list — Telnyx
        # puts them on start.custom_parameters; Twilio on customParameters.
        {
            "call_sid": params.get("CallSid", ""),
            "from": params.get("From", ""),
            "to": params.get("To", ""),
            **_identity_params(request.query_params),
        },
        telnyx=False,
    )
    return Response(content=xml, media_type="application/xml")


@router.post("/telnyx/incoming")
async def telnyx_incoming(request: Request) -> Response:
    body = await request.body()
    public_key = os.environ.get("TELNYX_PUBLIC_KEY")
    if public_key:
        signature = request.headers.get("telnyx-signature-ed25519", "")
        timestamp = request.headers.get("telnyx-timestamp", "")
        if not _telnyx_signature_ok(body, timestamp, signature, public_key):
            logger.warning("telnyx_webhook_rejected", reason="bad signature")
            raise HTTPException(status_code=403, detail="Invalid Telnyx signature")
    else:
        logger.warning("telnyx_webhook_unverified", hint="set TELNYX_PUBLIC_KEY to verify webhook signatures")
    params = dict(parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True))
    logger.info("telnyx_incoming_call", call_sid=params.get("CallSid"), from_=params.get("From"), to=params.get("To"))
    xml = _stream_xml(
        _stream_ws_url(request, "/voice/telnyx/stream"),
        {
            # What the TeXML REST API calls this call by: a transfer needs both, and the stream's start
            # frame carries neither (it has the call control id and the user id).
            "call_sid": params.get("CallSid", ""),
            "account_sid": params.get("AccountSid", ""),
            **_identity_params(request.query_params),
        },
        telnyx=True,
    )
    return Response(content=xml, media_type="application/xml")


# ---------------------------------------------------------------------------
# Media WebSocket bridge
# ---------------------------------------------------------------------------


@router.websocket("/twilio/stream")
async def twilio_stream(ws: WebSocket) -> None:
    await _media_ws(ws, TWILIO)


@router.websocket("/telnyx/stream")
async def telnyx_stream(ws: WebSocket) -> None:
    await _media_ws(ws, TELNYX)


async def _media_ws(ws: WebSocket, dialect: Dialect) -> None:
    from ..core.agent import Agent

    await ws.accept()
    logger.info("telephony_ws_connected", provider=dialect.name)

    runnable = ws.app.state.runnable
    if not isinstance(runnable, Agent):
        logger.error("telephony_ws_rejected", reason="runnable is not an Agent", type=type(runnable).__name__)
        await ws.close(code=1008, reason="Voice requires an Agent runnable")
        return

    # A phone call is a voice session like any other, and on a long-lived box
    # it is the transport most likely to produce real concurrency. 1013 (Try
    # Again Later) rather than 1008: the provider is not wrong, this process is
    # full — and a provider that retries will land on a box that can serve it.
    if not acquire_session_slot():
        logger.warning("telephony_ws_rejected", reason="server at voice session capacity")
        await ws.close(code=1013, reason="Server is at its voice session capacity")
        return

    guard = getattr(ws.app.state, "single_session_guard", None)
    if guard is None:
        try:
            await serve_media_ws(ws, runnable, dialect)
        finally:
            release_session_slot()
        return

    if not guard.claim():
        logger.info("telephony_ws_rejected", reason="single-session server already served its session")
        release_session_slot()
        await ws.close(code=1008, reason="Single-session server: a voice session was already served")
        return
    guard.mark_connected()
    try:
        await serve_media_ws(ws, runnable, dialect)
    finally:
        release_session_slot()
        await guard.finish()


async def _safe_close(ws: WebSocket, code: int, reason: str) -> None:
    try:
        await ws.close(code=code, reason=reason)
    except Exception:
        # Already disconnected — the close was only best-effort courtesy.
        pass


async def serve_media_ws(
    ws: WebSocket,
    runnable: Any,
    dialect: Dialect,
    *,
    defaults: VoiceConfig | None = None,
    on_session_built: Callable[[Any, dict[str, Any]], Awaitable[None] | None] | None = None,
) -> None:
    """One phone call: start frame → session → μ-law media both ways, until stop.

    Public so a process that terminates the carrier socket for many tenants
    (a platform media sidecar) can run the bridge itself:

    - ``ws`` must already be accepted. Capacity / single-session gating and
      the "runnable is an :class:`~timbal.core.agent.Agent`" check are the
      caller's job (this server does both in ``_media_ws``).
    - ``defaults`` is the :class:`VoiceConfig` the session is built from.
      ``None`` reads ``ws.app.state.voice_config`` — the one-agent-per-box
      layout — so existing callers are unchanged.
    - ``on_session_built(session, meta)`` (sync or async) runs once the
      :class:`VoiceSession` exists and before it runs, with the *final*
      ``meta`` (``transport``, ``call_id``, ``from``, ``to`` plus the
      build's). Mutate ``meta`` in place to shape what lands on
      ``session.recording_meta``; set ``session.session_id`` to pin your own
      identity — the recording file stem and ``meta["session_id"]`` follow
      (ids: ``[A-Za-z0-9_-]{1,128}``). Exceptions are logged and ignored — an
      observer must never end a call — and a refused pin leaves the
      generated id in force everywhere.

    Recording *destination* identity does not come from ``meta``: the env
    knobs ``build_voice_session`` reads (``TIMBAL_VOICE_RECORDING_*``,
    ``TIMBAL_ORG_ID`` / ``TIMBAL_PROJECT_ID`` for the platform upload path)
    are process-wide. A multi-tenant host must carry them per call through
    ``defaults.recording`` (``dir`` and an ``on_saved`` hook that knows the
    tenant) and leave ``TIMBAL_VOICE_RECORDING_UPLOAD`` unset.
    """
    try:
        from ..voice import AgentTextDone, AudioOutput, BackchannelSpoken, FillerSpoken, SessionEnded, TurnMetricsEvent
        from ..voice.telephony import (
            TELEPHONY_SAMPLE_RATE,
            ULAW_SILENCE,
            LinePosition,
            PcmResampler,
            TelephonyPlaybackTracker,
            ulaw_decode,
            ulaw_encode,
        )
    except ImportError as e:
        logger.error("telephony_unavailable", error=str(e), hint="telephony requires the timbal[voice] extra")
        await _safe_close(ws, 1011, "telephony requires timbal[voice]")
        return

    from .voice import build_voice_session, filter_client_voice_config, merge_client_voice_overrides

    # -- Handshake: providers send `connected` then `start`; media only after.
    start_frame: dict | None = None
    deadline = time.monotonic() + 10.0
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=remaining)
            try:
                frame = json.loads(raw)
            except ValueError:
                continue
            if isinstance(frame, dict) and frame.get("event") == "start":
                start_frame = frame
                break
    except (TimeoutError, WebSocketDisconnect, RuntimeError):
        pass
    if start_frame is None:
        logger.warning("telephony_no_start_frame", provider=dialect.name)
        await _safe_close(ws, 1002, "expected a start frame")
        return

    stream_id = dialect.stream_id(start_frame) or ""
    info = dialect.start_info(start_frame)
    encoding = (info.get("encoding") or "audio/x-mulaw").lower()
    line_rate = int(info.get("sample_rate") or TELEPHONY_SAMPLE_RATE)
    if encoding not in _ULAW_ENCODINGS:
        # v1 speaks G.711 μ-law only; both webhooks pin it, so this means a
        # stream started outside our TwiML/TeXML with another codec.
        logger.error("telephony_unsupported_encoding", provider=dialect.name, encoding=encoding)
        await _safe_close(ws, 1003, f"unsupported media encoding: {encoding}")
        return
    logger.info(
        "telephony_call_started",
        provider=dialect.name,
        call_id=info.get("call_id"),
        from_=info.get("from"),
        to=info.get("to"),
        line_rate=line_rate,
    )

    custom = info.get("custom") or {}
    client_config = {k: v for k, v in custom.items() if k in _CONFIG_PARAM_KEYS and isinstance(v, str) and v}
    client_config = filter_client_voice_config(client_config, phone_call=True)
    call_context = _call_context_from_start(info, custom)

    if defaults is None:
        defaults = getattr(ws.app.state, "voice_config", None) or VoiceConfig()
    merged = merge_client_voice_overrides(defaults, client_config)
    # Paced live sessions are pinned to GPT-Live's 24 kHz by build_voice_session
    # (same pin as LiveKit/WebRTC); the resamplers below must match it or the
    # line audio is clocked wrong both ways. Re-read from the session after
    # build — that is the authoritative wire rate.
    session_rate = 24_000 if merged.pipeline == "live" else int(merged.sample_rate)

    audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
    send_lock = asyncio.Lock()

    async def _send_frame(frame: dict) -> None:
        try:
            async with send_lock:
                await ws.send_json(frame)
        except Exception as e:
            logger.debug("telephony_send_skipped", provider=dialect.name, error=str(e))

    # -- Playback tracking: cumulative μ-law bytes sent ride as mark names;
    # a mark echo means everything before it has played (8 bytes/ms @ 8kHz).
    # After a clear, providers echo all outstanding marks for *unplayed*
    # audio — those must not count as acks.
    pending_marks: set[str] = set()
    ignored_marks: set[str] = set()
    clear_tasks: set[asyncio.Task] = set()
    out_ulaw = bytearray()  # downlink batch buffer (see _MIN_MEDIA_BYTES)
    line = LinePosition()

    def _on_clear() -> None:
        # Called by the session (same loop) at barge-in, before it resumes
        # listening — schedule the provider-side buffer drop right away.
        ignored_marks.update(pending_marks)
        pending_marks.clear()
        fade = line.cut(bytes(out_ulaw))
        out_ulaw.clear()
        if down_resampler is not None:
            # The FIR delay line still holds a tail of the interrupted reply;
            # without a reset it would leak into the next turn's audio.
            down_resampler.reset()
        task = asyncio.get_running_loop().create_task(_clear_and_fade(fade))
        clear_tasks.add(task)
        task.add_done_callback(clear_tasks.discard)

    async def _clear_and_fade(fade: bytes) -> None:
        await _send_frame(dialect.clear_frame(stream_id))
        if fade:
            await _send_media(fade + ULAW_SILENCE * max(0, _MIN_MEDIA_BYTES - len(fade)))

    tracker = TelephonyPlaybackTracker(bytes_per_second=session_rate * 2, on_clear=_on_clear)
    session, meta = build_voice_session(
        runnable,
        defaults,
        client_config,
        playback_tracker=tracker,
        call_context=call_context,
    )
    # Before the hook: a host with its own credentials (or a Call Control application) sets its own there.
    make_transferer = getattr(dialect, "transferer", None)
    if make_transferer is not None:
        session.call_transferer = make_transferer(info)
    meta = {
        "transport": dialect.name,
        "call_id": info.get("call_id"),
        "from": info.get("from"),
        "to": info.get("to"),
        **meta,
    }
    if on_session_built is not None:
        try:
            result = on_session_built(session, meta)
            if inspect.isawaitable(result):
                await result
        except Exception as e:  # noqa: BLE001 - an observer must never end a call
            logger.error("telephony_session_hook_failed", provider=dialect.name, error=str(e), exc_info=True)
    # The hook may pin ``session.session_id`` after the recorder already
    # opened under a generated uuid7. The setter retargets the file (or
    # raises and leaves the id alone), so stamping *after* the hook keeps
    # recording_meta, the manifest, and the upload path (file stem) equal.
    meta["session_id"] = session.session_id
    session.recording_meta = meta

    built_rate = int(getattr(getattr(session, "audio_input", None), "sample_rate", session_rate))
    if built_rate != session_rate:
        # live → cascaded fallback (unsupported live audio format) or a
        # session that picked a different rate: everything downstream of the
        # session — resamplers and the mark-echo playback clock — follows it.
        logger.warning("telephony_session_rate_adjusted", requested=session_rate, built=built_rate)
        session_rate = built_rate
        tracker.bytes_per_second = session_rate * 2
    up_resampler = PcmResampler(line_rate, session_rate) if line_rate != session_rate else None
    down_resampler = PcmResampler(session_rate, TELEPHONY_SAMPLE_RATE) if session_rate != TELEPHONY_SAMPLE_RATE else None

    async def _send_media(payload: bytes) -> None:
        line.on_sent(payload)
        name = str(line.sent)
        pending_marks.add(name)
        await _send_frame(dialect.media_frame(stream_id, base64.b64encode(payload).decode("ascii")))
        await _send_frame(dialect.mark_frame(stream_id, name))

    async def _push_downlink(pcm: bytes) -> None:
        data = down_resampler.process(pcm) if down_resampler else pcm
        out_ulaw.extend(ulaw_encode(data))
        if len(out_ulaw) >= _MIN_MEDIA_BYTES:
            payload = bytes(out_ulaw)
            out_ulaw.clear()
            await _send_media(payload)

    async def _flush_downlink() -> None:
        if not out_ulaw:
            return
        # Pad short tails to the provider minimum with μ-law silence.
        payload = bytes(out_ulaw) + ULAW_SILENCE * max(0, _MIN_MEDIA_BYTES - len(out_ulaw))
        out_ulaw.clear()
        await _send_media(payload)

    async def _recv_loop() -> None:
        """Provider frames → PCM into the session; mark echoes → playback acks."""
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw = msg.get("text")
                if not raw:
                    continue
                try:
                    frame = json.loads(raw)
                except ValueError:
                    continue
                event = frame.get("event")
                if event == "media":
                    payload = dialect.media_bytes(frame)
                    if payload:
                        pcm = ulaw_decode(payload)
                        if up_resampler:
                            pcm = up_resampler.process(pcm)
                        if pcm:
                            await audio_queue.put(pcm)
                elif event == "mark":
                    name = dialect.mark_name(frame)
                    if not name:
                        continue
                    if name in ignored_marks:
                        ignored_marks.discard(name)
                        continue
                    pending_marks.discard(name)
                    try:
                        offset = int(name)
                    except ValueError:
                        continue
                    line.acked(offset)
                    playback = getattr(session, "playback", None)  # None on the live pipeline
                    if playback is not None:
                        playback.on_playback_ack(offset / (TELEPHONY_SAMPLE_RATE / 1000))
                elif event == "stop":
                    logger.info("telephony_call_stopped", provider=dialect.name, call_id=info.get("call_id"))
                    break
                elif event == "dtmf":
                    digit = dialect.dtmf_digit(frame)
                    logger.info("telephony_dtmf", provider=dialect.name)  # never the key itself
                    submit = getattr(session, "submit_dtmf", None)
                    if digit and callable(submit):
                        submit(str(digit))
                elif event == "error":
                    logger.warning("telephony_provider_error", provider=dialect.name, detail=str(frame)[:300])
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning("telephony_recv_error", provider=dialect.name, error=str(e))
        finally:
            await audio_queue.put(b"")
            # Caller hung up (or the stream stopped): end the session now
            # instead of waiting for the STT silence timeout.
            await session.close()

    async def _phone_stream():
        while True:
            chunk = await audio_queue.get()
            if not chunk:
                break
            yield chunk

    # Events that follow *completed* speech (turn reply spoken, filler or listening sound spoken,
    # turn wrapped up, session over) — the only safe points to flush the
    # sub-minimum downlink tail. Flushing on every non-audio event would pad
    # mid-utterance (AgentTextDelta interleaves with AudioOutput while TTS
    # streams), stitching audible silence gaps into continuous speech.
    flush_events = (AgentTextDone, FillerSpoken, BackchannelSpoken, TurnMetricsEvent, SessionEnded)

    recv_task = asyncio.create_task(_recv_loop())
    try:
        async with aclosing(session.run(_phone_stream())) as event_iter:
            async for event in event_iter:
                if isinstance(event, AudioOutput):
                    await _push_downlink(event.data)
                elif isinstance(event, flush_events):
                    await _flush_downlink()
    finally:
        if not recv_task.done():
            recv_task.cancel()
        await asyncio.gather(recv_task, *clear_tasks, return_exceptions=True)
        try:
            await session.close()
        except Exception as e:
            logger.debug("telephony_session_close_suppressed", error=str(e))
        try:
            await ws.close()
        except Exception:
            pass
        logger.info("telephony_ws_disconnected", provider=dialect.name)


# Pre-2.7.17 spelling; same coroutine.
_serve_media_ws = serve_media_ws
