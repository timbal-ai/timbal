"""OpenAI GPT-Live (``gpt-live-1.2``) — full-duplex voice with a Timbal Agent as the backend.

GPT-Live is neither the cascaded STT → Agent → TTS pipeline
(:class:`~timbal.voice.VoiceSession`) nor a turn-based speech-to-speech model
(:class:`~timbal.voice.RealtimeSession`). Measured against the API
(2026-09-14, primary WebSocket, ``audio/pcm`` @ 24 kHz):

* **Full duplex, wall-clock paced.** The server emits one 100 ms PCM frame
  every 100 ms from ``session.started`` until ``session.closed`` — digital
  silence while nobody speaks, speech embedded in the same stream. There is
  no "turn": no start/done markers around a reply, no audio-done event, and
  a client-side playback queue never holds more than network jitter. What
  the caller heard *is* the output transcript, because speech is voiced at
  1x and stops when the model stops.
* **Server-owned turn-taking.** The model listens while it speaks and
  handles barge-in itself. There is no client interrupt, no truncate, no
  VAD, no turn detector. Input audio must flow continuously (silence
  included) or the model has nothing to time against.
* **Transcripts are fragments with timeline stamps.** ``session.input_transcript.delta``
  / ``session.output_transcript.delta`` carry ``delta`` + ``start_ms`` /
  ``end_ms`` on the session clock. Fragments of both speakers may overlap.
  Rows (turn-ish groupings) are a client heuristic: this module groups by
  gap on the session timeline and closes rows on a wall-clock timer.
* **Delegation.** The model decides when it needs a backend and sends
  ``session.delegation.created`` — metadata only, no task text. The client
  reconstructs the request from the transcript, runs the backend, and
  streams results back: ``session.thinking.append`` (quiet context) and
  ``session.commentary.append`` (spoken, paraphrased). Speech continues
  while the backend works ("Checking." … result). Interrupting speech does
  not cancel backend work.

:class:`OpenAILiveClient` is the transport (raw ``websockets``; the installed
``openai`` SDK predates the ``live`` namespace). :class:`LiveSession` adapts it
onto the :class:`~timbal.voice.VoiceSessionEvent` vocabulary and runs a
:class:`~timbal.core.agent.Agent` per delegation — tools, tracing, memory
chaining, approvals and suspensions all behave as in the cascaded session;
only the mouth and ears are OpenAI's.

Pricing (launch): $0.05 / minute of session, billed per second, reported as
``session.usage.updated`` / ``session.closed`` ``usage.seconds``. The backend
Agent bills through its own model as usual.

Requires ``websockets`` and ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import asyncio
import base64
import bisect
import contextlib
import contextvars
import json
import os
import re
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from uuid_extensions import uuid7

from ..core.session_scheduler import Followup, is_parked, take_followup
from ..core.voice_context import CURRENT_VOICE_SESSION
from ..state import get_run_context, set_run_context
from ..state.background import Announce, BackgroundTaskStore, SessionEvent, SessionEventSource, format_session_notice
from ..state.context import RunContext
from ..state.tracing.providers import TRACING_UNSET
from ..types.content import TextContent
from ..types.events import ApprovalEvent, InteractionEvent, OutputEvent, StartEvent
from ..types.events.delta import DeltaEvent, Text, TextDelta, ToolUse
from ..types.message import Message
from .config import normalize_hangup_grace_secs
from .dtmf import DEFAULT_DTMF_TIMEOUT_SECS, KeypadBuffer
from .events import (
    AgentApproval,
    AgentInteraction,
    AgentStatus,
    AgentTextDelta,
    AgentTextDone,
    AudioOutput,
    DelegationCreated,
    DelegationResult,
    EventTurnStarted,
    SessionEnded,
    SessionError,
    SessionStarted,
    TranscriptCommitted,
    TranscriptEntry,
    TranscriptPartial,
    VoiceSessionEvent,
)
from .language import normalize_language_tag, reply_language_instruction
from .live_language import live_language_rule
from .metrics import TurnMetrics, TurnMetricsEvent
from .prompt import LIVE_TOOL_LIMIT, VOICE_TOOL_GUIDANCE, compose_voice_system_prompt, live_tool_line
from .providers import AudioInputConfig, AudioOutputConfig
from .session import VoiceSession, _answers_farewell, _caller_ends_call
from .turn_detection import (
    _LEADING_INTERRUPT,
    _ends_unfinished,
    _is_interrupt_command,
    _normalize_spoken,
    _reads_unfinished,
)

if TYPE_CHECKING:
    from ..core.agent import Agent

logger = structlog.get_logger("timbal.voice.openai_live")

LIVE_URL = "wss://api.openai.com/v1/live/sessions"
DEFAULT_MODEL = "gpt-live-1.2"
DEFAULT_VOICE = "marin"
PRICE_PER_MINUTE_USD = 0.05
SPEECH_EAGERNESS = frozenset({"low", "medium", "high"})
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
SESSION_RUN_NAME = "voice_live_session"
"""Path of the per-call run persisted at close (see :attr:`LiveSession.session_run`)."""

_PCM16 = frozenset({"pcm_s16le", "linear16", "pcm16", "pcm"})
_PCMU = frozenset({"pcmu", "mulaw", "ulaw", "g711_ulaw", "g711u"})
_PCMA = frozenset({"pcma", "alaw", "g711_alaw", "g711a"})

# Appends are capped at 500 tokens by the API. ~4 chars/token, with headroom.
_APPEND_MAX_CHARS = 1400
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
# Only acknowledgments and fillers. A rejection or a request to wait changes
# what the caller wants, even if it is just one word.
_BACKCHANNEL = re.compile(
    r"(?:(?:ok(?:ay)?|k|yes|yeah|yep|yup|sure|right|alright|fine|great|good|cool|thanks?|thank you|please|"
    r"go ahead|got it|i see|mm+-?hm+|mhm+|uh-?huh|hm+|mm+|oh|ah|aha|wow|nice|perfect|exactly|"
    r"hello|hi|hey|vale|sí|si|claro|bueno|bien|gracias|d'acord|d'accord|oui|ja|okey)"
    r"[.,!?…]*\s*){1,4}"
)
# Same-turn objections must be complete clauses. In particular, "don't want
# that" can be a refusal, while "don't want that robot" qualifies the request.
_CALL_OBJECT = r"(?:me|us|(?:the|my|our|this|that) (?:call|line|caller))"
_TRANSFER_OBJECTION = re.compile(
    r"(?:(?:please|por favor|si us plau) )?(?:"
    r"never ?mind|(?:cancel|stop)(?: it| that| (?:the |that |this )?transfer\b.*)?|"
    r"(?:hold on|wait|espera)(?: (?:a |one |just a |un )?(?:sec(?:ond)?|minute|momento?|segundo?|minuto?))?|"
    r"(?:no )?(?:i |we )?(?:don'?t|do not)(?: "
    r"(?:want (?:that|this|it|(?:(?:a|the|this|that) transfer|to be transferred)\b.*)|"
    rf"(?:transfer|connect)(?: {_CALL_OBJECT}\b.*| (?:to|with) .+)?|"
    rf"put {_CALL_OBJECT} through\b.*|send {_CALL_OBJECT}(?: (?:to|through|over|on|back)\b.*)?|"
    r"do (?:that|it)))?|"
    r"(?:mejor|millor) no|no (?:ho vull|lo quiero)|"
    r"no (?:(?:quiero|vull) que )?(?:me |em |m')?(?:lo |la |el |l')?"
    r"(?:pases|pase|passis|passeu|transfieras|transfiera|transfereixis|connectis|conectes)"
    r"\b.*"
    r")(?: please| por favor| si us plau)?"
)
_TRANSFER_DECLINE = re.compile(
    r"\bno(?:[ ,]+no)*(?:[ ,]+(?:thanks?|thank you|gracias|gràcies|please|por favor|si us plau))?$"
)
# These fragments can lead into either a withdrawal or a qualification.
# A repeated "no" without final punctuation can still become "no, no robot".
_TRANSFER_PREFIX = re.compile(
    r"\bno(?:[ ,]+no)+[ ,…-]*$|"
    r"\bno (?:m'|(?:me|em|ho|lo|ens|nos|quiero|vull)\b)|"
    r"\b(?:(?:i|we) (?:don'?t|do not)(?: want)?|(?:don'?t|do not) want|not)[ ,.¡¿…-]*$"
)
_TRANSFER_QUESTIONS = {
    "en": "Do you still want me to transfer your call?",
    "es": "¿Quieres que te pase la llamada?",
    "ca": "Vols que et passi la trucada?",
}
_TRANSFER_CONFIRM_SECS = 15.0
# The voice may rephrase the question. Match only positive, destination-free
# questions: "Should I cancel the transfer?" would invert a yes.
_TRANSFER_QUESTION_TEXT = re.compile(
    r"(?:(?:(?:do you (?:still )?want|would you (?:still )?like) me to|should i) "
    r"(?:transfer (?:you|your call)|put you through)|"
    r"(?:(?:aun|todavia) )?quieres que te (?:pase|transfiera)(?: la llamada)?|"
    r"(?:encara )?vols que et (?:passi|transfereixi)(?: la trucada)?)"
)
_TRANSFER_YES = re.compile(
    r"(?:yes(?: please| go ahead| transfer me)?|go ahead|si(?: por favor| si us plau| sisplau| endavant)?|endavant)"
)


def _is_transfer_decline(sentence: str) -> bool:
    """A final 'no' can follow an acknowledgement even when ASR omits the comma."""
    decline = _TRANSFER_DECLINE.search(sentence)
    if decline is None:
        return False
    # "Okay no" is a refusal. "Tell them I said no" is part of the request.
    prefix = sentence[: decline.start()].rpartition(",")[2].strip()
    return not prefix or _BACKCHANNEL.fullmatch(prefix) is not None


# A caller's transcript that stays this quiet is a finished sentence (see ``_settle_request``).
_SETTLE_QUIET_SECS = 0.25
# ``end_call`` / ``transfer_call``: how long the goodbye may take to start, and the
# silence after it that counts as "said". A relay starts 1-1.5 s after its result is
# appended (measured on gpt-live-1.2); a model that said goodbye while the agent ran
# says nothing more, and the caller then sits in that silence until the line drops.
_GOODBYE_START_SECS = 3.0
_GOODBYE_QUIET_SECS = 0.8
_GOODBYE_MAX_SECS = 30.0
# The caller's words arrive this long after they said them, at most (1-1.5 s, measured). ``commit_hangup``
# waits it out after the goodbye: a "wait" said over it has to be read before the line drops.
_CALLER_TRANSCRIPT_LAG_SECS = 1.5
# Told what the caller typed or tapped, the voice model may delegate by itself. For this long after the note, a
# request with nothing from the caller around it is held for their words (:meth:`LiveSession._hold_request`).
_ENTRY_ECHO_SECS = 3.0
# ``notify``: how long the voice model must have been quiet before the agent speaks up on its own, and how often
# the line is looked at while it is not ("the caller has finished" has no event).
_EVENT_QUIET_SECS = 0.8
_EVENT_POLL_SECS = 0.1
# Handed over when the agent's run ends with no text (an empty answer, a turn cut before its
# answer). A delegation ends on the wire only with an append: without one the voice model
# has said it is checking and goes on waiting, and asked whether it is still there answers
# that it is taking a while (seen on gpt-live-1.2), for an answer that is not coming. It
# does not say that nothing was done: a tool of the run may have acted before the answer
# came out empty.
_NO_ANSWER = (
    "No answer came back for this request, so what came of it is not known. Tell the caller you could not "
    "confirm it right now and offer to check."
)
TRANSFER_TIMEOUT_SECS = 30.0
# After ``session.closed`` nothing more is owed on the socket, and the service takes ~2 s to
# answer the close frame: every hangup waited that long for it.
_WS_CLOSE_TIMEOUT_SECS = 0.5
# The opener rides ``session.start``; if the model has said nothing this long after, ask again.
_GREETING_NUDGE_SECS = 3.0

LIVE_BACKEND_NOTE = (
    "This is a phone-style voice call. A voice model speaks to the caller and relays what you answer in its own "
    "words, so write for the ear: the facts in short plain sentences, no markdown, lists, links or emoji."
)


# A provider can put the function name and arguments into ordinary assistant
# text. Even the prose following that header can be a made-up result.
_TEXT_CALL = re.compile(r'(?<![\w.-])([\w.-]+)\s*(?:\(\s*)?\{\s*["}]')


def _has_text_call(text: str, agent: Any) -> bool:
    """Only treat a call-shaped block naming an actual capability as a leaked call."""
    names = {getattr(tool, "name", None) for tool in getattr(agent, "tools", ()) or ()}
    return any(m[1] in names or m[1].removeprefix("functions.") in names for m in _TEXT_CALL.finditer(text))


def _wire_format(sample_rate: int, encoding: str) -> dict[str, Any]:
    enc = encoding.lower()
    if enc in _PCM16:
        if sample_rate not in (16_000, 24_000):
            raise ValueError(f"GPT-Live PCM supports 16000 or 24000 Hz, got {sample_rate}")
        return {"type": "audio/pcm", "rate": sample_rate}
    if enc in _PCMU:
        return {"type": "audio/pcmu", "rate": 8000}
    if enc in _PCMA:
        return {"type": "audio/pcma", "rate": 8000}
    raise ValueError(f"Unsupported GPT-Live audio encoding: {encoding!r}")


def resolve_live_audio_format(sample_rate: int, encoding: str, *, paced: bool) -> tuple[int, str]:
    """Validate before pinning paced tracks to PCM16 so unsupported codecs still fall back."""
    fmt = _wire_format(24_000 if paced else int(sample_rate), encoding)
    return (24_000, "pcm_s16le") if paced else (fmt["rate"], encoding)


def _wire_voice(voice: str | dict[str, Any]) -> str | dict[str, Any]:
    """``audio.output.voice``: a built-in voice by its name, a saved one as ``{"id": ...}``.

    A saved voice (``POST /v1/audio/voices``, ids ``voice_…``) is taken only
    in the object form. Its id as a plain string is refused, with an error
    that does not name the voice: ``Session access denied``.
    """
    if isinstance(voice, str) and voice.startswith("voice_"):
        return {"id": voice}
    return voice


def _resolve_api_key(explicit: str | SecretStr | None) -> str:
    if isinstance(explicit, SecretStr):
        explicit = explicit.get_secret_value()
    key = explicit or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY or pass api_key to OpenAILiveClient.")
    return key


def split_for_append(text: str, max_chars: int = _APPEND_MAX_CHARS) -> list[str]:
    """Split backend text into append-sized chunks on sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    cur = ""
    for sent in _SENTENCE_END.split(text):
        if not sent:
            continue
        while len(sent) > max_chars:  # single overlong sentence: hard-cut
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(sent[:max_chars])
            sent = sent[max_chars:]
        if cur and len(cur) + 1 + len(sent) > max_chars:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class LiveTransport(ABC):
    """Bidirectional GPT-Live connection. One instance == one session.

    ``connect`` performs ``session.start`` and resolves on ``session.started``.
    ``events`` yields raw server events (dicts) and ends when the socket
    closes. ``send`` ships a raw client command. ``close`` performs the
    graceful ``session.close`` → ``session.closed`` handshake and returns the
    final ``usage`` (``None`` when unconfirmed).
    """

    @abstractmethod
    async def connect(self) -> dict[str, Any]: ...

    @abstractmethod
    async def send_audio(self, chunk: bytes) -> None: ...

    @abstractmethod
    async def send(self, event: dict[str, Any]) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[dict[str, Any]]: ...

    @abstractmethod
    async def close(self, timeout: float = 15.0) -> dict[str, Any] | None: ...

    def add_startup_input(self, items: list[dict[str, Any]]) -> bool:  # noqa: ARG002
        """Put ``items`` ahead of the history sent with ``session.start``.

        Returns False when the transport cannot (it is connected already, or
        has no startup history): the caller then says it after the start.
        """
        return False

    async def reconnect(self, *, input: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Open a *replacement* session after an unexpected drop.

        A fork (``/live/sessions/{id}/fork``) needs a finalized stored
        recording, which does not exist mid-call, so recovery is a fresh
        ``session.start`` seeded with ``input`` (Responses-style message items
        rebuilt from the transcript). New session id, timeline restarts at 0.
        Default: unsupported.
        """
        raise NotImplementedError("transport does not support reconnect")

    @property
    def finalized(self) -> bool:
        """True once ``session.closed`` was received — the drop was not unexpected."""
        return False


class OpenAILiveClient(LiveTransport):
    """Primary WebSocket to ``wss://api.openai.com/v1/live/sessions``.

    ``delegation`` — ``"client"`` (default; a :class:`LiveSession` answers
    delegations with a Timbal Agent) or a full ``{"type": "responses", ...}``
    dict for OpenAI-managed Responses delegation. ``voice`` is a built-in
    voice's name or a saved voice's id (``voice_…``, sent as ``{"id": ...}``).
    ``input`` seeds prior text history (Responses-style message items).
    ``speech_eagerness`` (``"low"`` | ``"medium"`` | ``"high"``, fixed at
    startup) is how readily the model starts a reply in a pause; None leaves
    the service default (medium). ``extra`` merges into the ``session`` object
    verbatim (``store``, future fields).
    """

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        model: str = DEFAULT_MODEL,
        instructions: str = "",
        voice: str | dict[str, Any] | None = DEFAULT_VOICE,
        sample_rate: int = 24_000,
        encoding: str = "pcm_s16le",
        delegation: Literal["client"] | dict[str, Any] = "client",
        input: list[dict[str, Any]] | None = None,
        speech_eagerness: Literal["low", "medium", "high"] | None = None,
        extra: dict[str, Any] | None = None,
        url: str = LIVE_URL,
        connect_timeout: float = 20.0,
        safety_identifier: str | None = None,
    ) -> None:
        self._api_key_explicit = api_key
        self.model = model
        self.instructions = instructions
        self.voice = voice
        self.sample_rate = sample_rate
        self.encoding = encoding
        self.delegation = delegation
        self.input = input
        if speech_eagerness is not None and speech_eagerness not in SPEECH_EAGERNESS:
            raise ValueError(f"speech_eagerness must be one of {sorted(SPEECH_EAGERNESS)}, got {speech_eagerness!r}")
        self.speech_eagerness = speech_eagerness
        self.extra = extra or {}
        self.url = url
        self.connect_timeout = connect_timeout
        self.safety_identifier = safety_identifier

        self._ws: Any = None
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._reader: asyncio.Task | None = None
        self._started: asyncio.Future[dict[str, Any]] | None = None
        self._closed_event: asyncio.Future[dict[str, Any]] | None = None
        self.session: dict[str, Any] | None = None
        self.usage_seconds: float | None = None
        self.context_usage_ratio: float | None = None
        self.close_reason: str | None = None

    # -- Session config -------------------------------------------------------

    def session_config(self) -> dict[str, Any]:
        audio: dict[str, Any] = {"format": _wire_format(self.sample_rate, self.encoding)}
        if self.voice:
            audio["output"] = {"voice": _wire_voice(self.voice)}
        cfg: dict[str, Any] = {"model": self.model, "audio": audio}
        if self.instructions:
            cfg["instructions"] = self.instructions
        cfg["delegation"] = {"type": "client"} if self.delegation == "client" else dict(self.delegation)
        if self.input:
            cfg["input"] = list(self.input)
        if self.speech_eagerness:
            cfg["speech_eagerness"] = self.speech_eagerness
        cfg.update(self.extra)
        return cfg

    def add_startup_input(self, items: list[dict[str, Any]]) -> bool:
        if self._ws is not None:
            return False
        self.input = [*items, *(self.input or [])]
        return True

    # -- LiveTransport --------------------------------------------------------

    async def connect(self) -> dict[str, Any]:
        from websockets.asyncio.client import connect as ws_connect

        headers = {"Authorization": f"Bearer {_resolve_api_key(self._api_key_explicit)}"}
        if self.safety_identifier:
            headers["OpenAI-Safety-Identifier"] = self.safety_identifier
        loop = asyncio.get_running_loop()
        self._started = loop.create_future()
        self._closed_event = loop.create_future()
        t0 = time.monotonic()
        from websockets.exceptions import InvalidStatus

        try:
            self._ws = await asyncio.wait_for(
                ws_connect(
                    self.url,
                    additional_headers=headers,
                    max_size=None,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=_WS_CLOSE_TIMEOUT_SECS,
                ),
                self.connect_timeout,
            )
        except InvalidStatus as e:
            status = e.response.status_code
            if status in (401, 403):
                raise ConnectionError(
                    f"GPT-Live rejected OPENAI_API_KEY (HTTP {status}). Check the key this process was started "
                    "with: the environment wins over a .env file, and the key needs access to the Live API."
                ) from e
            raise ConnectionError(f"GPT-Live WebSocket handshake failed (HTTP {status})") from e
        self._reader = asyncio.create_task(self._read_loop(), name="openai-live-reader")
        try:
            await self.send({"type": "session.start", "event_id": "session_start", "session": self.session_config()})
            started = await asyncio.wait_for(asyncio.shield(self._started), self.connect_timeout)
        except TimeoutError:
            await self._abort()
            raise ConnectionError("GPT-Live: no session.started within connect_timeout") from None
        except BaseException:
            # ``session.start`` was refused (no credits, unknown voice, bad config) or the
            # caller gave up. No session exists, so there is no ``session.closed`` to wait
            # for: leaving the socket open made ``close()`` sit out its whole timeout.
            await self._abort()
            raise
        self.session = started.get("session") or {}
        logger.info(
            "openai_live_started",
            session_id=self.session.get("id"),
            model=self.model,
            connect_ms=round((time.monotonic() - t0) * 1000),
        )
        return started

    async def send_audio(self, chunk: bytes) -> None:
        # Audio is a lossy uplink by nature: a chunk that lands on a dead or
        # reconnecting socket is dropped, not an error (the mic keeps running).
        if not chunk or self._ws is None:
            return
        with contextlib.suppress(ConnectionError):
            await self.send({"type": "session.input_audio.append", "audio": base64.b64encode(chunk).decode("ascii")})

    async def reconnect(self, *, input: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        await self._abort()
        # A refused reconnect can leave an error and the reader's end marker
        # behind. Neither belongs to the next socket.
        self._queue = asyncio.Queue()
        self.session = None
        if input is not None:
            self.input = input
        self.close_reason = None
        return await self.connect()

    @property
    def finalized(self) -> bool:
        return self._closed_event is not None and self._closed_event.done()

    async def send(self, event: dict[str, Any]) -> None:
        if self._ws is None:
            raise ConnectionError("GPT-Live transport is not connected")
        from websockets.exceptions import ConnectionClosed

        try:
            await self._ws.send(json.dumps(event))
        except ConnectionClosed as e:
            raise ConnectionError(f"GPT-Live connection closed: {e}") from e

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            ev = await self._queue.get()
            if ev is None:
                return
            yield ev

    async def close(self, timeout: float = 15.0) -> dict[str, Any] | None:
        if self._ws is None:
            return None
        usage: dict[str, Any] | None = None
        try:
            if self.session is None:
                # Never started: nothing to finalize, nothing will answer ``session.close``.
                pass
            elif self._closed_event is not None and not self._closed_event.done():
                with contextlib.suppress(ConnectionError):
                    await self.send({"type": "session.close"})
                try:
                    closed = await asyncio.wait_for(asyncio.shield(self._closed_event), timeout)
                    usage = closed.get("usage")
                except TimeoutError:
                    logger.warning("openai_live_close_unconfirmed", session_id=(self.session or {}).get("id"))
            elif self._closed_event is not None:
                usage = self._closed_event.result().get("usage")
        finally:
            await self._abort()
        return usage

    # -- Convenience commands ---------------------------------------------------

    async def append_instructions(self, content: str, *, delegation_id: str | None = None, event_id: str | None = None):
        await self._append("session.instructions.append", content, delegation_id, event_id)

    async def append_thinking(self, content: str, *, delegation_id: str | None = None, event_id: str | None = None):
        await self._append("session.thinking.append", content, delegation_id, event_id)

    async def append_commentary(self, content: str, *, delegation_id: str | None = None, event_id: str | None = None):
        await self._append("session.commentary.append", content, delegation_id, event_id)

    async def mute(self) -> None:
        await self.send({"type": "session.input_audio.mute"})

    async def unmute(self) -> None:
        await self.send({"type": "session.input_audio.unmute"})

    async def _append(self, typ: str, content: str, delegation_id: str | None, event_id: str | None) -> None:
        ev: dict[str, Any] = {"type": typ, "delegation_id": delegation_id, "content": content}
        if event_id:
            ev["event_id"] = event_id
        await self.send(ev)

    # -- Internal ----------------------------------------------------------------

    async def _read_loop(self) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            async for raw in self._ws:
                try:
                    ev = json.loads(raw)
                except (TypeError, ValueError):
                    logger.warning("openai_live_bad_frame")
                    continue
                typ = ev.get("type")
                if typ == "session.started" and self._started and not self._started.done():
                    self._started.set_result(ev)
                elif typ == "error" and self._started and not self._started.done():
                    err = ev.get("error") or {}
                    self._started.set_exception(
                        ConnectionError(f"GPT-Live session.start rejected: {err.get('message') or json.dumps(err)}")
                    )
                elif typ == "session.usage.updated":
                    self.usage_seconds = (ev.get("usage") or {}).get("seconds", self.usage_seconds)
                    self.context_usage_ratio = (ev.get("context_window") or {}).get("usage_ratio")
                elif typ == "session.closed":
                    self.usage_seconds = (ev.get("usage") or {}).get("seconds", self.usage_seconds)
                    self.close_reason = ev.get("reason")
                    if self._closed_event and not self._closed_event.done():
                        self._closed_event.set_result(ev)
                await self._queue.put(ev)
        except ConnectionClosed as e:
            if self._started and not self._started.done():
                self._started.set_exception(ConnectionError(f"GPT-Live connection closed during start: {e}"))
            logger.debug("openai_live_ws_closed", code=getattr(e, "code", None))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("openai_live_reader_error", error=str(e), exc_info=True)
            await self._queue.put({"type": "error", "error": {"message": f"transport: {e}"}})
        finally:
            await self._queue.put(None)

    async def _abort(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if self._reader is not None and not self._reader.done():
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        self._reader = None


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


class TranscriptFragment(BaseModel):
    """One ``*_transcript.delta`` as received: verbatim text + session-timeline interval [start_ms, end_ms)."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    delta: str
    start_ms: int
    end_ms: int
    generation: int = 0
    """Which session of the call it came from: 0, then +1 per reconnect. A replacement
    session's clock restarts at 0, so ``*_ms`` only compare within one generation."""


# Punctuation GPT-Live ships as the *next* fragment ("Fine" / ". Actually"):
# it belongs to the row that just closed, not at the head of a new one.
_LEADING_PUNCT = " .,;:!?"
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
# "Hola ,quería" → "Hola, quería": a mark that arrived as the head of the next fragment
# (" ," then "quería") has its space on the wrong side. Only before a letter or an opening
# mark: a number after a mark (" .5") gets no space put into it.
_SPACE_WRONG_SIDE_OF_PUNCT = re.compile(r"\s+([.,;:!?]+)(?=[^\W\d_]|[¿¡])")
# "Um.I tried" → "Um. I tried" — only lower→Upper across a mark, so "e.g." and ".com" stay.
_MISSING_SPACE_AFTER_PUNCT = re.compile(r"(?<=[a-zà-ÿ])([.!?])(?=[A-ZÀ-Ý])")


def _tidy_row_text(text: str) -> str:
    """Row text as read: no head punctuation, no ``"Um ."`` (space before a mark), trimmed."""
    t = _SPACE_WRONG_SIDE_OF_PUNCT.sub(r"\1 ", text)
    t = _SPACE_BEFORE_PUNCT.sub(r"\1", t)
    t = _MISSING_SPACE_AFTER_PUNCT.sub(r"\1 ", t)
    return (t.lstrip(_LEADING_PUNCT) if t.strip(_LEADING_PUNCT) else t).strip()


class _Row:
    __slots__ = ("began", "end_ms", "entry", "fragments", "metrics_done", "start_ms", "text")

    def __init__(self, frag: TranscriptFragment):
        self.text = frag.delta.lstrip(_LEADING_PUNCT) if frag.delta.strip(_LEADING_PUNCT) else frag.delta
        self.start_ms = frag.start_ms
        # Orders rows across the call: a replacement session's clock restarts at 0.
        self.began = (frag.generation, frag.start_ms)
        self.end_ms = frag.end_ms
        self.fragments = [frag]
        # Set once the row has been emitted as committed/done; a late fragment
        # re-opening the row then rewrites this entry instead of adding another.
        self.entry: TranscriptEntry | None = None
        self.metrics_done = False

    def add(self, frag: TranscriptFragment) -> None:
        self.text += frag.delta
        self.end_ms = max(self.end_ms, frag.end_ms)
        self.fragments.append(frag)


DelegationPromptBuilder = Callable[["LiveSession", str], str]
"""``(session, delegation_id) -> prompt text`` for the backend agent."""


def default_delegation_prompt(session: LiveSession, delegation_id: str) -> str:
    """Transcript since the previous delegation, both speakers, plus the open rows.

    The wire event carries no task text (by design: the model may delegate on a
    half-finished sentence). The agent sees what was said since it last helped
    and is told the last user line is the request. One line per stretch of a
    speaker's speech, in the order the stretches began: the two speakers talk
    over each other and their fragments arrive interleaved, so lines in arrival
    order cut both sentences into pieces ("assistant: un moment / user: y /
    assistant: ito"). A line the other speaker talked over says so.
    """
    context = session.delegation_context(delegation_id)
    rows = [r for r in session.transcript_since_last_delegation() if r.delta]
    if not rows:
        return context + "The caller asked for help but no transcript is available yet. Ask what they need."
    return _DELEGATION_PREAMBLE + "\n\n" + context + "\n".join(_conversation(rows))


def _conversation(rows: list[TranscriptFragment]) -> list[str]:
    lines = []
    for i, row in enumerate(rows):
        over = any(
            o.role != row.role and o.generation == row.generation and o.start_ms < row.start_ms < o.end_ms
            for o in rows[:i]
        )
        lines.append(f"{row.role}{' (speaking over the other)' if over else ''}: {row.delta}")
    return lines


# What a run is told before the transcript. Everything from "The voice layer repeats" on is
# there because the reply is said to a person as fact: asked only for "the facts to relay", a
# backend with no tool for a request made them up (an order "noted", its total, a returns
# policy) after collecting an address for an order it had no way to place. Naming the kinds of
# guess matters: told only not to guess, it stopped inventing results and started inventing
# ways round ("you can order on our website", "ask the courier").
_DELEGATION_PREAMBLE = (
    "You are the backend for a live voice assistant. Below is the conversation since you last helped "
    "(`assistant` lines were spoken by the voice layer, not by you). Transcripts may contain ASR errors and "
    "self-corrections; prefer the latest statement. Handle the caller's most recent request. Reply with the "
    "facts to relay — short, plain sentences, no markdown, no greetings. If a required detail is missing, "
    "state exactly what to ask for. The voice layer repeats your reply to the caller as fact, and the caller "
    "acts on it: state only what a tool returned or your instructions say, and say that something was done "
    "only when a tool call did it. If nothing you have can do or answer the request, say only that: it cannot "
    "be done, or you do not have that information, on this call. A price, a policy, a website, someone else "
    "to contact or any other way to get it done that you were not given is a guess: leave it out, and do not "
    "ask for details toward something you cannot do."
)


class LiveSession:
    """Voice session on a full-duplex GPT-Live transport with a Timbal Agent backend.

    Same calling convention as :class:`~timbal.voice.VoiceSession`: feed an
    async iterable of mic bytes (``audio_input`` encoding — keep it flowing,
    silence included) to :meth:`run` and consume
    :class:`~timbal.voice.VoiceSessionEvent`s.

    Event mapping:

    * ``session.output_audio.delta`` → :class:`AudioOutput` (continuous, 1x paced).
      ``drop_silence=True`` skips all-zero frames (bandwidth for WS clients that
      play as-they-arrive; keep ``False`` for telephony which needs the clock).
    * user fragments → :class:`TranscriptPartial` (row so far) while the row is
      open, :class:`TranscriptCommitted` when it closes.
    * assistant fragments → :class:`AgentTextDelta` per fragment,
      :class:`AgentTextDone` (``run_id=None`` — the voice model spoke, not a
      run) when the row closes, then :class:`TurnMetricsEvent` whose
      ``eou_to_first_audio_ms`` is measured on the *session timeline*
      (assistant ``start_ms`` − preceding user ``end_ms``), not wall clock.
    * ``session.delegation.created`` → :class:`DelegationCreated`; the agent
      runs; tool calls surface as :class:`AgentStatus` and quiet
      ``thinking.append`` progress; suspensions as :class:`AgentInteraction` /
      :class:`AgentApproval`; the final text goes back as ``commentary.append``
      chunks and :class:`DelegationResult`.

    Rows split when the next fragment starts more than ``row_gap_ms`` after
    the previous one ended on the *session clock* — the precise signal. A
    row also closes when the *other* speaker starts after its last known
    speech (turn boundary), so a user commit always precedes the reply's
    first delta. A wall-clock timer of ``row_gap_ms + row_close_slack_ms``
    finalizes a row once fragments stop arriving. Fragments land ~1–1.5 s
    behind the clock, unevenly, so a row's tail routinely arrives after
    either close: a timeline-contiguous late fragment re-opens the row —
    :class:`TranscriptCommitted` ``replace=True`` / :class:`AgentTextDelta`
    ``continues=True`` then a second :class:`AgentTextDone` — instead of
    starting a new one. Speakers overlap freely. There is no
    :class:`SessionInterrupted`: barge-in is server-side, and the assistant
    row text is what was heard.

    Delegations are serialized so agent memory chains ``parent_id`` in order;
    a delegation arriving while one runs waits and the model is told so.

    **Stale results.** Speech is not cancelled by backend work and vice versa,
    so an answer can land after the caller has moved on. If the caller said
    something substantive (not a backchannel like "okay"/"mm-hm") after the
    delegation was created, ``stale_policy`` decides: ``"thinking"`` (default)
    hands the answer to the model as quiet context with a note of what the
    caller said since — it speaks it only if still relevant; ``"drop"``
    discards it; ``"speak"`` ignores staleness. A newer delegation queued
    behind this one also marks it stale.

    **Reconnect.** An unexpected socket drop (no ``session.closed``) opens a
    replacement session up to ``reconnect_attempts`` times, seeded with the
    transcript so far as ``session.input`` (a fork needs a finalized stored
    recording, which does not exist mid-call). The mic uplink keeps running
    and drops chunks while disconnected; open rows are closed; in-flight
    delegations continue and answer into the new session. Clients see
    :class:`AgentStatus` ``"Reconnecting…"`` / ``"Reconnected"``. A
    ``session.closed`` the client did not request (safety, expiry) is final.
    """

    def __init__(
        self,
        transport: LiveTransport,
        agent: Agent | None = None,
        *,
        audio_input: AudioInputConfig | None = None,
        audio_output: AudioOutputConfig | None = None,
        model: str | None = None,
        parent_run_id: str | None = None,
        row_gap_ms: int = 800,
        row_close_slack_ms: int = 700,
        drop_silence: bool = False,
        record_audio: bool = False,
        delegation_prompt: DelegationPromptBuilder = default_delegation_prompt,
        delegation_timeout_secs: float | None = 120.0,
        delegation_settle_ms: int = 600,
        on_delegation: Callable[[LiveSession, str, str], Awaitable[str | None]] | None = None,
        reconnect_attempts: int = 3,
        reconnect_backoff_secs: tuple[float, ...] = (0.5, 1.0, 2.0),
        stale_policy: Literal["thinking", "drop", "speak"] = "thinking",
        greeting: str | None = None,
        call_context: dict[str, Any] | None = None,
        prompt_call_context_keys: list[str] | None = None,
        reply_language: str | None = None,
        hangup_grace_secs: float | None = None,
        dtmf_timeout_secs: float | None = DEFAULT_DTMF_TIMEOUT_SECS,
        session_id: str | None = None,
        recorder: Any = None,
        session_run: bool = True,
    ) -> None:
        self.transport = transport
        self.agent = agent
        self.audio_input = audio_input or AudioInputConfig(sample_rate=24_000)
        self.audio_output = audio_output or AudioOutputConfig(sample_rate=24_000)
        self.model = model
        self.parent_run_id = parent_run_id
        self.row_gap_ms = row_gap_ms
        self.row_close_slack_ms = row_close_slack_ms
        self.drop_silence = drop_silence
        self.delegation_prompt = delegation_prompt
        self.delegation_timeout_secs = delegation_timeout_secs
        self.delegation_settle_ms = delegation_settle_ms
        """How long a delegation may wait for the caller's sentence to finish arriving
        before its prompt is cut (transcripts trail the audio). Spent only when the
        caller was heard in the last ``delegation_settle_ms``; 0 never waits."""
        self.on_delegation = on_delegation
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_backoff_secs = reconnect_backoff_secs
        self.stale_policy = stale_policy
        self.call_context = dict(call_context or {})
        """Per-call identity (``rep_id``, ``from``, ...) planted on the run's
        session bag before the first delegation, for callable system prompts."""
        self.prompt_call_context_keys = list(prompt_call_context_keys or [])
        """The ``call_context`` fields the backend agent's system prompt may show
        (server config, as on :class:`~timbal.voice.VoiceSession`)."""
        self.reply_language = normalize_language_tag(reply_language)
        """BCP-47 tag the backend agent answers in (its text is relayed, so a reply in
        another language makes the voice model translate on the fly). None: it
        follows the caller's latest message."""
        self.hangup_grace_secs = normalize_hangup_grace_secs(hangup_grace_secs)
        #: Pause that ends a keypad entry (:meth:`submit_dtmf`); None ignores keypad digits.
        self.dtmf_timeout_secs = dtmf_timeout_secs
        self._keypad: KeypadBuffer | None = None
        #: Set by the transport on a phone call (see :class:`~timbal.voice.VoiceSession`).
        self.call_control: Any = None
        #: Hands this call to another number: ``await call_transferer(to)``, raising when the provider refuses.
        self.call_transferer: Callable[[str], Awaitable[None]] | None = None
        #: ``notify`` frames from the caller's device are not taken on this pipeline.
        self.client_events = False
        self.greeting = greeting
        """Opener instruction spoken before the caller talks (e.g. "Greet the
        caller in Spanish and ask how you can help"). Sent once, on the first
        session only — a replacement session is seeded with the transcript."""
        self.reconnects = 0
        # Bumped on every replacement session: the server timeline restarts at 0,
        # so ``*_ms`` values are only comparable within one generation.
        self._generation = 0
        if agent is None and on_delegation is None:
            logger.warning("openai_live_no_backend", hint="delegations will be answered with a 'no backend' note")

        self._event_queue: asyncio.Queue[VoiceSessionEvent | None] = asyncio.Queue()
        self._closed = False
        # Set while a session (any generation) is up; cleared for the span of
        # a reconnect so result delivery waits instead of hitting a dead socket.
        self._connected = asyncio.Event()
        # Fires when a replacement session comes up (or the session ends);
        # a fresh Event is swapped in per generation so a waiter that captured
        # the current one sees exactly "the next generation started".
        self._generation_event = asyncio.Event()
        self._rows: dict[str, _Row | None] = {"user": None, "assistant": None}
        # Most recently closed row per speaker. Fragments land unevenly behind
        # the session clock, so a row's tail routinely arrives after the row
        # was closed; if the tail is timeline-contiguous it re-opens this row.
        self._closed_rows: dict[str, _Row | None] = {"user": None, "assistant": None}
        self._row_timers: dict[str, asyncio.TimerHandle | None] = {"user": None, "assistant": None}
        self._fragments: list[TranscriptFragment] = []
        self._transcript: list[TranscriptEntry] = []
        # When each entry's row began, ``(generation, start_ms)``: an entry is made as its row
        # closes, and of two rows that overlap the one that began later may close first.
        self._transcript_starts: list[tuple[int, int]] = []
        self._metrics: list[TurnMetrics] = []
        self._turn_index = 0
        self._last_user_end_ms: int | None = None
        self._last_user_text = ""
        self._assistant_turn_first_audio_gap: float | None = None
        self._assistant_turn_speech_bytes = 0

        self._record_audio = record_audio
        self._in_chunks: list[bytes] = []
        self._out_chunks: list[bytes] = []
        self.speech_output_bytes = 0

        self._user_fragment_at: float | None = None  # monotonic, last caller fragment received
        self._user_fragment_seen = asyncio.Event()
        self._speech_at: float | None = None  # monotonic, last voiced (non-silent) output frame
        self._end_call_task: asyncio.Task | None = None
        self._leave_after: int | None = None
        self._empty_before_leave: str | None = None
        self._transfer_to: str | None = None
        self._confirming_transfer = False
        self._transfer_outcome: asyncio.Future[str] | None = None
        self._transfer_deadline: asyncio.Timeout | None = None
        self._taps = 0
        # What ``notify`` posted and no run has had yet, and the task that waits for the line to say it.
        self._events = BackgroundTaskStore()
        self._event_watch: asyncio.Task[None] | None = None
        self._event_turns: dict[str, Followup] = {}
        # What ``set_language`` told the voice model, for a replacement session.
        self._language_line: str | None = None
        self._delegation_lock = asyncio.Lock()
        self._delegation_tasks: set[asyncio.Task] = set()
        self._entry_told_at: float | None = None  # monotonic, last note about something typed or tapped
        self._held_requests: set[asyncio.Task] = set()
        self._delegations: dict[str, dict[str, Any]] = {}
        self._last_voice_request: str | None = None
        self._last_delegation_fragment_idx = 0
        self._typed_fragment_idx = 0  # how much of the conversation the last keypad entry's prompt had
        self._prompt_window: tuple[int, int] | None = None
        self._last_run_context: RunContext | None = None
        self._session_context: contextvars.Context | None = None
        self._keypad_ready = asyncio.Semaphore(0)
        # Voice-duration accounting across replacement sessions: snapshots are
        # per-session cumulative, so the dropped generations' totals are banked
        # in ``_usage_prior`` and the live one tracked in ``_usage_current``.
        self._usage_prior: float | None = None
        self._usage_current: float | None = None
        self._generation_started_at: float | None = None
        self.usage_confirmed = True
        """False when a generation ended without ``session.closed``: its seconds
        are the larger of the last snapshot and wall-clock elapsed, not billed truth."""
        self.close_reason: str | None = None
        # Ours, minted before the socket opens: recording stem, manifest and
        # platform upload path all key on it. Same contract as VoiceSession.
        self._session_id = session_id or uuid7(as_type="hex")
        self.live_session_id: str | None = None
        """OpenAI's ``live_…`` id for the current generation (after connect)."""
        self.started_at: float | None = None
        """Wall clock (``time.time()``) of ``session.started``; transcript offsets are relative to it."""
        self._recorder = recorder
        #: The caller refused to be recorded (:meth:`refuse_recording`).
        self.recording_refused = False
        self.recording_meta: dict[str, Any] | None = None
        self.session_run = session_run
        """Persist one ``voice_live_session`` run at close (usage seconds, summary,
        recording). Delegations are runs of their own; this is the one that
        exists when the model never delegated."""
        self.session_run_id: str | None = None
        self._prepare_lock = asyncio.Lock()
        self._run_started = False
        self._prepared_cleanup: asyncio.Task[None] | None = None
        self._prepared = False
        self._greeting_seeded = False

    # -- Public: identity ------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @session_id.setter
    def session_id(self, value: str) -> None:
        """Pin identity (host ``on_session_built`` hook). Retargets an opened
        recorder onto ``{id}.mp3``; refused after audio was written — see
        :attr:`VoiceSession.session_id`."""
        if not isinstance(value, str) or not _SESSION_ID_RE.fullmatch(value):
            raise ValueError(f"session_id must match [A-Za-z0-9_-]{{1,128}}, got {value!r}")
        recorder = self._recorder
        if recorder is not None:
            current = recorder.audio_path
            if current.stem != value:
                recorder.retarget(current.with_name(f"{value}{current.suffix}"))
        self._session_id = value

    @property
    def recorder(self) -> Any:
        return self._recorder

    @property
    def closed(self) -> bool:
        """``True`` once :meth:`close` ran. LiveKit checks this before putting
        the session on the air — ``VoiceSession`` exposes it; missing it here
        was an immediate ``AttributeError`` after ``pipeline=live`` joined."""
        return self._closed

    @property
    def usage_seconds(self) -> float | None:
        """Total voice seconds this session, all generations (None before any report)."""
        if self._usage_current is None and self._usage_prior is None:
            return None
        return round((self._usage_prior or 0.0) + (self._usage_current or 0.0), 3)

    # -- Public: recording -----------------------------------------------------

    @property
    def transcript(self) -> list[TranscriptEntry]:
        return list(self._transcript)

    @property
    def fragments(self) -> list[TranscriptFragment]:
        """Every transcript fragment as received, both speakers, in arrival order."""
        return list(self._fragments)

    @property
    def metrics(self) -> list[TurnMetrics]:
        return list(self._metrics)

    @property
    def input_audio(self) -> bytes:
        return b"".join(self._in_chunks)

    @property
    def output_audio(self) -> bytes:
        return b"".join(self._out_chunks)

    @property
    def delegations(self) -> dict[str, dict[str, Any]]:
        """``delegation_id → {offset_ms, created_at, prompt, result, run_id, error, ...}``."""
        return {k: dict(v) for k, v in self._delegations.items()}

    def transcript_since_last_delegation(self) -> list[TranscriptFragment]:
        """What both speakers said after the previous delegation's snapshot, one entry per row.

        A row is a stretch of one speaker's speech on the session clock (fragments
        no more than ``row_gap_ms`` apart). Rows come in the order they began, not
        the order their fragments arrived: while the speakers overlap the two
        streams interleave, and each row is still one sentence here.

        The snapshot falls wherever the assistant's fragments happened to be (it
        is usually saying it will check: "Un moment" / "ito, que lo compruebo"),
        so an assistant row that goes on past it is given whole, from its start.
        The caller's rows are not given again: what the previous snapshot held
        of them was that delegation's request.
        """
        cut, end = self._prompt_window or (self._last_delegation_fragment_idx, len(self._fragments))
        window = self._fragments[cut:end]
        return self._timeline_rows(self._assistant_row_before(cut, window) + window)

    def _assistant_row_before(self, cut: int, window: list[TranscriptFragment]) -> list[TranscriptFragment]:
        """The fragments before ``cut`` of the assistant row that goes on after it (``[]``: none does)."""
        nxt = next((f for f in window if f.role == "assistant" and f.delta), None)
        if nxt is None:
            return []
        head: list[TranscriptFragment] = []
        for f in reversed(self._fragments[:cut]):
            if f.role != "assistant" or not f.delta:
                continue
            if f.generation != nxt.generation or f.start_ms > nxt.start_ms or nxt.start_ms - f.end_ms > self.row_gap_ms:
                break
            head.append(f)
            nxt = f
        head.reverse()
        return head

    def _timeline_rows(self, frags: list[TranscriptFragment]) -> list[TranscriptFragment]:
        rows: list[TranscriptFragment] = []
        growing: dict[tuple[int, str], int] = {}  # (generation, role) → index of that speaker's latest row
        for f in frags:
            if not f.delta:
                continue
            key = (f.generation, f.role)
            i = growing.get(key)
            if i is not None and rows[i].start_ms <= f.start_ms and f.start_ms - rows[i].end_ms <= self.row_gap_ms:
                m = rows[i]
                rows[i] = m.model_copy(update={"delta": m.delta + f.delta, "end_ms": max(m.end_ms, f.end_ms)})
            else:
                growing[key] = len(rows)
                rows.append(f)
        # Stable: rows that began together keep arrival order; generations never mix (clocks restart).
        rows.sort(key=lambda r: (r.generation, r.start_ms))
        return [r.model_copy(update={"delta": _tidy_row_text(r.delta)}) for r in rows]

    # -- Public: control -------------------------------------------------------

    async def prepare(self) -> None:
        """Open the GPT-Live socket. SIP answers after this returns so the 200
        OK is not dead air. ``run()`` skips ``connect()`` when already prepared."""
        async with self._prepare_lock:
            if not self._closed:
                await self._ensure_connected()

    async def _ensure_connected(self) -> None:
        if self._prepared:
            return
        if self.greeting and not self._greeting_seeded:
            # The API's recipe: the opener as a developer message in the history
            # sent with ``session.start``, so the model has it before it first speaks.
            self._greeting_seeded = self.transport.add_startup_input(
                [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [
                            {"type": "input_text", "text": f"{self.greeting} Begin now, then pause and listen."}
                        ],
                    }
                ]
            )
        line = self._language_line
        told = line is None or self.transport.add_startup_input(self._language_items())
        started = await self.transport.connect()
        await self._sync_language(line if told else None)
        self._generation_started_at = time.monotonic()
        self.started_at = time.time()
        self.live_session_id = (started.get("session") or {}).get("id")
        self._prepared = True
        self._connected.set()

    async def run(self, audio_in: AsyncIterable[bytes]) -> AsyncIterator[VoiceSessionEvent]:
        if self._closed:
            yield SessionEnded()
            return
        if self._run_started:
            raise RuntimeError("LiveSession.run() is already running")
        self._run_started = True
        tasks: list[asyncio.Task] = []
        try:
            await self.prepare()
            if not self._closed:
                await self._seed_call_context()
                self._session_context = contextvars.copy_context()
                self._keypad_ready.release()
            if not self._closed:
                await self._emit(SessionStarted())
                self._watch_events()
                # Uplink + event drain before the opener: GPT-Live times speech
                # against the input clock, and greeting audio would otherwise sit
                # on the transport queue until we start listening.
                tasks.append(asyncio.create_task(self._forward_audio(audio_in), name="openai-live-uplink"))
                tasks.append(asyncio.create_task(self._process_events(), name="openai-live-events"))
                if self.greeting and self._greeting_seeded:
                    tasks.append(asyncio.create_task(self._greet_if_silent(), name="openai-live-greeting"))
                elif self.greeting:
                    await self.greet(self.greeting)

            while (ev := await self._event_queue.get()) is not None:
                yield ev
        except Exception as e:
            logger.error("openai_live_session_error", error=str(e), exc_info=True)
            yield SessionError(message=str(e))
        finally:
            await self.close()
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await self._cleanup()
        # Drain events queued by the close (row flushes, metrics). Never yield
        # from finally: the consumer may have closed the iterator itself.
        while not self._event_queue.empty():
            ev = self._event_queue.get_nowait()
            if ev is not None:
                yield ev
        yield SessionEnded()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._keypad is not None:
                # Keys still being collected were never a turn: the caller hung up first.
                await self._keypad.aclose()
            # A carrier can close the media stream before its transfer API
            # answers. Give an already sent request the same grace as VoiceSession.
            deadline = self._transfer_deadline
            if deadline is not None and not deadline.expired():
                when = asyncio.get_running_loop().time() + VoiceSession.TRANSFER_CLOSE_GRACE_SECS
                current = deadline.when()
                if current is None or when < current:
                    deadline.reschedule(when)
            # Wake anything parked on a reconnect that will now never happen.
            self._connected.set()
            self._generation_event.set()
            self._event_queue.put_nowait(None)
            if not self._run_started:
                # A SIP abandon timer can be cancelled while prepare() is
                # connecting. No run() will own cleanup in that case.
                self._prepared_cleanup = asyncio.create_task(self._close_prepared(), name="openai-live-close")
        if self._prepared_cleanup is not None and self._prepared_cleanup is not asyncio.current_task():
            await asyncio.shield(self._prepared_cleanup)

    async def _close_prepared(self) -> None:
        async with self._prepare_lock:
            if self._prepared or self._recorder is not None:
                await self._cleanup()
            else:
                self._settle_pending_events()

    async def say(self, text: str) -> None:
        """Have the voice model say (paraphrase) ``text`` now — outside any delegation."""
        await self.transport.send({"type": "session.commentary.append", "delegation_id": None, "content": text})

    async def instruct(self, text: str) -> None:
        """Append a session-level instruction (greeting, redirect, guardrail block)."""
        await self.transport.send({"type": "session.instructions.append", "delegation_id": None, "content": text})

    async def context(self, text: str) -> None:
        """Quiet context for the voice model (UI state, facts) — not spoken on append."""
        await self.transport.send({"type": "session.thinking.append", "delegation_id": None, "content": text})

    async def greet(self, instruction: str) -> None:
        """Ask for an opener on a running session (instruction, then a nudge)."""
        await self.instruct(instruction)
        await self.say("Begin the conversation now, following the instructions provided.")

    async def _greet_if_silent(self) -> None:
        """The opener went with ``session.start``; nudge once if the model has not begun it.

        Startup instructions "do not guarantee that the model will speak" (the
        API's own words), and a call that opens with dead air reads as broken.
        The caller speaking first cancels it: they are owed an answer, not a hello.
        """
        try:
            await asyncio.sleep(_GREETING_NUDGE_SECS)
            if self._closed or self.speech_output_bytes or self._fragments or not self.greeting:
                return
            logger.info("openai_live_greeting_nudged")
            await self.greet(self.greeting)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug("openai_live_greeting_nudge_failed", error=str(e))

    async def notify(
        self,
        text: str,
        *,
        key: str | None = None,
        source: SessionEventSource = "app",
        announce: Announce | None = None,
    ) -> SessionEvent:
        """Tell the agent something happened, so it can speak up without waiting for the caller.

        Same contract as :meth:`VoiceSession.notify`. The backend agent runs on the event and the voice model
        relays what it answers; an empty answer says nothing. ``when_idle`` (the default) waits for a quiet line
        and an idle backend, or goes with the caller's next request if that comes first. ``silent`` only does the
        latter. ``interrupt`` does not wait for the line, but waits for the request that is running.
        Nothing starts while the call is being ended or transferred, or the agent waits on the caller.
        An event the call did not deliver is ``"undelivered"`` when it ends.
        """
        if self._closed:
            raise RuntimeError("The call has ended.")
        if source == "client":
            raise PermissionError("This session does not accept events from the caller's device.")
        if self.agent is None and self.on_delegation is None:
            raise RuntimeError("This session has no backend agent to tell.")
        event = self._events.post_event(text, key=key, source=source, announce=announce)
        logger.info("voice_event_posted", event_id=event.id, key=event.key, announce=announce, pipeline="live")
        self._watch_events()
        return event

    def _watch_events(self) -> None:
        # Not before the call's identity is in place: a turn's memory starts from it.
        waiting = self._session_context is not None and not self._closed and self._events_to_say()
        if waiting and (self._event_watch is None or self._event_watch.done()):
            self._event_watch = asyncio.create_task(self._say_events(), name="live-events")

    def _events_to_say(self) -> list[SessionEvent]:
        return [event for event in self._events.pending_events() if event.announce != "silent"]

    async def _say_events(self) -> None:
        while not self._closed and (events := self._events_to_say()):
            urgent = any(event.announce == "interrupt" for event in events)
            if self._event_blocker(urgent=urgent) is not None:
                await asyncio.sleep(_EVENT_POLL_SECS)
                continue
            followup = take_followup(self._events, urgent=urgent, users=False)
            if followup is None:
                return
            did = f"event_{len(self._delegations)}"
            self._event_turns[did] = followup
            self._start_delegation(did, None, prompt=followup.prompt.collect_text())
            keys = [event.key for event in followup.events if event.key]
            ids = [event.id for event in followup.events]
            logger.info("voice_event_turn_started", event_ids=ids, keys=keys, urgent=urgent, pipeline="live")
            await self._emit(EventTurnStarted(event_ids=ids, keys=keys, urgent=urgent))

    def _run_parked(self) -> bool:
        """The last run waits on the caller (``ask_user``, an approval): the next one resumes it, and drops its prompt."""
        root = self._last_run_context.root_span() if self._last_run_context is not None else None
        return is_parked(getattr(root, "status", None))

    def _event_blocker(self, *, urgent: bool = False) -> str | None:
        """Why the agent cannot speak up right now, or None when it can."""
        if self._end_call_task is not None and not self._end_call_task.done():
            return "leaving"  # a delegation now would read as the caller asking for something else
        if any(not task.done() for task in self._delegation_tasks):
            return "backend_busy"
        if not self._connected.is_set():
            return "not_connected"
        if self._run_parked():
            return "run_awaiting_caller"
        if urgent:
            return None
        now = time.monotonic()
        if self.greeting and not self.speech_output_bytes and not self._fragments:
            begun = self._generation_started_at
            if begun is not None and now - begun < 2 * _GREETING_NUDGE_SECS:
                return "greeting_pending"
        if self._speech_at is not None and now - self._speech_at < _EVENT_QUIET_SECS:
            return "agent_speaking"
        if self._user_fragment_at is not None and now - self._user_fragment_at < self._row_quiet_secs:
            return "caller_speaking"
        if self._caller_typing():
            return "caller_typing"
        return None

    async def refuse_recording(self) -> bool:
        """The caller does not want to be recorded. See :meth:`VoiceSession.refuse_recording`.

        The call's own run (:attr:`session_run`) keeps its seconds and its ids, and nothing that was said.
        """
        from .recording import refuse

        self._record_audio = False
        self._in_chunks.clear()
        self._out_chunks.clear()
        return refuse(self)

    async def set_language(self, language: str | None) -> bool:
        """Change the language of the call: what the voice model speaks and the backend agent answers in.

        There is no transcriber to tell. Unlike :meth:`VoiceSession.set_language` it also replaces a configured ``reply_language``, which is the same
        setting here. ``None`` or blank goes back to following the caller. True when the voice model was told;
        during a reconnect, the replacement session is.
        """
        raw = None if language is None else str(language)
        tag = normalize_language_tag(raw)
        if raw is not None and raw.strip() and tag is None:
            raise ValueError(f"language must be a BCP-47 tag, got {language!r}")
        rule = live_language_rule(tag)
        if rule is None:
            tag = None  # "multi", "auto": no language to speak
        if self._closed or tag == self.reply_language:
            return False
        self.reply_language = tag
        self._language_line = (
            f"From now on: {rule}" if rule else "From now on, speak the language the caller is speaking."
        )
        logger.info("voice_language_set", language=tag, pipeline="live")
        if not self._connected.is_set():
            return True  # the session that is about to start has it
        try:
            await self.instruct(self._language_line)
        except Exception as e:  # noqa: BLE001 - a language change must not drop the call
            # The socket went down under the send: the replacement session has the line.
            logger.warning("voice_language_not_sent", language=tag, error=str(e), pipeline="live")
        return True

    async def _sync_language(self, sent: str | None) -> str | None:
        """Catch up with language changes made while opening the socket or sending an instruction. Returns the
        line the voice model has."""
        while self._language_line is not None and self._language_line != sent:
            sent = self._language_line
            await self.instruct(sent)
        return sent

    def _language_items(self) -> list[dict[str, Any]]:
        if self._language_line is None:
            return []
        content = [{"type": "input_text", "text": self._language_line}]
        return [{"type": "message", "role": "developer", "content": content}]

    async def submit_user_text(
        self,
        text: str,
        *,
        interaction_id: str | None = None,
        run_id: str | None = None,
    ) -> bool:
        """Answer from the caller's device (a tapped ``ask_user`` option), as if they had said it.

        GPT-Live did not hear it, so nothing delegates: the backend agent runs
        on ``text`` directly (continuing the run that asked), the voice model
        is told what was chosen, and the answer is relayed like any result.
        Returns whether the text was accepted.
        """
        text = (text or "").strip()
        if self._closed or not text or self.started_at is None:
            return False
        if self.agent is None and self.on_delegation is None:
            return False
        answer = getattr(self.agent, "answer_interaction", None)
        if callable(answer) and interaction_id:
            answer(interaction_id=interaction_id, value=text, run_id=run_id)
        self._taps += 1
        self._start_delegation(f"app_answer_{self._taps}", self._clock_ms(), prompt=text)
        await self._entry_context(f"The caller answered in the app: {text}")
        return True

    def submit_dtmf(self, digit: str) -> bool:
        """Take one keypad digit the caller pressed on a phone call (DTMF).

        Digits are collected as on :meth:`VoiceSession.submit_dtmf`. GPT-Live
        did not hear the keys, so the entry goes to the backend agent directly,
        like a tapped answer, and the voice model is told what was typed.
        Returns whether the digit was taken.
        """
        if self._closed or self.dtmf_timeout_secs is None or self.started_at is None:
            return False
        if self._keypad is None:
            self._keypad = KeypadBuffer(self.dtmf_timeout_secs, self._submit_keypad)
        return self._keypad.feed(digit)

    async def _submit_keypad(self, text: str) -> bool:
        if self._closed or (self.agent is None and self.on_delegation is None):
            return False
        # The keys are the caller's words in the record, as on the cascaded pipeline:
        # placed at this moment on the session clock, among the rows around it. While a
        # reconnect has the clock stopped, after everything this connection heard.
        # Not sent as a caption: a late fragment of an earlier sentence revises the
        # last caller bubble, which would then be the keys.
        now_ms = self._clock_ms()
        began = (self._generation, sys.maxsize if now_ms is None else now_ms)
        # SIP can accept keys after prepare(), before run() seeds the caller.
        # One permit keeps entries in order across startup. Hang-up cancels waiters.
        async with self._keypad_ready:
            if self._closed:
                return False
            idx = bisect.bisect_right(self._transcript_starts, began)
            self._transcript_starts.insert(idx, began)
            self._transcript.insert(idx, TranscriptEntry(role="user", text=text))
            self._taps += 1
            self._start_delegation(f"keypad_{self._taps}", now_ms, prompt=text, typed=True)
        if self._connected.is_set():
            await self._keypad_context(text)
        return True

    def _clock_ms(self) -> int | None:
        """Now, on this connection's clock. A typed or tapped request has it, as a spoken one does: what the caller
        said up to then, transcribed later, is not something new. None while a reconnect has the clock stopped."""
        if self._generation_started_at is None:
            return None
        return int((time.monotonic() - self._generation_started_at) * 1000)

    def _typed_prompt(self, delegation_id: str, text: str) -> str:
        """A keypad entry, with what was said since the agent last heard of the call: "your order number?" was
        asked by the voice model, and without it the digits mean nothing. The next spoken request has it too."""
        cut, self._typed_fragment_idx = self._typed_fragment_idx, len(self._fragments)
        cut = max(cut, self._last_delegation_fragment_idx)
        if not any(f.delta.strip() for f in self._fragments[cut:]):
            return text
        context = self._build_prompt(delegation_id, cut, self._typed_fragment_idx)
        return f"{context}\nuser: {text}" if context else text

    def _build_prompt(self, delegation_id: str, start: int, end: int) -> str:
        """Both keypad and spoken requests give the configured builder just their slice of the transcript."""
        self._prompt_window = (start, end)
        try:
            return self.delegation_prompt(self, delegation_id)
        finally:
            self._prompt_window = None

    def _caller_typing(self) -> bool:
        """The caller is in the middle of a keypad entry, which counts as speaking."""
        return self._keypad is not None and self._keypad.active

    async def _keypad_context(self, text: str) -> None:
        await self._entry_context(f"The caller typed on the phone keypad. {text}")

    async def _entry_context(self, note: str) -> None:
        self._entry_told_at = time.monotonic()
        with contextlib.suppress(Exception):
            await self.context(note)

    def _has_untold_words(self, offset_ms: int | None) -> bool:
        """Did the caller say something, up to this request, that the backend has not had?

        Since the entry even one word counts: it can answer a question. From before it an "okay" does not, but a
        question does: a tap goes without it, and its transcript can arrive after the keys.
        """
        start = max(self._last_delegation_fragment_idx, self._typed_fragment_idx)
        # Compare on the session clock. Speech from before the entry can be transcribed after it.
        entry_ms = 0
        if self._entry_told_at is not None and self._generation_started_at is not None:
            entry_ms = int((self._entry_told_at - self._generation_started_at) * 1000)
        before = ""
        for f in self._fragments[start:]:
            if f.role != "user" or f.generation != self._generation or not f.delta.strip():
                continue
            if offset_ms is not None and f.start_ms > offset_ms:
                continue
            if not f.end_ms or f.end_ms > entry_ms:
                return True
            before += f.delta
        return bool(before) and not _BACKCHANNEL.fullmatch(re.sub(r"\s+", " ", before).strip().lower())

    def _asked_after_an_entry(self, offset_ms: int | None) -> bool:
        return (
            self._entry_told_at is not None
            and time.monotonic() - self._entry_told_at < _ENTRY_ECHO_SECS
            and not self._has_untold_words(offset_ms)
        )

    async def _hold_request(self, delegation_id: str, offset_ms: int | None, generation: int, seq: int) -> None:
        """Give a late transcript time to arrive. An empty echo must never overtake a newer request."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(_CALLER_TRANSCRIPT_LAG_SECS):
                while not self._closed and generation == self._generation and seq == len(self._delegations):
                    if self._has_untold_words(offset_ms):
                        self._start_delegation(delegation_id, offset_ms)
                        return
                    self._user_fragment_seen.clear()
                    await self._user_fragment_seen.wait()
        if self._closed or generation != self._generation:
            return
        logger.info("openai_live_request_without_words", delegation_id=delegation_id)
        with contextlib.suppress(Exception):
            await self.transport.send(
                {
                    "type": "session.thinking.append",
                    "delegation_id": delegation_id,
                    "content": "The backend already has the entry. This request has no additional caller words. "
                    "If the caller has an unanswered request, delegate again.",
                }
            )

    def end_call(self, *, grace_secs: float | None = None) -> None:
        """Hang up once the goodbye has been heard.

        For an agent that ends the call itself, from a tool it calls with its
        goodbye (``current_voice_session().end_call()``): the delegation that
        asked finishes and hands its answer to the voice model, the model says
        it, and the session closes as when the caller hangs up. GPT-Live
        delegating again first (the caller asked for something else) keeps the
        call up. Calling it again changes nothing.

        ``grace_secs`` overrides :attr:`hangup_grace_secs`: quiet seconds to
        wait after the goodbye.
        """
        if self._closed or (self._end_call_task is not None and not self._end_call_task.done()):
            return
        grace = self.hangup_grace_secs if grace_secs is None else normalize_hangup_grace_secs(grace_secs)
        self._hang_up(grace, self._running_request())

    def _hang_up(self, grace: float, request: dict[str, Any] | None, *, words_from: int | None = None) -> None:
        logger.info("end_call_requested", grace_secs=grace, pipeline="live")
        # ``commit_hangup`` (``words_from``) has checked that nothing but events came after its request.
        newest = request is None or words_from is not None
        self._leave_after = len(self._delegations) - 1 if newest else request["seq"]
        self._end_call_task = asyncio.create_task(
            self._leave_when_heard(grace, hangup_request=request, words_from=words_from), name="live-end-call"
        )

    async def commit_hangup(self) -> bool:
        """Hang up only if the caller's words end the call. See :meth:`VoiceSession.commit_hangup`.

        False when what they said is not a goodbye, nor a request to hang up: the call goes on. True when the call
        is ending: the voice model says the goodbye the agent answers with, ``hangup_grace_secs`` of quiet pass,
        and the line drops. On this pipeline the goodbye comes *after* the tool, so it answers before that, and
        the caller can still take it back: a request, or anything said that is not one more goodbye or an "okay".
        """
        return await self._commit_hangup_for_run(None)

    async def _commit_hangup_for_run(self, run_id: str | None, _call_id: str | None = None) -> bool:
        if self._closed:
            return False
        if self._end_call_task is not None and not self._end_call_task.done():
            return self._transfer_to is None
        # A remote request can arrive after its delegation finished. Keep the original speech boundary.
        request = self._request_for_run(run_id) if run_id else None
        request = request or self._running_request()
        deadline = time.monotonic() + _CALLER_TRANSCRIPT_LAG_SECS
        while not (words := self._caller_words(request))[0] and time.monotonic() < deadline and not self._closed:
            if request is None or request["from_app"]:
                break  # nobody said anything to ask for this: an event, a tap
            await asyncio.sleep(0.05)
        if self._closed or (request is not None and self._asked_since(request)):
            return False
        start = len(self._fragments)
        if self._hangup_refused(request, start, words):
            return False
        self._hang_up(self.hangup_grace_secs, request, words_from=start)
        return True

    def _caller_words(self, request: dict[str, Any] | None) -> tuple[str, str]:
        """What the caller last said for ``request``, and the assistant's line it answers."""
        if request is None or request["from_app"]:
            return "", ""
        # Up to where they start to say something else; the end of the sentence is often not in the prompt.
        end = self._new_speech_start(request)
        said: list[TranscriptFragment] = []
        for row in reversed(self._timeline_rows(self._fragments[request.get("window_frag_idx", 0) : end])):
            if row.role == "user":
                said.append(row)
            elif said and not _BACKCHANNEL.fullmatch(row.delta.lower().strip()):
                break
        if not said:
            return "", ""
        first = said[-1]
        before = [
            row.delta
            for row in self._timeline_rows(self._fragments[:end])
            if row.role == "assistant" and (row.generation, row.start_ms) < (first.generation, first.start_ms)
        ]
        return " ".join(row.delta for row in reversed(said)), before[-1] if before else ""

    def _hangup_refused(self, request: dict[str, Any] | None, start: int, words: tuple[str, str]) -> bool:
        """A late continuation can change the goodbye itself. Check later replies separately."""
        if request is not None and not request["from_app"]:
            said, asked = words
            if said and not _caller_ends_call(said, asked):
                self._log_words("end_call_refused", {"text_preview": said[:80]}, reason="not_a_goodbye")
                return True
            start = self._new_speech_start(request)
        text = _tidy_row_text("".join(f.delta for f in self._fragments[start:] if f.role == "user"))
        if not text:
            return False
        lines = [row.delta for row in self._timeline_rows(self._fragments) if row.role == "assistant"]
        if _answers_farewell(text, lines[-1] if lines else "", allow_wishes=True):
            return False
        self._log_words("end_call_refused", {"text_preview": text[:80]}, reason="caller_spoke")
        return True

    @property
    def can_transfer(self) -> bool:
        """Whether :meth:`transfer_call` can hand this call on (a phone call whose transport set ``call_transferer``)."""
        return self.call_transferer is not None and not self._closed

    def transfer_call(self, to: str) -> asyncio.Future[str]:
        """Hand the call to another number once what the voice model is saying has been heard.

        Same contract as :meth:`VoiceSession.transfer_call`: returns at once
        with a future that settles ``"transferred"``, ``"failed"`` (the provider
        refused or did not answer within :data:`TRANSFER_TIMEOUT_SECS`; the
        call stays with the agent), ``"cancelled"`` (the caller asked for
        something else first) or ``"closed"``. Raises ``RuntimeError`` on a
        call that cannot be transferred and ``ValueError`` for an empty ``to``.

        If the caller trails off during the announcement, ask once before
        dialing. Only a fresh affirmative for this destination can proceed.
        No answer, a changed target or an unclear reply cancels the transfer.
        """
        target = to.strip() if isinstance(to, str) else ""
        if not target:
            raise ValueError("transfer_call needs the number or SIP address to transfer to")
        loop = asyncio.get_running_loop()
        if self._closed:
            done: asyncio.Future[str] = loop.create_future()
            done.set_result("closed")
            return done
        if self.call_transferer is None:
            raise RuntimeError(
                "This call cannot be transferred: its transport set no call_transferer. The telephony bridge "
                "sets one when the provider's API credentials are in the environment (TELNYX_API_KEY; "
                "TWILIO_AUTH_TOKEN with the account SID)."
            )
        if self._transfer_outcome is not None and not self._transfer_outcome.done():
            if self._transfer_deadline is not None and target != self._transfer_to:
                raise RuntimeError("The transfer has already been dispatched to a different destination.")
            if self._confirming_transfer and target != self._transfer_to:
                # Never reuse consent for a different number, even if the
                # target is changed back before the next transcript arrives.
                self._transfer_to = None
                return self._transfer_outcome
            self._transfer_to = target
            return self._transfer_outcome
        if self._end_call_task is not None and not self._end_call_task.done():
            self._end_call_task.cancel()  # a hangup that was waiting: the transfer replaces it
        self._transfer_to, self._transfer_outcome = target, loop.create_future()
        logger.info("call_transfer_requested", pipeline="live")
        request = self._running_request()
        self._leave_after = request["seq"] if request else len(self._delegations) - 1
        # Keep the request, not a decision about where its last word is.
        # More of it may be transcribed during the transfer announcement.
        if request is None:
            request = {"generation": self._generation, "created_frag_idx": len(self._fragments)}
        self._end_call_task = asyncio.create_task(
            self._leave_when_heard(0.0, transfer=self._transfer_outcome, transfer_request=request),
            name="live-transfer-call",
        )
        return self._transfer_outcome

    def _request_for_run(self, run_id: str) -> dict[str, Any] | None:
        return next((r for r in self._delegations.values() if r.get("run_id") == run_id), None)

    def superseded(self, run_id: str, _call_id: str | None = None) -> bool:
        """The caller has asked for something else since the request ``run_id`` answers. See ``VoiceSession``."""
        asked = self._request_for_run(run_id)
        return asked is not None and self._asked_since(asked)

    def _asked_since(self, request: dict[str, Any]) -> bool:
        return any(r["seq"] > request["seq"] and not r["event"] for r in self._delegations.values())

    def _running_request(self) -> dict[str, Any] | None:
        # A tool can ask to leave after another request has already queued
        # behind its run. That request still supersedes the goodbye.
        return next((r for r in reversed(self._delegations.values()) if r["status"] == "running"), None)

    async def _leave_when_heard(
        self,
        grace: float,
        *,
        transfer: asyncio.Future[str] | None = None,
        transfer_request: dict[str, Any] | None = None,
        hangup_request: dict[str, Any] | None = None,
        words_from: int | None = None,
    ) -> None:
        """Wait out the goodbye, then transfer (``transfer`` set) and close.

        ``words_from`` (:meth:`commit_hangup`): what the caller says from here on can also keep the call up.
        """

        def settle(outcome: str) -> None:
            if transfer is not None and not transfer.done():
                transfer.set_result(outcome)

        try:
            assert self._leave_after is not None
            asked = self._leave_after + 1
            # 1. The run that asked is still going: its answer is the goodbye.
            while (
                not self._closed
                and len(self._delegations) == asked
                and any(not t.done() for t in self._delegation_tasks)
            ):
                await asyncio.sleep(0.05)
            if len(self._delegations) > asked:
                # GPT-Live delegated again meanwhile: the caller wanted something else.
                logger.info("end_call_cancelled", reason="new_request", pipeline="live")
                settle("cancelled")
                return
            # 2. The voice model says it (or never starts), then falls quiet.
            handed_at = time.monotonic()
            checked = words_from
            while not self._closed:
                if len(self._delegations) > asked:
                    logger.info("end_call_cancelled", reason="new_request", pipeline="live")
                    settle("cancelled")
                    return
                now = time.monotonic()
                caller_active = transfer_request is not None and self._transfer_speech_pending(transfer_request, now)
                quiet_secs = _GOODBYE_QUIET_SECS + grace
                if words_from is not None:
                    quiet_secs = max(quiet_secs, _CALLER_TRANSCRIPT_LAG_SECS)
                    # Recheck once a new sentence or a late correction settles, not on every poll.
                    if any(f.role == "user" for f in self._fragments[checked:]):
                        caller_active = now - (self._user_fragment_at or 0.0) < self._row_quiet_secs
                        if not caller_active:
                            words = self._caller_words(hangup_request)
                            if self._hangup_refused(hangup_request, words_from, words):
                                return
                            checked = len(self._fragments)
                if now - handed_at >= _GOODBYE_MAX_SECS:
                    if caller_active:
                        settle("cancelled")
                        return
                    break
                if self._speech_at is not None and self._speech_at >= handed_at:
                    finished = now - self._speech_at >= quiet_secs
                else:
                    finished = now - handed_at >= _GOODBYE_START_SECS
                # A held request may be "no, wait": its words are on their way.
                if finished and not caller_active and not self._caller_typing() and not self._held_requests:
                    break
                await asyncio.sleep(0.05)
            if self._closed:
                settle("closed")
                return
            if transfer is not None:
                # The caller can object without the model delegating again. A
                # transfer is a side effect, independent of the stale reply policy.
                assert transfer_request is not None
                decision = self._transfer_decision(transfer_request)
                if decision == "cancel" or (decision == "confirm" and not await self._confirm_transfer(asked)):
                    logger.info("call_transfer_cancelled", reason=decision, pipeline="live")
                    settle("closed" if self._closed else "cancelled")
                    return
                transferer, to = self.call_transferer, self._transfer_to
                try:
                    if transferer is None or not to:
                        raise RuntimeError("the transport no longer has a call_transferer")
                    async with asyncio.timeout(TRANSFER_TIMEOUT_SECS) as deadline:
                        self._transfer_deadline = deadline
                        try:
                            await transferer(to)
                        finally:
                            self._transfer_deadline = None
                except Exception as e:
                    logger.warning("call_transfer_failed", error=str(e), error_type=type(e).__name__, pipeline="live")
                    if self._closed:
                        settle("closed")
                        return
                    settle("failed")
                    with contextlib.suppress(Exception):
                        await self.context("The transfer did not go through. The caller is still on the line.")
                    return
                settle("transferred")
            await self.close()
        except asyncio.CancelledError:
            settle("closed" if self._closed else "cancelled")
            raise
        finally:
            if transfer is not None and self._transfer_outcome is transfer:
                self._transfer_to = None
            # A transfer may have replaced this hangup. Only the last task
            # knows whether the caller actually left.
            if self._end_call_task is asyncio.current_task():
                self._leave_after = None
                await self._finish_empty_before_leave()

    async def _finish_empty_before_leave(self) -> None:
        did, self._empty_before_leave = self._empty_before_leave, None
        if did is not None:
            if self._closed:
                await self._finish_delegation(did, "", None)
            else:
                await self._finish_delegation(did, _NO_ANSWER, "empty")

    # -- Internal: uplink ------------------------------------------------------

    async def _forward_audio(self, audio_in: AsyncIterable[bytes]) -> None:
        try:
            first = True
            n_chunks = 0
            n_nonzero = 0
            async for chunk in audio_in:
                nz = sum(1 for b in chunk if b)
                if nz:
                    n_nonzero += 1
                n_chunks += 1
                if first:
                    first = False
                    logger.info("openai_live_uplink_open", bytes=len(chunk), nonzero=nz)
                elif n_chunks == 20:
                    logger.info(
                        "openai_live_uplink_probe",
                        chunks=n_chunks,
                        voiced=n_nonzero,
                        last_bytes=len(chunk),
                        last_nonzero=nz,
                    )
                if self._record_audio:
                    self._in_chunks.append(chunk)
                if self._recorder is not None:
                    # Mic is the recording's master clock (1x, silence included).
                    self._recorder.add_mic(chunk)
                await self.transport.send_audio(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("openai_live_uplink_error", error=str(e), exc_info=True)
            await self._emit(SessionError(message=f"Audio input error: {e}"))

    # -- Internal: downlink ----------------------------------------------------

    async def _process_events(self) -> None:
        try:
            while True:
                async for ev in self.transport.events():
                    await self._dispatch(ev)
                # Stream ended. Requested close or a server-side final event: done.
                if self._closed or self.transport.finalized:
                    break
                # Delegation results finishing now would hit a dead socket:
                # hold them (_deliver_result waits on this) until the
                # replacement session is up, then they append there.
                self._connected.clear()
                # Stop the usage clock before backoff, even if all retries fail.
                self._bank_generation_usage()
                if not await self._try_reconnect():
                    break
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error("openai_live_event_error", error=str(e), exc_info=True)
            await self._emit(SessionError(message=f"GPT-Live error: {e}"))
        await self.close()

    async def _try_reconnect(self) -> bool:
        """Replace a dropped session. Returns True when events may resume."""
        if self.reconnect_attempts <= 0:
            await self._emit(SessionError(message="GPT-Live connection lost"))
            return False
        await self._emit(AgentStatus(text="Reconnecting…"))
        # Rows straddling the gap cannot be extended: timelines do not line up.
        for role in ("user", "assistant"):
            await self._close_row(role)
        seed = self.history_items()
        seeded_rows = len(self._transcript)
        self._closed_rows = {"user": None, "assistant": None}
        last_error: Exception | None = None
        for attempt in range(self.reconnect_attempts):
            if self._closed:
                return False
            delay = self.reconnect_backoff_secs[min(attempt, len(self.reconnect_backoff_secs) - 1)]
            if delay:
                await asyncio.sleep(delay)
            try:
                line = self._language_line
                started = await self.transport.reconnect(input=[*seed, *self._language_items()])
                line = await self._sync_language(line)
            except NotImplementedError:
                await self._emit(SessionError(message="GPT-Live connection lost (transport cannot reconnect)"))
                return False
            except Exception as e:
                last_error = e
                logger.warning("openai_live_reconnect_failed", attempt=attempt + 1, error=str(e))
                continue
            # Only keypad entries can append while the reader is reconnecting.
            # Send those missing from the seed before releasing backend answers.
            while not self._closed and seeded_rows < len(self._transcript):
                await self._keypad_context(self._transcript[seeded_rows].text)
                seeded_rows += 1
            with contextlib.suppress(Exception):  # a socket that dropped again reconnects by itself
                await self._sync_language(line)
            self.reconnects += 1
            self._generation += 1
            self._generation_started_at = time.monotonic()
            self._last_user_end_ms = None
            self.live_session_id = (started.get("session") or {}).get("id")
            logger.info(
                "openai_live_reconnected", live_session_id=self.live_session_id, attempt=attempt + 1, seeded=len(seed)
            )
            self._connected.set()
            self._bump_generation_event()
            await self._emit(AgentStatus(text="Reconnected"))
            return True
        await self._emit(SessionError(message=f"GPT-Live reconnect failed: {last_error}"))
        return False

    def _bump_generation_event(self) -> None:
        prev, self._generation_event = self._generation_event, asyncio.Event()
        prev.set()

    @property
    def _reconnect_budget_secs(self) -> float:
        # Backoff sum plus generous connect time; the events are set by the
        # reconnect / close and never by a timer, so this is only a backstop.
        return sum(self.reconnect_backoff_secs) * max(1, self.reconnect_attempts) + 60.0

    async def _wait_connected(self) -> bool:
        """Block while a reconnect is in progress. False once the session is over
        (closed, or the reconnect budget ran out) — nothing to deliver to."""
        try:
            await asyncio.wait_for(self._connected.wait(), self._reconnect_budget_secs)
        except TimeoutError:
            return False
        return not self._closed

    async def _wait_next_generation(self, gen_event: asyncio.Event) -> bool:
        """Block until the generation current when ``gen_event`` was captured is
        replaced (reconnect) or the session ends. False when there is nothing
        to deliver to. Unlike polling ``_connected`` this cannot race the
        reader: whether or not it has noticed the drop yet, the event fires
        exactly once the replacement session is up."""
        try:
            await asyncio.wait_for(gen_event.wait(), self._reconnect_budget_secs)
        except TimeoutError:
            return False
        return not self._closed

    def _bank_generation_usage(self, final_seconds: float | None = None) -> None:
        """Count each connected session once, whether the dispatcher or cleanup finishes it."""
        if self._generation_started_at is None:
            return
        if final_seconds is None:
            # A snapshot can lag the last frame by a reporting interval.
            elapsed = time.monotonic() - self._generation_started_at
            final_seconds = max(self._usage_current or 0.0, elapsed)
            self.usage_confirmed = False
        self._usage_prior = (self._usage_prior or 0.0) + final_seconds
        self._generation_started_at = None
        self._usage_current = None

    def history_items(self, *, max_items: int = 64, max_chars: int = 24_000) -> list[dict[str, Any]]:
        """Transcript so far as ``session.input`` message items (committed rows + open rows).

        Bounded from the tail: the service caps startup history (8,192 tokens).
        """
        if max_items <= 0 or max_chars <= 0:
            return []
        entries = list(self._transcript)
        starts = list(self._transcript_starts)
        for role in ("user", "assistant"):
            row = self._rows[role]
            if row is not None and row.text.strip():
                if row.entry is not None:
                    # Re-opened row: already listed, carry its latest text.
                    idx = next(i for i, e in enumerate(entries) if e is row.entry)
                    entries[idx] = TranscriptEntry(role=role, text=_tidy_row_text(row.text))  # type: ignore[arg-type]
                else:
                    # Where it began, like a closed row: an open row the other speaker talked
                    # over began before the reply that has closed already.
                    idx = bisect.bisect_right(starts, row.began)
                    starts.insert(idx, row.began)
                    entries.insert(idx, TranscriptEntry(role=role, text=_tidy_row_text(row.text)))  # type: ignore[arg-type]
        items: list[dict[str, Any]] = []
        budget = max_chars
        for e in reversed(entries[-max_items:]):
            # Prefer complete rows, but don't lose the entire reconnect seed
            # when even the latest utterance exceeds the budget.
            if not budget or (items and len(e.text) > budget):
                break
            text = e.text[-budget:]
            budget -= len(text)
            kind = "input_text" if e.role == "user" else "output_text"
            items.append({"type": "message", "role": e.role, "content": [{"type": kind, "text": text}]})
        items.reverse()
        return items

    async def _dispatch(self, ev: dict[str, Any]) -> None:
        typ = ev.get("type")
        if typ == "session.output_audio.delta":
            data = base64.b64decode(ev.get("delta") or "")
            if not data:
                return
            silent = data.count(b"\x00") == len(data)
            if not silent:
                self._speech_at = time.monotonic()
                self.speech_output_bytes += len(data)
                if self._rows["assistant"] is not None:
                    self._assistant_turn_speech_bytes += len(data)
            if self._record_audio:
                self._out_chunks.append(data)
            if self._recorder is not None:
                # Zeros included: the output stream *is* the agent's timeline
                # (1x paced), so what lands here is exactly what was heard —
                # no barge-in tail to drop. Fed before drop_silence on purpose.
                self._recorder.add_agent(data)
            if silent and self.drop_silence:
                return
            if self.speech_output_bytes == len(data) and not silent:
                logger.info("openai_live_downlink_open", bytes=len(data))
            await self._emit(AudioOutput(data=data))
        elif typ == "session.input_transcript.delta":
            await self._on_fragment("user", ev)
        elif typ == "session.output_transcript.delta":
            await self._on_fragment("assistant", ev)
        elif typ == "session.delegation.created":
            d = ev.get("delegation") or {}
            did = d.get("id")
            if not did:
                logger.warning("openai_live_delegation_without_id", event=ev)
                return
            if d.get("target", "client") != "client":
                # Responses delegation: OpenAI runs the backend; nothing for us to do
                # beyond surfacing it. Nested ``response.event`` envelopes follow.
                await self._emit(DelegationCreated(delegation_id=did, prompt=""))
                return
            offset = ev.get("offset_ms")
            if self._asked_after_an_entry(offset):
                waiting = self._hold_request(did, offset, self._generation, len(self._delegations))
                held = asyncio.create_task(waiting, name="live-held-request")
                self._held_requests.add(held)
                held.add_done_callback(self._held_requests.discard)
            else:
                self._start_delegation(did, offset)
        elif typ == "response.event":
            inner = (ev.get("event") or {}).get("type", "")
            if inner == "response.output_text.delta":
                await self._emit(AgentStatus(text=(ev["event"].get("delta") or "")))
        elif typ == "session.usage.updated":
            self._usage_current = (ev.get("usage") or {}).get("seconds", self._usage_current)
        elif typ == "session.closed":
            self._bank_generation_usage((ev.get("usage") or {}).get("seconds"))
            self.close_reason = ev.get("reason")
            if not self._closed and self.close_reason not in (None, "close_requested"):
                # Server-initiated (safety termination, expiry, ...): final, no reconnect.
                await self._emit(SessionError(message=f"GPT-Live session closed by server: {self.close_reason}"))
            await self.close()
        elif typ == "error":
            err = ev.get("error") or {}
            msg = err.get("message") or json.dumps(err) or "GPT-Live error"
            logger.warning("openai_live_error_event", error=err, client_event_id=err.get("client_event_id"))
            await self._emit(SessionError(message=msg))
        # *.appended / session.updated / muted / unmuted: acknowledgments, nothing to surface.

    # -- Internal: transcript rows ---------------------------------------------

    async def _on_fragment(self, role: Literal["user", "assistant"], ev: dict[str, Any]) -> None:
        delta = ev.get("delta") or ""
        if not delta:
            return
        frag = TranscriptFragment(
            role=role,
            delta=delta,
            start_ms=int(ev.get("start_ms") or 0),
            end_ms=int(ev.get("end_ms") or 0),
            generation=self._generation,
        )
        self._fragments.append(frag)
        if role == "user":
            self._user_fragment_at = time.monotonic()
            self._user_fragment_seen.set()
        logger.debug("openai_live_fragment", role=role, start_ms=frag.start_ms, end_ms=frag.end_ms)
        # Turn boundary on the session clock: the other speaker's row ends
        # when this speaker starts after its last known speech. Closing the
        # user row *before* the assistant's first delta is what keeps "user
        # asks → assistant answers" in that order downstream (the playground
        # otherwise labels the reply an opener and paints it above the ask).
        other = "assistant" if role == "user" else "user"
        orow = self._rows[other]
        if orow is not None and frag.start_ms >= orow.end_ms:
            await self._close_row(other)
        row = self._rows[role]
        if row is not None and frag.start_ms - row.end_ms > self.row_gap_ms:
            await self._close_row(role)
            row = None
        reopened = False
        if row is None:
            prev = self._closed_rows[role]
            if prev is not None and prev.start_ms <= frag.start_ms and frag.start_ms - prev.end_ms <= self.row_gap_ms:
                # Tail of the row we already closed (wall-clock timer or the
                # other speaker got there first): extend it, don't start another.
                row = prev
                self._closed_rows[role] = None
                self._rows[role] = row
                row.add(frag)
                reopened = True
            else:
                row = _Row(frag)
                self._rows[role] = row
                if role == "assistant":
                    self._begin_assistant_turn(frag)
        else:
            row.add(frag)
        self._arm_row_timer(role)
        if role == "user":
            await self._emit(TranscriptPartial(text=_tidy_row_text(row.text), replace=row.entry is not None))
        else:
            await self._emit(AgentTextDelta(text=delta, continues=reopened))

    @property
    def _row_quiet_secs(self) -> float:
        return (self.row_gap_ms + self.row_close_slack_ms) / 1000

    def _arm_row_timer(self, role: str) -> None:
        h = self._row_timers[role]
        if h is not None:
            h.cancel()

        async def expire() -> None:
            # The callback may already have scheduled this task when a new
            # fragment rearms the timer, even for the very same row.
            if self._row_timers[role] is timer:
                await self._close_row(role)

        timer = asyncio.get_running_loop().call_later(self._row_quiet_secs, lambda: asyncio.create_task(expire()))
        self._row_timers[role] = timer

    async def _close_row(self, role: str) -> None:
        row = self._rows[role]
        if row is None:
            return
        self._rows[role] = None
        self._closed_rows[role] = row
        h = self._row_timers[role]
        if h is not None:
            h.cancel()
            self._row_timers[role] = None
        text = _tidy_row_text(row.text)
        if not text:
            return
        # A re-opened row rewrites the entry it already has; the wire event says
        # "replace"/"done again" so clients update the bubble in place.
        extended = row.entry is not None
        if extended:
            row.entry.text = text
        else:
            # Stamp with when the speech *started* on the session clock, not
            # when the row closed (fragments lag 1–1.5 s, the timer adds more):
            # the recording manifest's offset_ms then lines up with the audio.
            # Only for the first generation — a replacement session's clock
            # restarts at 0 and does not map onto started_at.
            ts = (
                self.started_at + row.start_ms / 1000
                if self._generation == 0 and self.started_at is not None
                else time.time()
            )
            row.entry = TranscriptEntry(role=role, text=text, timestamp=ts)  # type: ignore[arg-type]
            # In the order the rows began, not the order they closed: a reply spoken over a
            # long sentence closes first, and was stored before the sentence it answers.
            idx = bisect.bisect_right(self._transcript_starts, row.began)
            self._transcript_starts.insert(idx, row.began)
            self._transcript.insert(idx, row.entry)
        if role == "user":
            self._last_user_end_ms = row.end_ms
            self._last_user_text = text
            await self._emit(TranscriptCommitted(text=text, replace=extended))
        else:
            await self._emit(AgentTextDone(text=text, run_id=None))
            if not row.metrics_done:
                row.metrics_done = True
                await self._emit_turn_metrics(row)

    def _begin_assistant_turn(self, first: TranscriptFragment) -> None:
        self._turn_index += 1
        self._assistant_turn_speech_bytes = 0
        gap = None
        if self._last_user_end_ms is not None and first.start_ms >= self._last_user_end_ms:
            gap = float(first.start_ms - self._last_user_end_ms)
        elif self._rows["user"] is not None and first.start_ms >= self._rows["user"].end_ms:
            gap = float(first.start_ms - self._rows["user"].end_ms)
        self._assistant_turn_first_audio_gap = gap

    async def _emit_turn_metrics(self, row: _Row) -> None:
        user_row = self._rows["user"]
        m = TurnMetrics(
            turn_index=self._turn_index,
            user_text_chars=len(user_row.text.strip()) if user_row is not None else len(self._last_user_text),
            eou_to_first_audio_ms=self._assistant_turn_first_audio_gap,
            eou_to_tts_first_byte_ms=self._assistant_turn_first_audio_gap,
            turn_total_ms=float(max(0, row.end_ms - row.start_ms)),
            interrupted=False,
            tts_segments=0,
            audio_bytes=self._assistant_turn_speech_bytes,
        )
        self._metrics.append(m)
        await self._emit(TurnMetricsEvent(metrics=m))

    # -- Internal: delegation ----------------------------------------------------

    def _start_delegation(
        self, delegation_id: str, offset_ms: int | None, *, prompt: str | None = None, typed: bool = False
    ) -> None:
        # Capture both the cursor and the socket here. By the time the task
        # starts, more fragments or even a replacement socket may have arrived.
        self._delegations[delegation_id] = {
            "offset_ms": offset_ms,
            "generation": self._generation,
            "from_app": prompt is not None,
            "event": delegation_id in self._event_turns,
            "created_at": time.time(),
            "seq": len(self._delegations),
            "created_frag_idx": len(self._fragments),
            "status": "pending",
        }
        if prompt is None:
            if self._last_voice_request is not None:
                previous = self._delegations[self._last_voice_request]
                if previous["status"] == "pending":
                    previous["next_voice_id"] = delegation_id
            self._last_voice_request = delegation_id
            self._user_fragment_seen.set()  # an earlier request can stop settling
        elif typed:
            prompt = self._typed_prompt(delegation_id, prompt)  # a configured builder can look its request up
        # A carrier callback runs outside run() and has no caller session of its own.
        context = self._session_context.copy() if prompt is not None and self._session_context is not None else None
        task = asyncio.create_task(
            self._run_delegation(delegation_id, prompt), name=f"live-delegation-{delegation_id}", context=context
        )
        self._delegation_tasks.add(task)
        task.add_done_callback(self._delegation_tasks.discard)

    def _wire_id(self, delegation_id: str) -> str | None:
        """Only the socket that issued a delegation knows its id. A tap is local only."""
        rec = self._delegations[delegation_id]
        return None if rec["from_app"] or rec["generation"] != self._generation else delegation_id

    async def _progress(self, delegation_id: str, content: str) -> None:
        # Progress is best effort: don't stall the backend on a dead socket.
        if self._closed or not self._connected.is_set():
            return
        with contextlib.suppress(Exception):
            await self.transport.send(
                {"type": "session.thinking.append", "delegation_id": self._wire_id(delegation_id), "content": content}
            )

    async def _run_delegation(self, delegation_id: str, prompt: str | None) -> None:
        rec = self._delegations[delegation_id]
        if self._delegation_lock.locked():
            # Join the FIFO lock before yielding. A slow progress send must
            # never let the next request consume this one's transcript.
            notice = asyncio.create_task(
                self._progress(delegation_id, "Still finishing the previous request; this one is queued.")
            )
            self._delegation_tasks.add(notice)
            notice.add_done_callback(self._delegation_tasks.discard)
        async with self._delegation_lock:
            # The caller stayed. Settle the superseded request before this
            # one answers, even if the goodbye timer has not woken up yet.
            if self._empty_before_leave is not None:
                await self._finish_empty_before_leave()
            event_turn = self._event_turns.get(delegation_id)
            if prompt is None:
                await self._settle_request(delegation_id)
                rec["window_frag_idx"] = self._last_delegation_fragment_idx
                # Include delayed words up to the next caller utterance, even
                # when several requests queued before the backend became free.
                end = self._prompt_boundary(rec)
                prompt = self._build_prompt(delegation_id, self._last_delegation_fragment_idx, end)
                self._last_delegation_fragment_idx = end
            else:
                # A tap's prompt contains no speech and must not consume any.
                end = rec["created_frag_idx"]
            # From here on the request is what the prompt holds: words that arrive
            # later were not in it, whichever sentence they finish.
            rec.update(prompt=prompt, status="running", prompt_frag_idx=end)
            logger.info(
                "openai_live_delegation",
                delegation_id=delegation_id,
                offset_ms=rec["offset_ms"],
                settled_ms=rec.get("settled_ms"),
                queued_ms=round((time.time() - rec["created_at"]) * 1000),
            )
            # What the app told the agent is not for the caller's device.
            await self._emit(DelegationCreated(delegation_id=delegation_id, prompt="" if event_turn else prompt))
            if event_turn is None and not self._run_parked() and self._events.pending_events():
                events = self._events.drain_events(settle=False)
                notice = format_session_notice([], events)
                self._event_turns[delegation_id] = Followup(notice, self._events, completions=[], events=events)
                prompt = f"{notice.collect_text()}\n\n{prompt}"
            t0 = time.monotonic()
            text = ""
            run_id: str | None = None
            error: str | None = None
            try:
                if self.on_delegation is not None:
                    self._events_delivered(delegation_id, None)
                    text = (await self.on_delegation(self, delegation_id, prompt)) or ""
                elif self.agent is not None:
                    text, run_id, error = await self._run_agent(delegation_id, prompt)
                    # An on_delegation handler may have answered on its own.
                    if not text:
                        error, text = "empty", _NO_ANSWER
                else:
                    text = "No backend is connected to handle this request."
            except TimeoutError:
                error = "timeout"
                text = "The lookup is taking too long. Tell the caller you couldn't complete it right now."
            except Exception as e:
                logger.error("openai_live_delegation_failed", delegation_id=delegation_id, error=str(e), exc_info=True)
                error = str(e)
                text = "Something went wrong while handling that. Apologize briefly and offer to try again."
            # A run that timed out keeps its id: a tool of it can still ask for something.
            rec.update(run_id=run_id or rec.get("run_id"), backend_ms=round((time.monotonic() - t0) * 1000, 1))
            if rec["event"] and error is not None:
                # Nobody asked: there is no answer to miss, and an apology for it would come out of nowhere.
                text, error = "", None if error == "empty" else error
            if error == "empty" and self._leave_after == rec["seq"]:
                # The hangup itself waits for this task. Leave it the result
                # to finish once it knows whether the caller stayed.
                rec["status"] = "leaving"
                self._empty_before_leave = delegation_id
                return
            await self._finish_delegation(delegation_id, text, error)

    def _events_delivered(self, delegation_id: str, ctx: RunContext | None) -> None:
        """The run that has the events is starting: settle their receipts."""
        turn = self._event_turns.pop(delegation_id, None)
        if turn is None:
            return
        if ctx is not None and self._delegations[delegation_id]["event"]:
            turn.started(ctx)  # and what started the run is the event, in its trace
            return
        turn.is_started = True
        for event in turn.events:
            event._settle("delivered", None if ctx is None else ctx.id)

    async def _finish_delegation(self, delegation_id: str, text: str, error: str | None) -> None:
        rec = self._delegations[delegation_id]
        stale_reason = self._stale_reason(rec)
        spoken = await self._deliver_result(delegation_id, text, stale_reason)
        await self._record_delegation_result(delegation_id, text, error, stale_reason, spoken)

    async def _record_delegation_result(
        self, delegation_id: str, text: str, error: str | None, stale_reason: str | None, spoken: bool
    ) -> None:
        rec = self._delegations[delegation_id]
        rec.update(
            status="error" if error else "done",
            result=text,
            error=error,
            stale=stale_reason is not None,
            stale_reason=stale_reason,
            spoken=spoken,
        )
        await self._emit(
            DelegationResult(
                delegation_id=delegation_id,
                text=text,
                run_id=rec["run_id"],
                error=error,
                stale=stale_reason is not None,
                spoken=spoken,
            )
        )

    def _stale_reason(self, rec: dict[str, Any]) -> str | None:
        """Why this result may no longer be wanted, or None.

        Two signals: substantive caller speech after the delegation was created
        (a backchannel — "okay", "sure", "mm-hm" — does not count), or a newer
        delegation created after it (the model asked for something else).
        """
        if self.stale_policy == "speak":
            return None
        newer_user = self._substantive_speech(self._new_speech_start(rec))
        if newer_user:
            return f"the caller has since said: {newer_user!r}"
        if any(o["seq"] > rec["seq"] for o in self._delegations.values()):
            return "a newer request was delegated after this one"
        return None

    def _log_words(self, event: str, words: dict[str, Any], **fields: Any) -> None:
        """Log ``event``, with ``words`` (they quote the caller) unless they refused to be recorded."""
        logger.info(event, pipeline="live", **fields, **({} if self.recording_refused else words))

    def _substantive_speech(self, start: int) -> str | None:
        speech = "".join(f.delta for f in self._fragments[start:] if f.role == "user")
        text = re.sub(r"\s+", " ", speech).strip()
        return text if text and not _BACKCHANNEL.fullmatch(text.lower()) else None

    def _transfer_speech_pending(self, request: dict[str, Any], now: float) -> bool:
        # Prompt settling favours speed. Before dialing, give new caller text
        # the full row timeout, even if the announcement already closed that
        # row. A late fragment can reopen it ("No, no" + " robot").
        if self._user_fragment_at is None or now - self._user_fragment_at >= self._row_quiet_secs:
            return False
        cut = request.get("prompt_frag_idx", request["created_frag_idx"])
        return any(f.role == "user" for f in self._fragments[cut:])

    def _transfer_decision(self, request: dict[str, Any]) -> Literal["transfer", "cancel", "confirm"]:
        if self._generation != request["generation"] or (self._prepared and not self._connected.is_set()):
            return "cancel"
        # A holding phrase or announcement can overlap the caller's original
        # sentence. Only the caller's own timeline establishes a new utterance.
        boundary = self._new_speech_start(request)
        newer = self._substantive_speech(boundary)
        # A short interruption ("Stop!", "Espera, ...") needn't wait for a
        # full pause. Match complete clauses, not individual ASR fragments.
        cut = request.get("prompt_frag_idx", request["created_frag_idx"])
        # A request like "cancel it" may be transcribed after the backend
        # starts. Only commands spoken since delegation can withdraw it.
        offset = request.get("offset_ms")
        tail = "".join(
            f.delta
            for f in self._fragments[cut:boundary]
            if f.role == "user" and (not isinstance(offset, int) or f.start_ms >= offset)
        )
        tail = " ".join((newer or tail).casefold().replace("’", "'").split())
        if not tail or _BACKCHANNEL.fullmatch(tail):
            return "transfer"
        ambiguous = _TRANSFER_PREFIX.search(tail) is not None
        for sentence in re.split(r"[.!?…]+", tail):
            sentence = sentence.strip(" ,¡¿")
            if not sentence:
                continue
            # A leading "no," can introduce a correction. Read what follows
            # before deciding whether the caller actually declined the transfer.
            if _is_interrupt_command(sentence) or (_is_transfer_decline(sentence) and not ambiguous):
                return "cancel"
            if _LEADING_INTERRUPT.match(sentence):
                return "cancel"
            if any(_TRANSFER_OBJECTION.fullmatch(part.strip()) for part in sentence.split(",")):
                return "cancel"
        if ambiguous or tail.endswith(("…", "...", "-")) or _ends_unfinished(tail) or _reads_unfinished(tail):
            return "confirm"
        return "cancel" if newer else "transfer"

    async def _ask_transfer_confirmation(self) -> None:
        language = (self.reply_language or "").partition("-")[0]
        # A transfer may be a phone number or a SIP URI. Keep that routing
        # information out of the spoken question. In follow mode let the
        # voice layer choose the caller's language.
        question = _TRANSFER_QUESTIONS.get(language) or (
            "Ask only the following question in the caller's language, using the matching wording: "
            + " / ".join(_TRANSFER_QUESTIONS.values())
        )
        # This question responds to the new speech. It must be audible
        # even if that speech made the backend's empty result stale.
        # Resolve the original wire ID once, without retrying a prompt
        # that belongs to this call on a replacement connection.
        did, self._empty_before_leave = self._empty_before_leave, None
        sent = False
        try:
            await self.transport.send(
                {
                    "type": "session.commentary.append",
                    "delegation_id": self._wire_id(did) if did is not None else None,
                    "content": question,
                }
            )
            sent = True
        finally:
            if did is not None:
                error = None if sent else "confirmation_failed"
                await self._record_delegation_result(did, question, error, stale_reason=None, spoken=sent)

    async def _confirm_transfer(self, asked: int) -> bool:
        """Ask once on the current call. A timeout is never consent."""
        generation = self._generation
        start = len(self._fragments)
        floor_ms = max((f.end_ms for f in self._fragments if f.generation == generation), default=0)
        # A question from earlier in the call can arrive late too. The
        # active connection's clock starts over on every reconnect.
        if self._generation_started_at is not None:
            floor_ms = max(floor_ms, int((time.monotonic() - self._generation_started_at) * 1000))
        self._confirming_transfer = True
        try:
            async with asyncio.timeout(_TRANSFER_CONFIRM_SECS):
                await self._ask_transfer_confirmation()
                while (
                    not self._closed
                    and self._transfer_to is not None
                    and self._transfer_outcome is not None
                    and not self._transfer_outcome.done()
                    and len(self._delegations) == asked
                    and self._generation == generation
                    and (not self._prepared or self._connected.is_set())
                ):
                    if (
                        self._user_fragment_at is not None
                        and time.monotonic() - self._user_fragment_at >= self._row_quiet_secs
                    ):
                        answer = self._transfer_answer(start, floor_ms)
                        if answer is not None:
                            return answer
                    await asyncio.sleep(0.05)
        except TimeoutError:
            return False
        except Exception as exc:
            logger.warning("call_transfer_confirmation_failed", error_type=type(exc).__name__)
        finally:
            self._confirming_transfer = False
        return False

    def _transfer_answer(self, start: int, floor_ms: int) -> bool | None:
        # A caller can answer over the last words of the question. Use the
        # question's start on the audio timeline, not fragment arrival order.
        spoken = [f for f in self._fragments[start:] if f.role == "assistant" and f.start_ms >= floor_ms]
        if not spoken:
            return None
        # GPT-Live can paraphrase or skip an append. A "yes" to an unrelated
        # question (or a second question) must never be treated as permission.
        end = next((i + 1 for i, f in enumerate(spoken) if "?" in f.delta), len(spoken))
        if any("?" in f.delta for f in spoken[end:]):
            return False
        # A delayed announcement tail can precede the question. Work back
        # from its end until we recognize the spoken confirmation itself.
        question = ""
        for part in reversed(spoken[:end]):
            question = part.delta + question
            sentences = _SENTENCE_END.split(question.strip())
            sentence = sentences[-1]
            if _TRANSFER_QUESTION_TEXT.fullmatch(_normalize_spoken(sentence)):
                # If an announcement and the start of the question share a
                # fragment, we don't have a timestamp for the first question
                # word. Only the end of that fragment is a safe boundary.
                boundary = part.end_ms if len(sentences) > 1 else part.start_ms
                break
        else:
            return None
        # Group caller speech *before* cutting at the question. Include the
        # preceding gap even across the prompt snapshot, or the tail of
        # "I didn't say" + " yes" can become a standalone affirmative.
        caller = [
            f
            for f in self._fragments
            if f.role == "user" and f.generation == self._generation and f.end_ms >= boundary - self.row_gap_ms
        ]
        caller.sort(key=lambda f: f.start_ms)
        reply = " ".join(row.delta for row in self._timeline_rows(caller) if row.start_ms > boundary)
        if not reply.strip():
            return None
        if "?" in reply or reply.rstrip().endswith(("…", "...", "-", ",")):
            return False
        return _TRANSFER_YES.fullmatch(_normalize_spoken(reply)) is not None

    def delegation_context(self, delegation_id: str) -> str:
        """Adjacent caller speech for a prompt builder when two requests share a row."""
        rec = self._delegations.get(delegation_id, {})
        notes = []
        for key, label in (("earlier_speech", "Earlier"), ("later_speech", "Later")):
            if key in rec:
                start, stop = rec[key]
                text = "".join(f.delta for f in self._fragments[start:stop] if f.role == "user").strip()
                if text:
                    notes.append(f"{label} speech (context only): {text}")
        if not notes:
            return ""
        return (
            "The same utterance prompted multiple requests. The transcript below may start or end "
            "mid-request. Use adjacent speech only to understand this request. Never repeat an earlier "
            "action or carry out a later request. If the intended action is unclear, ask for clarification "
            "before using a tool.\n" + "\n".join(notes) + "\n\n"
        )

    def _prompt_boundary(self, rec: dict[str, Any]) -> int:
        end = self._new_speech_start(rec)
        if "next_voice_id" not in rec:
            return end
        following = self._delegations[rec["next_voice_id"]]
        if end < following["created_frag_idx"] or following["generation"] != rec["generation"]:
            return end
        # Either event can precede its transcript. Prefer a real row break
        # on the audio timeline, regardless of when the events arrived.
        right = following["offset_ms"]
        if end < len(self._fragments) and isinstance(right, int) and self._fragments[end].start_ms <= right:
            return end
        # If the row ended well before the next delegation, the later
        # request has no transcript yet. Keep the entire delayed tail here.
        if isinstance(right, int) and not any(
            f.role == "user" and f.generation == rec["generation"] and f.end_ms >= right - self.row_gap_ms
            for f in self._fragments[self._last_delegation_fragment_idx : end]
        ):
            return end
        # Within a shared row, freeze the primary snapshot but include words
        # that arrived after both events as context. Never rewind the cursor
        # if a previous request already consumed its own late transcript.
        cut = max(self._last_delegation_fragment_idx, rec["created_frag_idx"])
        stop = end
        if "next_voice_id" in following:
            stop = min(stop, self._delegations[following["next_voice_id"]]["created_frag_idx"])
        rec["later_speech"] = (cut, stop)
        following["earlier_speech"] = (self._last_delegation_fragment_idx, cut)
        return cut

    def _new_speech_start(self, rec: dict[str, Any]) -> int:
        """Index of the first new caller utterance, or the end of the available transcript.

        Transcripts run 1–1.5 s behind the session clock and GPT-Live delegates
        on a half-finished sentence, so the end of the request itself routinely
        arrives after ``session.delegation.created``. Counted as "the caller has
        since said", it made the answer to a question stale because of that very
        question. By the session clock, what continues the sentence that was
        being said when the prompt was cut (no pause of ``row_gap_ms``) is still
        the request; speech that starts after a pause is new. Fragments of a
        later generation (a reconnect: the clock restarted) are always new.
        """
        cut = rec.get("prompt_frag_idx", rec["created_frag_idx"])
        if cut == len(self._fragments):
            return cut
        generation = rec["generation"]
        # Where the request ended on the clock: the caller's last word before the cut,
        # or the moment GPT-Live delegated when their words had not arrived by then.
        marks = [f.end_ms for f in self._fragments[:cut] if f.role == "user" and f.generation == generation][-1:]
        if isinstance(rec.get("offset_ms"), int):
            marks.append(rec["offset_ms"])
        request_end = max(marks, default=None)
        for i in range(cut, len(self._fragments)):
            f = self._fragments[i]
            if f.role != "user" or not f.delta.strip():
                continue
            if f.generation != generation or request_end is None or f.start_ms - request_end > self.row_gap_ms:
                return i
            request_end = max(request_end, f.end_ms)  # still the same sentence
        return len(self._fragments)

    async def _settle_request(self, delegation_id: str) -> None:
        """Hold the prompt until the caller's sentence has arrived, within ``delegation_settle_ms``.

        Only when they were just heard: with nothing from them in the last
        ``delegation_settle_ms`` there is no sentence on its way and the run
        starts at once. Otherwise wait for a quiet ``_SETTLE_QUIET_SECS`` in
        their transcript, and never past the limit: the answer's latency is
        the caller's too.
        """
        budget = self.delegation_settle_ms / 1000
        start = time.monotonic()
        if budget <= 0 or self._user_fragment_at is None or start - self._user_fragment_at >= budget:
            return
        deadline = start + budget
        while not self._closed and self._last_voice_request == delegation_id:
            now = time.monotonic()
            remaining = min(max(self._user_fragment_at, start) + _SETTLE_QUIET_SECS, deadline) - now
            if remaining <= 0:
                break
            self._user_fragment_seen.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._user_fragment_seen.wait(), remaining)
        self._delegations[delegation_id]["settled_ms"] = round((time.monotonic() - start) * 1000)

    async def _deliver_result(self, delegation_id: str, text: str, stale_reason: str | None) -> bool:
        """Append the backend text to the live session. Returns True when sent as commentary."""
        if not text.strip():
            return False
        if stale_reason is None:
            typ = "session.commentary.append"
            chunks = split_for_append(text)
        elif self.stale_policy == "drop":
            self._log_words("openai_live_stale_result_dropped", {"reason": stale_reason}, delegation_id=delegation_id)
            return False
        else:
            typ = "session.thinking.append"
            note = (
                f"Late result for an earlier request; {stale_reason}. "
                "Mention it only if it is still what the caller wants; otherwise stay with the current topic. Result: "
            )
            chunks = split_for_append(note + text)
            self._log_words("openai_live_stale_result_quiet", {"reason": stale_reason}, delegation_id=delegation_id)
        # A result landing mid-reconnect waits for the replacement session and
        # appends there. A send that dies mid-flight (socket dropped under us,
        # whether or not the reader has noticed yet) waits for the *next
        # generation* and is retried once, from the first chunk: whatever the
        # dead session got is gone with it — the replacement is seeded with the
        # transcript only. The transport only raises on connection trouble, so
        # "wait for a new session" is the right reaction to any send failure.
        for attempt in range(2):
            if not await self._wait_connected():
                logger.warning("openai_live_result_dropped_session_over", delegation_id=delegation_id)
                return False
            gen_event = self._generation_event  # captured *before* the send
            try:
                for i, chunk in enumerate(chunks):
                    if gen_event.is_set() or not self._connected.is_set():
                        raise ConnectionError("GPT-Live session changed during result delivery")
                    await self.transport.send(
                        {
                            "type": typ,
                            "event_id": f"{delegation_id}_result_{attempt}_{i}",
                            "delegation_id": self._wire_id(delegation_id),
                            "content": chunk,
                        }
                    )
                return stale_reason is None
            except Exception as e:
                logger.warning(
                    "openai_live_result_append_failed", delegation_id=delegation_id, attempt=attempt + 1, error=str(e)
                )
                if attempt == 0 and not await self._wait_next_generation(gen_event):
                    logger.warning("openai_live_result_dropped_session_over", delegation_id=delegation_id)
                    return False
        return False

    async def _run_agent(self, delegation_id: str, prompt: str) -> tuple[str, str | None, str | None]:
        assert self.agent is not None
        # Own the run's context instead of reading it back from the ambient
        # var afterwards, which depends on the task that drives the run: without
        # it the next delegation would start without a parent (no memory). A
        # fresh context with an empty trace is adopted by the top-level invoke
        # as the run's own.
        provider = getattr(self.agent, "tracing_provider", TRACING_UNSET)
        prev = self._last_run_context
        if prev is not None:
            ctx = RunContext(parent_id=prev.id, tracing_provider=provider, platform_config=prev.platform_config)
        else:
            ambient = get_run_context()
            # First delegation: keep the seed (parent_run_id + call_context
            # session data) planted by _seed_call_context, if it is still unused.
            ctx = (
                ambient
                if ambient is not None and not ambient._trace
                else RunContext(parent_id=self.parent_run_id, tracing_provider=provider)
            )
        set_run_context(ctx)
        kwargs: dict[str, Any] = {"prompt": Message(role="user", content=[TextContent(text=prompt)])}
        if self._delegations[delegation_id]["event"] and delegation_id in self._event_turns:
            kwargs["prompt"] = self._event_turns[delegation_id].prompt  # marked as the runtime's, not a person's
        self._events_delivered(delegation_id, ctx)
        if self.model:
            kwargs["model"] = self.model
        if getattr(self.agent, "delivery", "text") != "text":
            # The answer is relayed from the run's text. With delivery="tool" that text is a
            # private draft, so on a call the agent answers in text (as VoiceSession asks it to).
            kwargs["delivery"] = "text"
        # The call is ambient for the run: ``call_context()``, ``current_voice_session()`` in a
        # tool (``end_call``, ``transfer_call``), the outcome-report tool, and the agent's
        # per-turn prompt (:meth:`prompt_for_turn`) all read it from here.
        voice_token = CURRENT_VOICE_SESSION.set(self)
        agen = self.agent(**kwargs)
        text = ""
        final_text: str | None = None
        run_id: str | None = None
        announced: set[str] = set()
        # One tool call is seen twice on a streaming provider (its ToolUse delta, then the
        # tool's own start): the second sighting of a call already shown says nothing.
        shown_calls: set[str] = set()
        starts_owed: dict[str, int] = {}
        leaked = False
        deadline = None if self.delegation_timeout_secs is None else time.monotonic() + self.delegation_timeout_secs
        try:
            while True:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    raise TimeoutError
                async with asyncio.timeout(left) as limit:
                    event = await anext(agen, None)
                if limit.expired():
                    # The run took the cancellation for its tool's and went on: what it says now is made up.
                    raise TimeoutError
                if event is None:
                    break
                self._delegations[delegation_id].setdefault("run_id", event.run_id)
                tool_name: str | None = None
                if isinstance(event, DeltaEvent) and isinstance(event.item, ToolUse) and event.item.name:
                    # Streaming providers: earliest signal. The delta repeats as the input grows.
                    call_key = str(event.item.id or event.item.name)
                    if call_key in shown_calls:
                        continue
                    shown_calls.add(call_key)
                    tool_name = event.item.name
                    starts_owed[tool_name] = starts_owed.get(tool_name, 0) + 1
                elif isinstance(event, StartEvent) and event.parent_call_id is not None:
                    leaf = str(event.path).rsplit(".", 1)[-1]
                    if leaf == "llm":
                        continue
                    if starts_owed.get(leaf):
                        starts_owed[leaf] -= 1  # announced from its delta already
                        continue
                    tool_name = leaf  # non-streaming providers: the tool runnable itself starting
                if tool_name is not None:
                    await self._emit(AgentStatus(text=f"Calling {tool_name}…"))
                    if tool_name not in announced:
                        announced.add(tool_name)
                        await self._progress(delegation_id, f"Working on it: running {tool_name}. No result yet.")
                    continue
                if isinstance(event, StartEvent):
                    continue
                elif isinstance(event, InteractionEvent):
                    await self._emit(
                        AgentInteraction(
                            run_id=event.run_id,
                            interaction_id=event.interaction_id,
                            kind=event.kind,
                            payload=event.payload or {},
                            response_schema=event.response_schema,
                            tool_call_id=event.tool_call_id,
                        )
                    )
                    run_id = event.run_id
                    final_text = (
                        "I need a decision from the caller in the app before I can continue. Tell them briefly."
                    )
                elif isinstance(event, ApprovalEvent):
                    await self._emit(
                        AgentApproval(
                            run_id=event.run_id,
                            approval_id=event.approval_id,
                            kind=event.kind,
                            prompt=event.prompt,
                            ui=event.ui,
                            input=event.input,
                            input_schema=event.input_schema,
                            description=event.description,
                            tool_call_id=event.tool_call_id,
                        )
                    )
                    run_id = event.run_id
                    final_text = (
                        "This action needs the caller's approval in the app before I can continue. Tell them briefly."
                    )
                elif isinstance(event, DeltaEvent) and isinstance(event.item, TextDelta | Text):
                    chunk = event.item.text if isinstance(event.item, Text) else event.item.text_delta
                    text += chunk or ""
                elif isinstance(event, OutputEvent) and event.parent_call_id is None:
                    run_id = run_id or event.run_id
                    if event.status.code == "error" and event.error:
                        raise RuntimeError(event.error.get("message") or "agent run failed")
                    out = event.output
                    if isinstance(out, Message):
                        final_text = final_text or out.collect_text()
                    elif isinstance(out, str) and out:
                        final_text = final_text or out
                    elif out is not None and final_text is None:
                        final_text = (
                            json.dumps(out, default=str)
                            if not hasattr(out, "model_dump_json")
                            else out.model_dump_json()
                        )
            answer = (final_text if final_text is not None else text).strip()
            leaked = _has_text_call(answer, self.agent)
            if leaked:
                # Never turn free text into an invocation or retry a possible side effect.
                # Settle the request on the wire without handing the model the invented facts.
                return _NO_ANSWER, run_id, "unverified_tool_call"
            return answer, run_id, None
        finally:
            with contextlib.suppress(Exception):
                await agen.aclose()
            with contextlib.suppress(ValueError):
                CURRENT_VOICE_SESSION.reset(voice_token)
            # Do not teach the next delegation a fake call format. Keep the
            # parent if a real tool may have acted, even on a bad final reply.
            if ctx._trace and (not leaked or announced):
                self._last_run_context = ctx

    def effective_reply_language(self) -> str | None:
        """The tag the backend agent is told to answer in, or None (it follows the caller)."""
        return self.reply_language

    def _backend_note(self) -> str:
        from ..core.tool import Tool

        tools = getattr(self.agent, "tools", None)
        if not tools:
            return LIVE_BACKEND_NOTE
        note = LIVE_BACKEND_NOTE + "\n\n" + VOICE_TOOL_GUIDANCE
        # A plain function can have a summary in the voice prompt but an empty
        # description in its backend schema. Only fill that gap. The voice
        # instructions can be client-supplied, so never copy text from them.
        instructions = getattr(self.transport, "instructions", None)
        if not isinstance(instructions, str) or not instructions:
            return note
        visible = set(instructions.splitlines())
        summaries = []
        for tool in tools:
            if not isinstance(tool, Tool) or tool.description is not None or tool.defer_loading:
                continue
            line = live_tool_line(tool)
            if ": " in line and line in visible:
                summaries.append(line)
                if len(summaries) == LIVE_TOOL_LIMIT:
                    break
        if summaries:
            note += "\n\nTool descriptions:\n" + "\n".join(summaries)
        return note

    def prompt_for_turn(self, resolved: Any) -> Any:
        """The backend agent's prompt for one delegation: its own, then the call's facts.

        Called by the agent (``Agent._voice_system_prompt``) while this session
        is the ambient call, as for a :class:`~timbal.voice.VoiceSession` turn:
        the ``prompt_call_context_keys`` fields of ``call_context``, the clock,
        and the reply language last. The static prefix is untouched, so it
        caches across delegations.
        """
        return compose_voice_system_prompt(
            resolved,
            voice_note=self._backend_note(),
            call_context=self.call_context,
            call_context_keys=self.prompt_call_context_keys,
            now=datetime.now(UTC),
            reply_language=reply_language_instruction(self.reply_language),
        )

    # -- Internal: run context seed ---------------------------------------------

    async def _seed_call_context(self) -> None:
        # Same contract as VoiceSession._seed_call_context: the parent run and
        # per-call identity must be *on the ambient context* before turn one.
        if not self.parent_run_id and not self.call_context:
            return
        ctx = get_run_context()
        if ctx is None:
            ctx = RunContext(
                parent_id=self.parent_run_id,
                tracing_provider=getattr(self.agent, "tracing_provider", TRACING_UNSET),
            )
        elif self.parent_run_id and ctx.parent_id is None and not ctx._trace:
            ctx.parent_id = self.parent_run_id
        if self.call_context:
            session_data = await ctx.get_session()
            session_data.update(self.call_context)
        set_run_context(ctx)

    # -- Internal: helpers -------------------------------------------------------

    async def _emit(self, ev: VoiceSessionEvent | None) -> None:
        await self._event_queue.put(ev)

    def _settle_pending_events(self) -> None:
        for event in self._events.drain_events(settle=False):
            event._settle("undelivered")

    async def _cleanup(self) -> None:
        for role in ("user", "assistant"):
            with contextlib.suppress(Exception):
                await self._close_row(role)
        leaving = self._end_call_task
        if leaving is not None and not leaving.done() and leaving is not asyncio.current_task():
            if self._transfer_deadline is None:
                leaving.cancel()
            with contextlib.suppress(BaseException):
                await leaving
        if self._transfer_outcome is not None and not self._transfer_outcome.done():
            self._transfer_outcome.set_result("closed")
        if self._event_watch is not None:
            self._event_watch.cancel()
            await asyncio.gather(self._event_watch, return_exceptions=True)
        for held in list(self._held_requests):
            held.cancel()
        await asyncio.gather(*self._held_requests, return_exceptions=True)
        if self._delegation_tasks:
            # Backend work outlives speech by design, but not the session.
            for t in list(self._delegation_tasks):
                t.cancel()
            await asyncio.gather(*self._delegation_tasks, return_exceptions=True)
        for turn in self._event_turns.values():
            turn.release()
        self._settle_pending_events()
        usage = None
        try:
            usage = await self.transport.close()
            # The dispatcher is already cancelled here; the final event's reason
            # lands on the transport.
            self.close_reason = self.close_reason or getattr(self.transport, "close_reason", None)
        except Exception as e:
            logger.debug("openai_live_transport_close_failed", error=str(e))
        self._bank_generation_usage((usage or {}).get("seconds"))
        if self.usage_seconds is not None:
            logger.info(
                "openai_live_session_closed",
                session_id=self.session_id,
                live_session_id=self.live_session_id,
                seconds=self.usage_seconds,
                est_usd=round(self.usage_seconds / 60 * PRICE_PER_MINUTE_USD, 4),
                reason=self.close_reason,
            )
        # One id is minted up front so the manifest can name the run and the
        # run can name the recording — the platform joins them on session_id
        # either way, the ids are a convenience for humans reading one of them.
        run_ctx = self._session_run_context() if self.session_run else None
        if run_ctx is not None:
            self.session_run_id = run_ctx.id
        recording = await self._finalize_recording()
        if run_ctx is not None:
            await self._persist_session_run(run_ctx, recording)

    @property
    def last_run_id(self) -> str | None:
        """Run id of the most recent delegation that got a run — the pointer a
        client continues the *conversation* from (text after voice). The
        session run is not it: it carries no agent memory."""
        for rec in reversed(list(self._delegations.values())):
            if rec.get("run_id"):
                return rec["run_id"]
        return None

    @property
    def est_usd(self) -> float | None:
        return None if self.usage_seconds is None else round(self.usage_seconds / 60 * PRICE_PER_MINUTE_USD, 4)

    def _delegations_brief(self, *, words: bool = True) -> dict[str, dict[str, Any]]:
        keep = ("status", "run_id", "stale", "spoken", "backend_ms", "offset_ms")
        if words:
            keep += ("error", "stale_reason")  # what the caller had said since; an error can quote them too
        return {did: {k: rec[k] for k in keep if k in rec} for did, rec in self._delegations.items()}

    async def _finalize_recording(self) -> dict[str, Any] | None:
        """Flush the call recording + manifest, fire ``on_saved``. Never raises.

        Returns ``{"file", "duration_secs", "layout"}`` for the session run, or None.
        """
        if self._recorder is None:
            return None
        if self.recording_refused:
            from .recording import discard_refused

            discard_refused(self._recorder)
            return None
        try:
            from .recording import build_manifest

            meta: dict[str, Any] = {
                **(self.recording_meta or {}),
                "pipeline": "live",
                "live_session_id": self.live_session_id,
                "usage_seconds": self.usage_seconds,
                "usage_confirmed": self.usage_confirmed,
                "est_usd": self.est_usd,
                "reconnects": self.reconnects,
                "close_reason": self.close_reason,
                "delegations": self._delegations_brief(),
                "last_run_id": self.last_run_id,
                "session_run_id": self.session_run_id,
            }
            if self.parent_run_id:
                meta["parent_run_id"] = self.parent_run_id
            manifest = build_manifest(
                session_id=self.session_id,
                started_at=self.started_at,
                meta=meta,
                transcript=self._transcript,
                turns=self._metrics,
                recorder=self._recorder,
            )
            result = self._recorder.close(manifest=manifest)
        except Exception as e:
            logger.error("recording_finalize_failed", error=str(e), exc_info=True)
            return None
        if result is None:
            return None
        hook = getattr(self._recorder, "on_saved", None)
        if hook is not None:
            try:
                await hook(result)
            except Exception as e:
                logger.error("recording_on_saved_failed", error=str(e), exc_info=True)
        return {
            "file": result.audio_path.name,
            "duration_secs": round(result.duration_secs, 3),
            "layout": getattr(self._recorder, "layout", None),
        }

    def _session_run_context(self) -> RunContext | None:
        """Fresh context for the session run, chained behind the call's last
        delegation run (else the run this call continued) so the platform
        threads every run of one call together."""
        try:
            return RunContext(
                parent_id=self.last_run_id or self.parent_run_id,
                tracing_provider=getattr(self.agent, "tracing_provider", TRACING_UNSET),
            )
        except Exception as e:
            logger.error("openai_live_session_run_context_failed", error=str(e), exc_info=True)
            return None

    async def _persist_session_run(self, ctx: RunContext, recording: dict[str, Any] | None) -> None:
        """Persist the call as one ``voice_live_session`` run.

        Voice seconds land in the run's ``usage`` (``openai/{live_model}:seconds``)
        so the platform's cost rollup sees the $0.05/min that the delegation
        runs — Agent tokens only — never carried; the :class:`LiveSessionSummary`
        goes on the root span's metadata and is the run's output. Never raises.
        """
        from ..core.tool import Tool

        summary = LiveSessionSummary.from_session(self, recording=recording)
        seconds = self.usage_seconds
        live_model = getattr(self.transport, "model", None) or DEFAULT_MODEL
        usage_key = f"openai/{live_model}:seconds"
        started_at = self.started_at

        def handler() -> dict[str, Any]:
            rc = get_run_context()
            if rc is not None:
                if seconds is not None:
                    rc.update_usage(usage_key, int(round(seconds)))
                root = rc.root_span()
                if root is not None:
                    root.metadata["voice_live_session"] = summary.model_dump(mode="json")
                    if started_at is not None:
                        # The run *is* the call: span it from session.started.
                        root.t0 = int(started_at * 1000)
            return summary.model_dump(mode="json")

        prev_ctx = get_run_context()
        try:
            tool = Tool(
                name=SESSION_RUN_NAME,
                handler=handler,
                description="GPT-Live voice call: usage, transcript, delegations and recording.",
                tracing_provider=getattr(self.agent, "tracing_provider", TRACING_UNSET),
            )
            # Fresh context with an empty trace: the top-level invoke adopts it
            # as the run's own (same bootstrap as _seed_call_context).
            set_run_context(ctx)
            out = await tool().collect()
            if out.status.code != "success":
                logger.warning("openai_live_session_run_not_ok", status=out.status.code, error=out.error)
            logger.info(
                "openai_live_session_run_saved",
                run_id=out.run_id,
                session_id=self.session_id,
                seconds=seconds,
                parent_id=ctx.parent_id,
            )
        except Exception as e:
            logger.error("openai_live_session_run_failed", error=str(e), exc_info=True)
        finally:
            set_run_context(prev_ctx)


class LiveSessionSummary(BaseModel):
    """Serializable end-of-session snapshot (transcript, metrics, delegations, usage).

    Output and root-span metadata of the ``voice_live_session`` run; also what a
    host can hand to its own store.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str | None
    live_session_id: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    usage_seconds: float | None
    usage_confirmed: bool = True
    reconnects: int = 0
    est_usd: float | None
    close_reason: str | None
    parent_run_id: str | None = None
    last_run_id: str | None = None
    """Continue the conversation from here (agent memory), not from the session run."""
    session_run_id: str | None = None
    recording: dict[str, Any] | None = None
    """``{"file", "duration_secs", "layout"}`` when a recorder was attached."""
    recording_refused: bool = False
    """The caller refused to be recorded: no transcript, and no words in ``delegations``."""
    transcript: list[TranscriptEntry]
    delegations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    metrics: list[TurnMetrics] = Field(default_factory=list)

    @classmethod
    def from_session(cls, s: LiveSession, *, recording: dict[str, Any] | None = None) -> LiveSessionSummary:
        return cls(
            session_id=s.session_id,
            live_session_id=s.live_session_id,
            started_at=s.started_at,
            ended_at=time.time(),
            usage_seconds=s.usage_seconds,
            usage_confirmed=s.usage_confirmed,
            reconnects=s.reconnects,
            est_usd=s.est_usd,
            close_reason=s.close_reason,
            parent_run_id=s.parent_run_id,
            last_run_id=s.last_run_id,
            session_run_id=s.session_run_id,
            recording=recording,
            recording_refused=s.recording_refused,
            transcript=[] if s.recording_refused else s.transcript,
            delegations=s._delegations_brief(words=False) if s.recording_refused else s.delegations,
            metrics=s.metrics,
        )
