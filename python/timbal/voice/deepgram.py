"""Deepgram realtime STT for :class:`~timbal.voice.VoiceSession`.

Two providers over raw WebSockets (no Deepgram SDK):

* :class:`DeepgramFluxSTT` — ``wss://api.deepgram.com/v2/listen`` (Flux).
  Model-native end-of-turn detection: ``TurnInfo`` events carry the whole
  turn transcript plus an EOU confidence. ``EndOfTurn`` maps to a committed
  transcript, so pair it with ``ProviderTurnDetector`` — Flux already did the
  Smart Turn / Namo / HOLD work server-side (~260ms EOU, ``eot_threshold``).
* :class:`DeepgramNovaSTT` — ``wss://api.deepgram.com/v1/listen`` (Nova-3 &
  friends). ASR only: interim results map to partials; ``is_final`` segments
  are buffered and flushed as one committed utterance on ``speech_final``
  (Deepgram's documented recipe). Timbal turn detection stays fully engaged,
  including the VAD endpointing fast path via ``Finalize``.

Requires ``websockets`` (already a core dep) and ``DEEPGRAM_API_KEY``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlencode

import structlog
from pydantic import SecretStr
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from .._openai_audio import is_openai_stt_model
from ._tasks import cancel_and_reap, close_ws_receiver
from .providers import (
    AudioInputConfig,
    SpeechToText,
    TranscriptEvent,
    _TranscriptQueue,
    reported_language,
)

logger = structlog.get_logger("timbal.voice.deepgram")

_DG_HOST = "api.deepgram.com"

DEFAULT_FLUX_MODEL = "flux-general-multi"
DEFAULT_NOVA_MODEL = "nova-3"

# Flux docs strongly recommend ~80ms chunks for model latency; Nova is happy
# with the same cadence (their examples use 100ms). Flush as soon as we have
# that much PCM16 mono @ 16 kHz — don't wait for a timer tick (timer-only
# flush made Flux Update partials feel "wait until you shut up").
_AUDIO_FLUSH_INTERVAL = 0.08
_AUDIO_FLUSH_BYTES = int(16_000 * _AUDIO_FLUSH_INTERVAL * 2)  # 2560
# Nova drops the socket with NET-0001 after ~10s without audio; send KeepAlive
# well inside that window (Deepgram recommends every 3-5s).
_NOVA_KEEPALIVE_INTERVAL = 5.0
# Flux acks a Configure in a few hundred ms. Past this the ack is treated as
# lost so later updates are not queued behind it forever.
_CONFIGURE_ACK_TIMEOUT_SECS = 3.0


# ``eot_threshold`` at which Flux suppresses natural end of turn: the patient setting.
_PATIENT_EOT_THRESHOLD = 1.0
# A message refused because another was pending is sent again at most this often.
_CONFIGURE_MAX_ATTEMPTS = 3


def _configure_thresholds(msg: dict[str, Any]) -> dict[str, Any]:
    thresholds = msg.get("thresholds")
    return thresholds if isinstance(thresholds, dict) else {}


def _configure_busy(msg: dict[str, Any]) -> bool:
    """Flux refused a Configure because another one had not been answered yet."""
    code = str(msg.get("code") or "")
    text = str(msg.get("description") or msg.get("message") or "").lower()
    return code == "CONFIGURE_ALREADY_PENDING" or "pending" in text


@dataclasses.dataclass(frozen=True)
class _PendingConfigure:
    kind: str
    body: dict[str, Any]
    patient: bool = False
    attempts: int = 0

    def followed_by(self, newer: _PendingConfigure) -> _PendingConfigure:
        """Vocabulary and language hints replace whole lists. Turn settings are patches."""
        if self.kind != "thresholds":
            return newer
        patch = newer.body["thresholds"]
        thresholds = self.body["thresholds"] | patch
        if "eager_eot_threshold" in thresholds and "eot_threshold" in thresholds:
            thresholds["eager_eot_threshold"] = min(thresholds["eager_eot_threshold"], thresholds["eot_threshold"])
        return dataclasses.replace(
            newer,
            body={"thresholds": thresholds},
            patient=newer.patient if "eot_threshold" in patch else self.patient,
        )


# How long a sent Configure has waited for its answer (``_SentConfigure.expired``).
_IN_FLIGHT = 0  # its first answer window is open
_OVERDUE = 1  # the first window ran out: the next message may go out past it, its answer keeps its place
_GIVEN_UP = 2  # the second window ran out too: it no longer holds the queue


@dataclasses.dataclass(eq=False)
class _SentConfigure:
    """A Configure written to the socket that no answer has been attributed to yet."""

    message: _PendingConfigure
    expired: int = _IN_FLIGHT
    # A refusal attributed to an older, given-up message may have been this
    # one's answer. If its own answer does not come within one more window, it
    # was: it is settled then, not given up.
    maybe_answered: bool = False


# Stands for a Configure Flux is still working on that the adapter has settled
# already (an answer was taken for it that was another's). Nothing rules it out.
_UNKNOWN_CONFIGURE = _PendingConfigure(kind="unknown", body={})


def _configure_matches(message: _PendingConfigure, msg: dict[str, Any]) -> bool:
    """A ``ConfigureSuccess`` does not contradict ``message``.

    Flux reports the active config in its answer. A field it does not report
    cannot rule the message out.
    """
    for key, sent in message.body.items():
        got = msg.get(key)
        if got is None:
            continue
        if isinstance(sent, dict):
            if not isinstance(got, dict):
                return False
            for name, value in sent.items():
                if name in got and not _same_value(got[name], value):
                    return False
        elif not _same_value(got, sent):
            return False
    return True


def _same_value(got: Any, sent: Any) -> bool:
    if isinstance(got, (int, float)) and isinstance(sent, (int, float)):
        return abs(float(got) - float(sent)) < 1e-6
    return got == sent


# Query params Flux accepts (used to filter stt_extra passthrough).
_FLUX_QUERY_KEYS = frozenset(
    {
        "eot_threshold",
        "eager_eot_threshold",
        "eot_timeout_ms",
        "keyterm",
        "tag",
        "mip_opt_out",
        "profanity_filter",
        "numerals",
        "redact",
    }
)


def _resolve_api_key(explicit: str | SecretStr | None) -> str:
    if isinstance(explicit, SecretStr):
        return explicit.get_secret_value()
    if explicit:
        return explicit
    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        raise ValueError("Set DEEPGRAM_API_KEY or pass api_key to the provider.")
    return key


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def flux_language_hints(config: AudioInputConfig, model: str) -> list[str]:
    """Hints for this Flux model.

    ``languages`` is the explicit list and is an error on English-only Flux.
    A single ``language`` on that model is omitted, which is the historical
    connect behavior, because that model rejects ``language_hint``.
    """
    multi = str(model).endswith("-multi")
    if config.languages:
        if not multi:
            raise ValueError(
                "flux-general-en does not accept language hints. Use flux-general-multi, or leave stt_languages unset."
            )
        return list(config.languages)
    if config.language and multi:
        return [config.language]
    return []


def _encoding_param(config: AudioInputConfig) -> str:
    """Timbal speaks PCM16LE mono end-to-end; Deepgram calls that ``linear16``."""
    if config.encoding in ("pcm_s16le", "linear16", ""):
        return "linear16"
    return config.encoding


def _flux_confidence(value: Any) -> float | None:
    """Clamp Flux ``end_of_turn_confidence`` into ``[0, 1]``, or ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score != score:  # NaN
        return None
    return min(1.0, max(0.0, score))


class _DeepgramSTTBase(SpeechToText):
    """Shared WS plumbing: buffered audio flusher, receiver task, event queue."""

    def __init__(self, api_key: str | SecretStr | None = None) -> None:
        self._api_key_explicit = api_key
        self._api_key: str | None = None
        self._ws: Any = None
        self._buf = bytearray()
        # Covers buffer mutation *and* ``_ws.send``: ``push_audio`` (threshold
        # flush) and ``_flush_loop`` both drain PCM onto the socket; without a
        # single lock those awaits interleave and Deepgram can see out-of-order
        # or concurrent frames. Control frames (KeepAlive / Finalize / Close)
        # share it too.
        self._wire_lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._flusher: asyncio.Task[None] | None = None
        self._keepalive: asyncio.Task[None] | None = None  # Nova only
        self._receiver: asyncio.Task[None] | None = None
        self._queue = _TranscriptQueue()
        self._input_config: AudioInputConfig | None = None
        # Entity patience sets ``eager_suppressed`` while a number, spelled
        # sequence, email, or code is still open. EagerEndOfTurn is then not
        # handed to ``on_eager_end_of_turn`` (speculative generation must not
        # start on a fragment). Default off: eager stays log-only, as before.
        self.eager_suppressed = False
        self.eager_suppressed_count = 0
        self.on_eager_end_of_turn: Any = None
        self.patient_thresholds_live = False
        # Flux processes one ``Configure`` at a time and answers each once, in
        # the order they were sent. One sent while another is pending is refused
        # at once ("Too many pending `Configure` messages"), so a refused restore
        # would leave patient thresholds on the socket. Answers carry no id. So
        # every Configure written is answered, lost, or still in
        # ``_configure_sent``, exactly one of the three:
        #
        # * ``_configure_sent`` holds, oldest first, every Configure written to
        #   the socket (a failed write leaves at once: it never reached Flux)
        #   that no answer has been attributed to. Each answer is
        #   attributed to exactly one entry, which leaves: a busy refusal to the
        #   newest, any other answer as ``_answered_entry`` decides. Entries
        #   ahead of that one are lost, since their answers would have come
        #   first, and leave with it. A refusal taken for a given-up entry's
        #   may have been a newer one's: those leave, answered by it, if their
        #   own answer does not come within one more window
        #   (``maybe_answered``). After a busy refusal with no entry left, a
        #   stand-in (``_UNKNOWN_CONFIGURE``) takes the place of the one Flux
        #   is still working on.
        # * ``expired`` never grows from oldest to newest: given-up entries,
        #   then overdue ones, then at most one in flight, the newest. A busy
        #   refusal proves an older message is still pending, so one entry is
        #   left overdue after it: nothing more goes out before an answer or
        #   a window running out.
        # * The answer timer runs exactly while an entry is in flight or
        #   overdue, for the newest such entry and its current window.
        # * ``_configure_waiting`` holds the latest unsent message per kind. One
        #   goes out when nothing is in flight or overdue, or past an overdue
        #   answer when a window runs out.
        self._configure_sent: collections.deque[_SentConfigure] = collections.deque()
        self._configure_waiting: dict[str, _PendingConfigure] = {}
        self._configure_timeout: asyncio.Task[None] | None = None
        self._configure_timed: tuple[_SentConfigure, int] | None = None

    def _build_uri(self, config: AudioInputConfig) -> str:
        raise NotImplementedError

    async def connect(self, config: AudioInputConfig) -> None:
        self._api_key = _resolve_api_key(self._api_key_explicit)
        self._input_config = config
        self._reset_configure()
        uri = self._build_uri(config)
        logger.debug("dg_stt_connecting", uri=uri[:160])
        self._ws = await ws_connect(
            uri,
            additional_headers={"Authorization": f"Token {self._api_key}"},
        )
        self._stop.clear()
        # A new socket starts from its connect parameters: nothing patient, nothing waiting for an answer.
        self.patient_thresholds_live = False
        self._flusher = asyncio.create_task(self._flush_loop())
        self._receiver = asyncio.create_task(self._receive_loop())

    async def push_audio(self, chunk: bytes) -> None:
        """Forward mic PCM to Deepgram with minimal buffering.

        Flux wants ~80ms frames for low-latency ``Update`` partials; a
        timer-only flusher made captions feel commit-gated ("wait until you
        shut up"). Send as soon as we have ≥80ms, and let the flush loop
        drain any trailing remainder.
        """
        if not chunk:
            return
        async with self._wire_lock:
            self._buf.extend(chunk)
            if len(self._buf) < _AUDIO_FLUSH_BYTES or self._ws is None:
                return
            raw = bytes(self._buf)
            self._buf.clear()
            try:
                await self._ws.send(raw)
            except ConnectionClosed:
                pass

    async def _flush_audio(self) -> None:
        async with self._wire_lock:
            if self._ws is None:
                return
            raw = bytes(self._buf)
            self._buf.clear()
            if not raw:
                return
            try:
                await self._ws.send(raw)
            except ConnectionClosed:
                pass

    async def _flush_loop(self) -> None:
        try:
            while not self._stop.is_set():
                await asyncio.sleep(_AUDIO_FLUSH_INTERVAL)
                await self._flush_audio()
        except asyncio.CancelledError:
            raise
        except ConnectionClosed:
            pass

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        raise NotImplementedError

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw_msg in self._ws:
                if isinstance(raw_msg, bytes):
                    continue
                try:
                    msg = json.loads(raw_msg)
                except ValueError:
                    continue
                await self._handle_message(msg)
            # websockets ends iteration normally for 1000/1001 (and no status),
            # so provider-initiated closes do not always raise ConnectionClosed.
            if not self._stop.is_set():
                code = getattr(self._ws, "close_code", None)
                logger.warning("dg_stt_ws_closed_unrequested", code=code)
                await self._queue.put(TranscriptEvent(type="error", text="STT connection closed unexpectedly"))
        except ConnectionClosed as e:
            if self._stop.is_set():
                # Requested teardown (close() sent CloseStream); silence is correct.
                logger.debug("dg_stt_ws_closed", error=str(e))
            else:
                # Provider-initiated, any code — 1000/1001 included. The provider
                # hanging up mid-call is not the user hanging up; ending the
                # session silently made the two indistinguishable.
                logger.warning("dg_stt_ws_closed_unrequested", error=str(e))
                await self._queue.put(TranscriptEvent(type="error", text=f"STT connection closed: {e}"))
        except Exception as e:
            logger.error("dg_stt_receive_error", error=str(e), exc_info=True)
            await self._queue.put(TranscriptEvent(type="error", text=f"STT receive error: {e}"))
        finally:
            await self._queue.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if item.type == "error":
                raise RuntimeError(item.text)
            # TurnResumed cancels a speculative reply even with an empty transcript.
            if item.type == "resumed" or item.text:
                yield item

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._wire_lock:
            if self._ws is None:
                return
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps(payload))

    @property
    def _configure_inflight(self) -> _PendingConfigure | None:
        """The message whose first answer window is open, if any."""
        if self._configure_sent and self._configure_sent[-1].expired == _IN_FLIGHT:
            return self._configure_sent[-1].message
        return None

    @property
    def _configure_unanswered(self) -> int:
        """Sent messages whose answer still holds the queue: the one in flight and overdue ones."""
        return sum(entry.expired < _GIVEN_UP for entry in self._configure_sent)

    async def _configure(self, kind: str, body: dict[str, Any], *, patient: bool = False) -> bool:
        """Send one ``Configure``, or hold it until Flux has answered the earlier ones.

        False when it could not be sent (no socket, a failed send); True once
        it is on the wire or waiting its turn.
        """
        return await self._send_configure(_PendingConfigure(kind=kind, body=body, patient=patient))

    def _queue_configure(self, message: _PendingConfigure, *, retry: bool = False) -> None:
        queued = self._configure_waiting.get(message.kind)
        if queued is not None:
            message = message.followed_by(queued) if retry else queued.followed_by(message)
        self._configure_waiting[message.kind] = message

    async def _send_configure(self, message: _PendingConfigure | None = None, *, force: bool = False) -> bool:
        # Serialize queue decisions with writes so a later patch cannot overtake
        # one waiting behind mic audio. Cancellation here leaves no entry to time out.
        async with self._wire_lock:
            if message is not None and (self._configure_unanswered or self._configure_waiting):
                self._queue_configure(message)
                return True
            if message is None:
                if not self._can_send_next_configure(force):
                    return True
                message = self._configure_waiting.pop(next(iter(self._configure_waiting)))
            if self._ws is None:
                return False
            entry = _SentConfigure(message)
            # Record before send. An answer can arrive while the socket drains.
            self._configure_sent.append(entry)
            try:
                await self._ws.send(json.dumps({"type": "Configure", **message.body}))
                sent = True
            except asyncio.CancelledError:
                # The frame may already be on the wire. Bound the wait for its answer.
                self._sync_configure_timer()
                raise
            except Exception as e:
                logger.warning("dg_flux_configure_send_failed", error=str(e))
                sent = False
        if entry not in self._configure_sent:
            # Answered while the send drained: already settled, nothing left to wait for.
            return sent
        if not sent:
            # Never reached Flux: nothing was applied and no answer will come.
            self._configure_sent.remove(entry)
            self._sync_configure_timer()
            await self._send_next_configure()
            return False
        self._sync_configure_timer()
        return True

    def _sync_configure_timer(self) -> None:
        """Keep the answer timer on the newest message in flight or overdue, for the window it is in."""
        target = next((entry for entry in reversed(self._configure_sent) if entry.expired < _GIVEN_UP), None)
        timed = None if target is None else (target, target.expired)
        if timed == self._configure_timed:
            return
        self._cancel_configure_timeout()
        if timed is not None:
            self._configure_timed = timed
            self._configure_timeout = asyncio.create_task(self._configure_answer_timeout(*timed))

    async def _configure_answer_timeout(self, entry: _SentConfigure, expired: int) -> None:
        await asyncio.sleep(_CONFIGURE_ACK_TIMEOUT_SECS)
        if self._configure_timed != (entry, expired):
            return
        self._configure_timeout, self._configure_timed = None, None
        logger.warning(
            "dg_flux_configure_ack_timeout",
            kind=entry.message.kind,
            window=expired + 1,
            unanswered=self._configure_unanswered,
        )
        # Everything sent before it has now waited two windows or more.
        for older in list(self._configure_sent):
            if older is entry:
                break
            self._give_up(older)
        if expired == _OVERDUE:
            self._give_up(entry)
        else:
            entry.expired = _OVERDUE
        # Overdue: its answer keeps its place, so it is not taken for the next
        # message's, and the next message goes out past it (if Flux still has
        # it pending, that one is refused as busy and requeued). With nothing
        # to send, it gets one more window. Given up: it no longer holds the
        # queue, so a lost answer cannot hold it for good.
        await self._send_next_configure(force=True)
        self._sync_configure_timer()

    async def _configure_answered(self, ok: bool, msg: dict[str, Any]) -> None:
        """One ``ConfigureSuccess`` / ``ConfigureFailure``, attributed to exactly one sent message.

        Answers carry no request id, so which message one belongs to is
        inferred from order (see ``_configure_sent``). The applied thresholds
        are read from the success payload itself, so the recorded state does
        not depend on that inference: a success reports the config Flux has
        active, and answers arrive in order.
        """
        if ok:
            self._apply_configure_success(msg)
        if not self._configure_sent:
            logger.info("dg_flux_configure_answer_unmatched", ok=ok)
            return
        if not ok and _configure_busy(msg):
            # Refused on arrival because an older one is still pending: the
            # newest one. The next message waits one window for that older
            # answer: the newest one left is waited for again, or, with none
            # left, one that stands for it.
            self._requeue_configure(self._configure_sent.pop().message)
            if not self._configure_sent:
                self._configure_sent.append(_SentConfigure(_UNKNOWN_CONFIGURE))
            self._configure_sent[-1].expired = _OVERDUE
        else:
            answered, sole = self._answered_entry(ok, msg)
            while (entry := self._configure_sent.popleft()) is not answered:
                # Its answer would have come before this one: it will not come.
                logger.info("dg_flux_configure_answer_lost", kind=entry.message.kind)
            if not ok and answered.expired == _GIVEN_UP:
                # A refusal names no message, and this one's answer was presumed
                # lost: the refusal may be a newer one's. Each newer one goes out
                # again; one still waited for gets one more window for its own
                # answer, and if none comes, the refusal was it (one given up on
                # is settled now). Repeating an update is harmless, losing one
                # is not.
                for newer in reversed(list(self._configure_sent)):
                    self._requeue_configure(newer.message)
                    newer.maybe_answered = True
                    if newer.expired == _GIVEN_UP:
                        self._give_up(newer)
                    else:
                        newer.expired = _OVERDUE
            self._settle_thresholds(ok, msg, answered.message, sole=sole)
        self._sync_configure_timer()
        await self._send_next_configure()

    def _give_up(self, entry: _SentConfigure) -> None:
        """Its answer has had its windows: settled if a refusal may have been it, else presumed lost."""
        if entry.maybe_answered:
            # Its copy is queued: what Flux makes of it is that copy's answer.
            logger.info("dg_flux_configure_refusal_taken_as_its_answer", kind=entry.message.kind)
            self._configure_sent.remove(entry)
        else:
            entry.expired = _GIVEN_UP

    def _answered_entry(self, ok: bool, msg: dict[str, Any]) -> tuple[_SentConfigure, bool]:
        """The sent message this answer is for, and whether no other one still waited for could have had it.

        A refusal names none, so order decides: the oldest. A success reports
        the config Flux has active, which rules out a message it contradicts:
        it is for the oldest message in flight or overdue that it does not rule
        out, else for the oldest given-up one (their answers are presumed lost),
        else, ruling out all of them, for the oldest.
        """
        waited = [entry for entry in self._configure_sent if entry.expired < _GIVEN_UP]
        given_up = [entry for entry in self._configure_sent if entry.expired == _GIVEN_UP]
        if ok:
            for candidates in (waited, given_up):
                fit = [entry for entry in candidates if _configure_matches(entry.message, msg)]
                if fit:
                    return fit[0], len(fit) == 1
        return self._configure_sent[0], len(self._configure_sent) == 1

    def _settle_thresholds(self, ok: bool, msg: dict[str, Any], message: _PendingConfigure, *, sole: bool) -> None:
        if message.kind != "thresholds" or "eot_threshold" not in message.body["thresholds"]:
            return
        if ok:
            if sole and not _configure_thresholds(msg):
                # A success that reports no thresholds stands for this message's
                # only when no other one could have received it.
                self.patient_thresholds_live = message.patient
        elif not message.patient and self.patient_thresholds_live and message.attempts == 0:
            # A rejected restore leaves the patient thresholds applied. Try once more.
            self._queue_configure(dataclasses.replace(message, attempts=1), retry=True)

    def _apply_configure_success(self, msg: dict[str, Any]) -> None:
        thresholds = _configure_thresholds(msg)
        eot = thresholds.get("eot_threshold")
        if isinstance(eot, (int, float)):
            self.patient_thresholds_live = float(eot) >= _PATIENT_EOT_THRESHOLD

    def _requeue_configure(self, message: _PendingConfigure) -> None:
        if message is _UNKNOWN_CONFIGURE:
            return
        if message.attempts >= _CONFIGURE_MAX_ATTEMPTS:
            logger.warning("dg_flux_configure_dropped", kind=message.kind, attempts=message.attempts)
            return
        self._queue_configure(dataclasses.replace(message, attempts=message.attempts + 1), retry=True)

    def _can_send_next_configure(self, force: bool) -> bool:
        """Only a timeout can advance past an overdue answer."""
        return (
            bool(self._configure_waiting)
            and self._configure_inflight is None
            and (force or not self._configure_unanswered)
        )

    async def _send_next_configure(self, *, force: bool = False) -> None:
        # An answer can arrive before send returns. Avoid waiting on the wire
        # unless a message is ready, then recheck under the lock.
        if self._can_send_next_configure(force):
            await self._send_configure(force=force)

    def _cancel_configure_timeout(self) -> None:
        task, self._configure_timeout = self._configure_timeout, None
        self._configure_timed = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _reset_configure(self) -> None:
        self._cancel_configure_timeout()
        self._configure_sent.clear()
        self._configure_waiting.clear()

    async def close(self) -> None:
        self._reset_configure()
        self._stop.set()
        drain = False
        try:
            await cancel_and_reap(self._flusher, self._keepalive)
            with contextlib.suppress(Exception):
                await self._flush_audio()
            await self._send_json({"type": "CloseStream"})
            drain = True
        finally:
            self._flusher = self._keepalive = None
            ws, self._ws = self._ws, None
            receiver, self._receiver = self._receiver, None
            await close_ws_receiver(ws, receiver, drain=drain)


class DeepgramFluxSTT(_DeepgramSTTBase):
    """Deepgram Flux (``/v2/listen``) — conversational STT with native EOU.

    ``TurnInfo`` mapping:

    * ``Update`` / ``StartOfTurn`` → ``partial`` (transcript is the whole turn
      so far, matching how the session treats Scribe partials)
    * ``EndOfTurn`` → ``committed``
    * ``EagerEndOfTurn`` → ``eager`` and ``TurnResumed`` → ``resumed``, with
      ``end_of_turn_confidence``. Predictions only: they do not commit.
      During-speech prediction commits from them when speculation is off.
      Speculative generation holds a reply from them when it is on.
      While ``eager_suppressed`` is set (entity / spelling patience), eager
      events are dropped so that reply cannot start on a half-read number.

    Flux emits the eager pair only when ``eager_eot_threshold`` is on the
    connection. Both features set that from
    :func:`timbal.voice.predictive_eou.flux_eager_threshold`, once, strictly
    below ``eot_threshold``. Deepgram guarantees the ``EndOfTurn`` transcript
    matches the preceding ``EagerEndOfTurn`` unless ``TurnResumed`` came first.

    ``commit()`` is a no-op: the Flux turn machine owns endpointing, there is
    no client-side force-commit. Run with ``turn_detector="provider"`` and
    VAD endpointing off (the server wires both automatically).
    """

    native_eou = True

    def _build_uri(self, config: AudioInputConfig) -> str:
        extra = dict(config.extra)
        host = str(extra.pop("stt_host", _DG_HOST))
        if config.keyterms:
            extra.pop("keyterm", None)
            extra.pop("keyterms", None)
        # Ignore foreign model ids (e.g. a scribe_* id left in TIMBAL_STT_MODEL
        # when only TIMBAL_STT_PROVIDER was switched).
        model = config.model if is_flux_model(config.model) else DEFAULT_FLUX_MODEL

        params: list[tuple[str, str]] = [
            ("model", model),
            ("encoding", _encoding_param(config)),
            ("sample_rate", str(config.sample_rate)),
        ]
        # Flux rejects `language`. Multi accepts repeated language_hint.
        for hint in flux_language_hints(config, model):
            params.append(("language_hint", hint))
        for term in config.keyterms:
            params.append(("keyterm", term))
        # Default 5s leaves stranded Update partials hanging in the UI until
        # the session sweeper synthesizes a commit. Prefer Flux's own
        # EndOfTurn; keep this under the session stale window (2.5s).
        if "eot_timeout_ms" not in extra:
            params.append(("eot_timeout_ms", "2000"))
        # Deepgram's 0.7 ends a turn on a mid-sentence pause: swept over the
        # pause-merge family, it merges 68% against 82% at 0.8 and 91% at 0.9,
        # monotonically, for 635ms / 859ms / 1944ms of dead air. 0.8 buys fourteen
        # points for 214ms and takes the cell to 100% with no ghost turns; 0.9 buys
        # nine more for a further second, which is worse dead air than ElevenLabs.
        # `provider` has no hold of its own, so on Flux this value *is* the turn
        # policy — it is the only setting that can merge a pause there.
        if "eot_threshold" not in extra:
            params.append(("eot_threshold", "0.8"))
        for k, v in extra.items():
            if v is None or k.startswith("_") or k not in _FLUX_QUERY_KEYS:
                continue
            if isinstance(v, (list, tuple)):
                params.extend((k, str(item)) for item in v)
            else:
                params.append((k, str(v).lower() if isinstance(v, bool) else str(v)))
        return f"wss://{host}/v2/listen?{urlencode(params)}"

    async def commit(self) -> None:
        """No-op: Flux's turn machine owns endpointing (no force-commit API)."""

    async def update_keyterms(self, keyterms: list[str]) -> bool:
        """Replace the Flux vocabulary. The list is not merged with the old one.

        Already transcribed audio is left as it was. An empty list clears the
        terms. ``flux-general-en`` and ``flux-general-multi`` both accept this.
        True once sent or queued, not once Flux applied it: a rejection is
        only logged (``dg_flux_configure_failed``).
        """
        from .config import validate_keyterms

        terms = validate_keyterms(keyterms)
        config = self._input_config
        if config is None or self._ws is None or self._stop.is_set():
            return False
        if not await self._configure("keyterms", {"keyterms": terms}):
            return False
        self._input_config = config.model_copy(update={"keyterms": list(terms)})
        return True

    async def update_language(self, language: str | None) -> bool:
        """Replace ``language_hints`` on the open Flux socket.

        Query-string ``language_hint`` is fixed at connect. Flux's ``Configure``
        message replaces it mid-stream: a non-empty list locks the new hint,
        ``[]`` clears it and the model goes back to auto-detect. Already
        transcribed audio is not reprocessed. ``flux-general-en`` rejects
        language hints, so this returns False there and the stored config is
        what a later ``connect`` would use. Like :meth:`update_keyterms`, True
        means sent or queued, not applied.
        """
        config = self._input_config
        if config is None or self._ws is None or self._stop.is_set():
            return False
        model = config.model if is_flux_model(config.model) else DEFAULT_FLUX_MODEL
        if not str(model).endswith("-multi"):
            return False
        hint = (language or "").strip()
        if hint:
            from .config import FLUX_MULTI_LANGUAGES, language_key
            from .language import normalize_language_tag

            tag = normalize_language_tag(hint)
            if tag is None or language_key(tag) not in FLUX_MULTI_LANGUAGES:
                return False
            hint = tag
        return await self._configure("language_hints", {"language_hints": [hint] if hint else []})

    async def configure_turn(
        self,
        *,
        eot_threshold: float | None = None,
        eot_timeout_ms: int | None = None,
        eager_eot_threshold: float | None = None,
        patient: bool = False,
    ) -> bool:
        """Push Flux turn knobs mid-call (``Configure`` control message).

        Thresholds are nested under ``thresholds``, per Deepgram's Configure
        docs. Omitted keys are left unchanged on the socket. Values are
        clamped to the documented ranges (``eot_threshold`` 0.5–1.0,
        ``eager_eot_threshold`` 0.3–0.9 and ≤ ``eot_threshold`` when both are
        sent, ``eot_timeout_ms`` 500–60000). :attr:`patient_thresholds_live`
        follows the ``eot_threshold`` a ``ConfigureSuccess`` reports as applied
        (``patient`` is the fallback when it reports none and no other Configure
        was waiting for an answer); a rejection leaves
        it as it was, and a rejected restore is retried once. Sent after Flux
        answers any earlier ``Configure``. Waiting updates combine, taking
        the latest value of each field. A send that fails or an answer that does not come
        within a few seconds releases the queue. False when it could not be
        sent; True when sent or queued.

        https://developers.deepgram.com/docs/flux/configure
        """
        thresholds: dict[str, float | int] = {}
        if eot_threshold is not None:
            thresholds["eot_threshold"] = _clamp(float(eot_threshold), 0.5, 1.0)
        if eot_timeout_ms is not None:
            thresholds["eot_timeout_ms"] = int(_clamp(float(eot_timeout_ms), 500, 60_000))
        if eager_eot_threshold is not None:
            eager = _clamp(float(eager_eot_threshold), 0.3, 0.9)
            eot = thresholds.get("eot_threshold")
            if isinstance(eot, (int, float)) and eager > eot:
                eager = float(eot)
            if eager >= 0.3:
                thresholds["eager_eot_threshold"] = eager
        if not thresholds:
            return True
        return await self._configure("thresholds", {"thresholds": thresholds}, patient=patient)

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        mt = msg.get("type", "")
        if mt == "Connected":
            logger.info("dg_flux_session_started", request_id=msg.get("request_id"))
            return
        if mt == "TurnInfo":
            event = msg.get("event", "")
            text = (msg.get("transcript") or "").strip()
            if event == "EndOfTurn":
                logger.debug(
                    "dg_flux_end_of_turn",
                    eou_confidence=msg.get("end_of_turn_confidence"),
                    turn_index=msg.get("turn_index"),
                )
                if text:
                    # ``languages`` is on every TurnInfo of flux-general-multi (English-only Flux sends none).
                    language = reported_language(msg.get("languages"))
                    await self._queue.put(TranscriptEvent(type="committed", text=text, language=language))
                else:
                    self._queue.after_empty = True
            elif event in ("Update", "StartOfTurn"):
                if text:
                    await self._queue.put(TranscriptEvent(type="partial", text=text))
            elif event == "EagerEndOfTurn":
                if self.eager_suppressed:
                    self.eager_suppressed_count += 1
                    logger.info(
                        "dg_flux_eager_suppressed",
                        eou_confidence=msg.get("end_of_turn_confidence"),
                        text_preview=text[:80],
                    )
                    return
                confidence = _flux_confidence(msg.get("end_of_turn_confidence"))
                logger.info(
                    "dg_flux_eager_event",
                    turn_event=event,
                    eou_confidence=confidence,
                    text_preview=text[:80],
                )
                await self._queue.put(TranscriptEvent(type="eager", text=text, confidence=confidence))
                if self.on_eager_end_of_turn is not None:
                    self.on_eager_end_of_turn(text)
            elif event == "TurnResumed":
                confidence = _flux_confidence(msg.get("end_of_turn_confidence"))
                logger.info(
                    "dg_flux_eager_event",
                    turn_event=event,
                    eou_confidence=confidence,
                    text_preview=text[:80],
                )
                await self._queue.put(TranscriptEvent(type="resumed", text=text, confidence=confidence))
            return
        if mt == "ConfigureSuccess":
            await self._configure_answered(True, msg)
            logger.info("dg_flux_configure_ok", patient=self.patient_thresholds_live)
            return
        if mt == "ConfigureFailure":
            await self._configure_answered(False, msg)
            logger.warning(
                "dg_flux_configure_failed",
                description=msg.get("description") or msg.get("message") or msg.get("error"),
            )
            return
        if mt in ("Error", "FatalError"):
            err = msg.get("description") or msg.get("message") or "Unknown Flux error"
            logger.error("dg_flux_fatal", error=err, code=msg.get("code"))
            await self._queue.put(TranscriptEvent(type="error", text=f"STT fatal: {err}"))


class DeepgramNovaSTT(_DeepgramSTTBase):
    """Deepgram Nova (``/v1/listen``) — plain streaming ASR.

    Per Deepgram's endpointing guide, ``is_final`` segments are buffered and
    concatenated; ``speech_final`` flushes the buffer as one committed
    utterance. Interims map to partials (buffer + interim, so the session
    sees the whole utterance so far, like Scribe).

    ``commit()`` sends ``Finalize`` — Deepgram flushes its audio buffer and
    replies with a final (``from_finalize: true``) result, so the Timbal VAD
    endpointing fast path works unchanged.
    """

    def __init__(self, api_key: str | SecretStr | None = None) -> None:
        super().__init__(api_key)
        self._segments: list[str] = []
        self._empty_answer_at = 0.0
        # ``(words, language)`` of the longest final segment of the utterance being put together. Nova reports
        # a language per segment with ``language="multi"``, and a longer segment is the better guess.
        self._segment_language: tuple[int, str] | None = None

    def _build_uri(self, config: AudioInputConfig) -> str:
        extra = dict(config.extra)
        host = str(extra.pop("stt_host", _DG_HOST))
        if config.keyterms:
            extra.pop("keyterm", None)
            extra.pop("keyterms", None)
            extra.pop("keywords", None)

        model = config.model or ""
        if not model or is_flux_model(model) or model.startswith(("scribe", "eleven")):
            model = DEFAULT_NOVA_MODEL
        params: dict[str, Any] = {
            "model": model,
            "encoding": _encoding_param(config),
            "sample_rate": str(config.sample_rate),
            "channels": "1",
            "interim_results": "true",
            "smart_format": "true",
            "punctuate": "true",
            "endpointing": "300",
        }
        if config.language:
            params["language"] = config.language
        for k, v in extra.items():
            if v is not None and not k.startswith("_"):
                params[k] = str(v).lower() if isinstance(v, bool) else str(v)
        pairs: list[tuple[str, str]] = []
        for key, value in params.items():
            if isinstance(value, (list, tuple)):
                pairs.extend((key, str(item)) for item in value)
            else:
                pairs.append((key, str(value)))
        chosen = model
        if config.keyterms:
            if not str(chosen).startswith("nova-3"):
                raise ValueError("Nova-2 does not accept keyterms. Use nova-3.")
            pairs.extend(("keyterm", term) for term in config.keyterms)
        return f"wss://{host}/v1/listen?{urlencode(pairs)}"

    async def connect(self, config: AudioInputConfig) -> None:
        await super().connect(config)
        self._keepalive = asyncio.create_task(self._keepalive_loop())

    async def _keepalive_loop(self) -> None:
        try:
            while not self._stop.is_set():
                await asyncio.sleep(_NOVA_KEEPALIVE_INTERVAL)
                await self._send_json({"type": "KeepAlive"})
        except asyncio.CancelledError:
            raise

    def _take_utterance(self) -> TranscriptEvent:
        utterance = " ".join(self._segments)
        language = self._segment_language[1] if self._segment_language else None
        self._segments, self._segment_language = [], None
        return TranscriptEvent(type="committed", text=utterance, language=language)

    @property
    def last_empty_answer_at(self) -> float | None:
        """Monotonic time of the last commit request Nova finalized with no words, passed on as no commit: a pause
        score fired before it ended a pause that got no commit, and decides no later one."""
        return self._empty_answer_at or None

    async def commit(self) -> None:
        """Force-finalize whatever Deepgram is holding (VAD endpointing path)."""
        await self._flush_audio()
        await self._send_json({"type": "Finalize"})

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        mt = msg.get("type", "")
        if mt == "Results":
            alternatives = (msg.get("channel") or {}).get("alternatives") or [{}]
            text = (alternatives[0].get("transcript") or "").strip()
            is_final = bool(msg.get("is_final"))
            speech_final = bool(msg.get("speech_final"))
            if not is_final:
                if text:
                    partial = " ".join((*self._segments, text)) if self._segments else text
                    await self._queue.put(TranscriptEvent(type="partial", text=partial))
                return
            if text:
                self._segments.append(text)
                language = reported_language(alternatives[0].get("languages"))
                words = len(text.split())
                if language and (self._segment_language is None or words > self._segment_language[0]):
                    self._segment_language = (words, language)
            # speech_final only rides on is_final frames; a Finalize response
            # (from_finalize) also arrives as is_final and must flush too.
            if speech_final or msg.get("from_finalize"):
                if self._segments:
                    await self._queue.put(self._take_utterance())
                else:
                    self._queue.after_empty = True
                    if msg.get("from_finalize"):
                        self._empty_answer_at = time.monotonic()
            return
        if mt == "UtteranceEnd":
            # Only reachable when the caller opted into utterance_end_ms.
            if self._segments:
                await self._queue.put(self._take_utterance())
            return
        if mt == "Metadata":
            logger.info("dg_nova_session_started", request_id=msg.get("request_id"))
            return
        if mt == "Error":
            err = msg.get("description") or msg.get("message") or "Unknown Nova error"
            logger.error("dg_nova_error", error=err)
            await self._queue.put(TranscriptEvent(type="error", text=f"STT error: {err}"))


def is_flux_model(model: str | None) -> bool:
    return bool(model) and model.strip().lower().startswith("flux")


def effective_stt_model(provider_instance: SpeechToText, requested: str | None) -> str | None:
    """Model id actually sent to the provider (foreign leftovers swapped out)."""
    from .munsit import MunsitStreamSTT
    from .munsit import effective_stt_model as munsit_effective_stt_model

    if getattr(provider_instance, "provider_id", None) == "openai":
        from .openai import effective_stt_model as openai_effective_stt_model

        return openai_effective_stt_model(requested)

    if isinstance(provider_instance, DeepgramFluxSTT):
        return requested if is_flux_model(requested) else DEFAULT_FLUX_MODEL
    if isinstance(provider_instance, DeepgramNovaSTT):
        m = requested or ""
        if not m or is_flux_model(m) or is_openai_stt_model(m) or m.startswith(("scribe", "eleven", "munsit")):
            return DEFAULT_NOVA_MODEL
        return requested
    if isinstance(provider_instance, MunsitStreamSTT):
        return munsit_effective_stt_model(requested)
    # ElevenLabs (and any non-Deepgram STT): never pass flux/nova/munsit ids
    # through — e.g. unknown-provider fallback keeps the merged model string
    # otherwise.
    m = (requested or "").strip().lower()
    if not m or is_flux_model(m) or is_openai_stt_model(m) or m.startswith(("nova", "munsit")):
        return None
    return requested


def stt_provider_id(provider_instance: SpeechToText) -> str:
    """Config-style provider id for the running STT instance.

    Matches playground / ``voice_config`` values (``elevenlabs``,
    ``deepgram-flux``, ``deepgram-nova``, ``munsit``) — not the Python class
    name.
    """
    from .munsit import MunsitStreamSTT

    if getattr(provider_instance, "provider_id", None) == "openai":
        return "openai"

    if isinstance(provider_instance, DeepgramFluxSTT):
        return "deepgram-flux"
    if isinstance(provider_instance, DeepgramNovaSTT):
        return "deepgram-nova"
    if isinstance(provider_instance, MunsitStreamSTT):
        return "munsit"
    return "elevenlabs"


def resolve_stt(
    provider: str | None = None,
    *,
    model: str | None = None,
    api_key: str | SecretStr | None = None,
) -> SpeechToText:
    """STT factory for the voice server.

    ``provider`` is ``"openai"`` / ``"elevenlabs"`` / ``"deepgram"`` / ``"munsit"`` (alias
    ``"faseeh"``; case-insensitive; also accepts UI labels like
    ``"deepgram-flux"`` / ``"deepgram-nova"``). When ``None``, inferred from
    the model id: OpenAI transcription ids → OpenAI,
    ``flux-*`` / ``nova-*`` → Deepgram, ``munsit*`` → Munsit,
    anything else (including ``scribe_*``) → ElevenLabs.

    Bare ``"deepgram"`` defaults to Flux (voice-agent native EOU). Only an
    explicit ``nova`` in the provider label or a ``nova-*`` model selects Nova
    — a leftover ``scribe_*`` env model must not silently route to Nova.
    """
    p = (provider or "").strip().lower()
    m = (model or "").strip().lower()

    if not p:
        if m.startswith(("flux", "nova")):
            p = "deepgram"
        elif m.startswith("munsit"):
            p = "munsit"
        elif is_openai_stt_model(m):
            p = "openai"
        else:
            p = "elevenlabs"
    if p == "openai":
        from .openai import OpenAIRealtimeSTT

        return OpenAIRealtimeSTT(api_key=api_key)
    if p in ("elevenlabs", "el", "11labs"):
        from .elevenlabs import ElevenLabsRealtimeSTT

        return ElevenLabsRealtimeSTT(api_key=api_key)
    if p in ("munsit", "faseeh"):
        from .munsit import MunsitStreamSTT

        return MunsitStreamSTT(api_key=api_key)
    if p.startswith("deepgram") or p == "dg":
        # UI labels win. Bare "deepgram"/"dg" → Flux unless model is clearly nova-*.
        if "nova" in p:
            return DeepgramNovaSTT(api_key=api_key)
        if "flux" in p:
            return DeepgramFluxSTT(api_key=api_key)
        if m.startswith("nova"):
            return DeepgramNovaSTT(api_key=api_key)
        return DeepgramFluxSTT(api_key=api_key)
    raise ValueError(f"Unknown STT provider: {provider!r}")
