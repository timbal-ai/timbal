"""ElevenLabs realtime STT + streaming TTS for :class:`~timbal.voice.VoiceSession`.

Uses the official WebSocket APIs:

* ``wss://api.elevenlabs.io/v1/speech-to-text/realtime`` — Scribe realtime
  (``scribe_v3_live`` by default; ``scribe_v2_realtime`` is still served)
* ``wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input`` — TTS stream
* ``wss://api.elevenlabs.io/v1/text-to-dialogue/multi-stream-input`` — v4 TTS

Requires ``websockets`` (``pip install timbal[server]``) and ``ELEVENLABS_API_KEY``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote, urlencode

import structlog
from pydantic import SecretStr
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from ._tasks import cancel_and_reap, close_ws_receiver
from .config import SCRIBE_REALTIME_KEYTERM_MAX_CHARS, SCRIBE_REALTIME_KEYTERMS_MAX
from .providers import (
    AudioInputConfig,
    AudioOutputConfig,
    SpeakerSegment,
    SpeechToText,
    TextToSpeech,
    TranscriptEvent,
    TTSStream,
    _TranscriptQueue,
    reported_language,
)

logger = structlog.get_logger("timbal.voice.elevenlabs")

STT_FLUSH_INTERVAL = 0.1

# ElevenLabs stream-input closes with 1008 if no new *text* is sent for `inactivity_timeout`
# seconds while the socket is open (default 20). Long single-chunk playback can exceed that.
_DEFAULT_TTS_INACTIVITY_TIMEOUT = 180
# Space pings reset stream-input inactivity; too frequent can inject extra “text” mid-receive.
_TTS_KEEPALIVE_INTERVAL_SEC = 55.0
# Dialogue contexts expire after 20 seconds without a client message.
_DIALOGUE_KEEPALIVE_INTERVAL_SEC = 10.0
# The dialogue endpoint has no ``auto_mode``: fed text waits for more text unless
# flushed. A feed ending here is a finished clause, so it is flushed to stand in.
_DIALOGUE_FLUSH_END_CHARS = frozenset(".!?;:\n…。！？؟؛")

STT_FATAL_MESSAGE_TYPES = frozenset(
    {
        "auth_error",
        # "Session closed: only 0.00s of uncommitted audio": a manual commit
        # sent within 0.3s of audio after another commit. Scribe closes the
        # socket on it.
        "commit_throttled",
        # A rejected query: an unknown model, ``commit_strategy=turn_prediction``
        # or ``diarize`` on a model without it, a keyterm over the limit. The
        # server closes with 1008 right after. Without this entry the session
        # only saw "connection closed" and the reason was lost.
        "invalid_request",
        "quota_exceeded",
        "rate_limited",
        "resource_exhausted",
        "session_time_limit_exceeded",
        "unaccepted_terms",
    }
)

_DEFAULT_STT_MODEL = "scribe_v3_live"
# Scribe needs 0.3s of uncommitted audio. The margin covers the time its own
# commit takes to reach us.
_MIN_COMMIT_GAP_SECS = 0.4
# Commit when Scribe v3 Live's turn probability reaches this, ahead of its VAD
# silence. Measured in benchmarks/voice (README, "Scribe v3 Live scores the
# turn"): 0.75 cut a caller off mid-speech in 2 of 32 clip runs, 0.6 in 7.
DEFAULT_TURN_COMMIT_THRESHOLD = 0.75
_UNSET: Any = object()
_DEFAULT_TTS_MODEL = "eleven_v4_turbo"
_DIALOGUE_MODEL_PREFIXES = ("eleven_v4", "eleven_v3")


def _fit_scribe_keyterms(keyterms: list[str]) -> list[str]:
    """The terms realtime Scribe will take, in order.

    One term too many, or one too long, fails the whole connection and the
    call with it. An agent that declared its vocabulary for Deepgram Flux (100
    phrases, any length) lands here when ``DEEPGRAM_API_KEY`` is unset, so the
    surplus is dropped and logged. An agent that names ``elevenlabs`` itself
    is refused earlier, when its config is built.
    """
    fitting = [term for term in keyterms if len(term) <= SCRIBE_REALTIME_KEYTERM_MAX_CHARS]
    kept = fitting[:SCRIBE_REALTIME_KEYTERMS_MAX]
    if len(kept) != len(keyterms):
        logger.warning(
            "el_stt_keyterms_trimmed",
            sent=len(kept),
            dropped_too_long=len(keyterms) - len(fitting),
            dropped_over_limit=len(fitting) - len(kept),
        )
    return kept


def _speaker_segments(words: Any) -> list[SpeakerSegment]:
    """Group a diarized word list into one segment per run of the same speaker."""
    segments: list[SpeakerSegment] = []
    if not isinstance(words, list):
        return segments
    for word in words:
        if not isinstance(word, dict):
            continue
        text = word.get("text")
        if not isinstance(text, str) or not text:
            continue
        speaker = word.get("speaker_id")
        speaker = speaker if isinstance(speaker, str) and speaker else None
        spacing = word.get("type") == "spacing"
        last = segments[-1] if segments else None
        # Spacing joins whichever run is open and never opens one: the gap
        # between two speakers is labelled with either of them.
        if last is not None and (spacing or speaker == last.speaker_id):
            last.text += text
            if not spacing and isinstance(word.get("end"), (int, float)):
                last.end = float(word["end"])
            continue
        if spacing:
            continue
        start, end = word.get("start"), word.get("end")
        segments.append(
            SpeakerSegment(
                speaker_id=speaker,
                text=text,
                start=float(start) if isinstance(start, (int, float)) else None,
                end=float(end) if isinstance(end, (int, float)) else None,
            )
        )
    for segment in segments:
        segment.text = segment.text.strip()
    return [segment for segment in segments if segment.text]


def _resolve_api_key(explicit: str | SecretStr | None) -> str:
    if isinstance(explicit, SecretStr):
        return explicit.get_secret_value()
    if explicit:
        return explicit
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise ValueError("Set ELEVENLABS_API_KEY or pass api_key to the provider.")
    return key


def _stt_audio_format(config: AudioInputConfig) -> str:
    """Map sample rate to ElevenLabs ``audio_format`` query value."""
    sr = config.sample_rate
    mapping = {
        8000: "pcm_8000",
        16000: "pcm_16000",
        22050: "pcm_22050",
        24000: "pcm_24000",
        44100: "pcm_44100",
        48000: "pcm_48000",
    }
    if sr in mapping:
        return mapping[sr]
    return config.extra.get("audio_format") or "pcm_16000"


def _tts_output_format(config: AudioOutputConfig) -> str:
    sr = config.sample_rate
    mapping = {
        8000: "pcm_8000",
        16000: "pcm_16000",
        22050: "pcm_22050",
        24000: "pcm_24000",
        44100: "pcm_44100",
    }
    if config.extra.get("output_format"):
        return str(config.extra["output_format"])
    if sr in mapping:
        return mapping[sr]
    return "pcm_16000"


def effective_tts_model(config: AudioOutputConfig) -> str:
    """Model id actually sent to ElevenLabs (foreign leftovers swapped out).

    The mirror of the Munsit/Fish guards. ``tts_model`` is server-wide while
    ``tts_provider`` is per-session and client-settable, so a session that
    selects another provider's model — or falls back here after an unknown
    provider — must not put ``faseeh-v1-preview`` in the stream-input query
    string. ElevenLabs rejects the handshake, which reads as "TTS is broken"
    rather than "the model id belongs to a different provider".
    """
    m = (config.model or "").strip()
    if m.startswith("eleven"):
        return m
    return _DEFAULT_TTS_MODEL


class ElevenLabsRealtimeSTT(SpeechToText):
    """ElevenLabs Scribe realtime WebSocket (VAD commits by default).

    ``scribe_v3_live`` unless ``AudioInputConfig.model`` names another Scribe
    model (``scribe_v2_realtime``). Provider knobs ride in ``extra`` and go on
    the query string as given:

    * ``commit_strategy``: ``"vad"`` (the default here), ``"manual"``, or
      ``"turn_prediction"`` (v3 Live only). The server's own default is
      ``manual``, which never commits by itself, so one is always sent.
    * ``diarize=True`` (v3 Live only): each commit is followed by a
      ``diarized`` :class:`TranscriptEvent` carrying ``speakers``.
    * ``secondary_languages``, ``include_timestamps``, ``no_verbatim``, ...

    v3 Live partials carry the provider's end-of-turn probability, passed on
    as ``TranscriptEvent.confidence``. Under ``vad`` the adapter also commits
    when that score reaches ``turn_commit_threshold`` (0.75 by default, ``None``
    or 0 for off), without waiting out the silence. Realtime Scribe takes at
    most 50 ``keyterms`` of 20 characters each. The surplus is dropped with a
    warning.
    """

    def __init__(self, api_key: str | SecretStr | None = None) -> None:
        self._api_key_explicit = api_key
        self._api_key: str | None = None
        self._ws: Any = None
        self._buf = bytearray()
        self._buf_lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._flusher: asyncio.Task[None] | None = None
        self._receiver: asyncio.Task[None] | None = None
        self._queue = _TranscriptQueue()
        self._input_config: AudioInputConfig | None = None
        # Text of a ``committed_transcript`` whose timestamped twin has not
        # arrived yet. See ``_receive_loop``.
        self._untimed_commit: str | None = None
        # Text of a timestamped commit passed on before its plain twin. Same reason, other order.
        self._timed_commit: str | None = None
        # ``turn_commit_threshold``: see ``_maybe_commit_on_turn_probability``.
        self._turn_commit_threshold: float | None = None
        self._turn_commit_partials = 1
        self._turn_commit_hits = 0
        self._turn_commit_text = ""
        self._turn_commit_sent = False
        self._last_commit_words: list[str] | None = None
        self._commit_requested_at = 0.0
        self._empty_answer_at = 0.0
        self._skipped_commit_at = 0.0  # a request of the session's sent as no commit: nothing answers it
        self._committed_at = 0.0
        self._partial_text, self._partial_text_since = "", 0.0
        self._silence_ceiling = 1.5

    async def connect(self, config: AudioInputConfig) -> None:
        self._api_key = _resolve_api_key(self._api_key_explicit)
        self._input_config = config
        extra = dict(config.extra)
        host = str(extra.pop("stt_host", "api.elevenlabs.io"))
        commit_strategy = str(extra.pop("commit_strategy", "vad"))
        model = config.model or _DEFAULT_STT_MODEL
        # Ours, not Scribe's: never sent on the wire. Unset means the default,
        # which is on for Scribe v3 Live under ``vad`` (v2 sends no score, and
        # a ``manual`` caller asked to own every commit). ``None`` or 0 is off.
        threshold = extra.pop("turn_commit_threshold", _UNSET)
        explicit = threshold is not _UNSET
        if not explicit:
            on_by_default = model.startswith("scribe_v3") and commit_strategy == "vad"
            threshold = DEFAULT_TURN_COMMIT_THRESHOLD if on_by_default else None
        self._turn_commit_threshold = float(threshold) if threshold else None
        self._turn_commit_partials = max(1, int(extra.pop("turn_commit_partials", 1)))
        self._turn_commit_hits, self._turn_commit_text, self._turn_commit_sent = 0, "", False
        # A manual session may rely entirely on this rule. Only defer a replay if Scribe's VAD can also commit.
        self._last_commit_words = [] if commit_strategy == "vad" and self._turn_commit_threshold is not None else None
        self._partial_text, self._partial_text_since = "", 0.0
        self._silence_ceiling = float(extra.get("vad_silence_threshold_secs") or 1.5)
        if self._turn_commit_threshold is not None and commit_strategy == "turn_prediction":
            # Scribe commits by itself at a score of about 0.9. A commit of
            # ours landing next to it finds no uncommitted audio, and Scribe
            # answers ``commit_throttled`` and closes the session. An agent
            # that sets both fails to load (``VoiceConfig``). A caller hello
            # can still switch the strategy, and that must not end the call.
            logger.warning("el_stt_turn_commit_threshold_ignored", reason="commit_strategy is turn_prediction")
            self._turn_commit_threshold = None

        params: dict[str, Any] = {
            "model_id": model,
            "audio_format": extra.pop("audio_format", None) or _stt_audio_format(config),
            "commit_strategy": commit_strategy,
        }
        if config.language:
            params["language_code"] = config.language
        if config.languages and "secondary_languages" not in extra:
            # ``VoiceConfig`` refuses ``stt_languages`` on ElevenLabs, so a list
            # here belongs to a Flux agent that fell back to Scribe for want of
            # ``DEEPGRAM_API_KEY``. Raising would fail every such call. Scribe
            # spells the same hint ``secondary_languages``, primary excluded.
            primary = (config.language or "").split("-")[0].lower()
            others = list(dict.fromkeys(tag.split("-")[0].lower() for tag in config.languages))
            secondary = [tag for tag in others if tag and tag != primary]
            if secondary:
                params["secondary_languages"] = secondary
        if config.keyterms:
            extra.pop("keyterms", None)
            extra.pop("keyterm", None)
            params["keyterms"] = _fit_scribe_keyterms(list(config.keyterms))
        elif isinstance(extra.get("keyterms"), list):
            extra["keyterms"] = _fit_scribe_keyterms([str(term) for term in extra["keyterms"]])
        for k, v in extra.items():
            if v is None or k.startswith("_"):
                continue
            # Booleans go on the wire as ``true`` / ``false``, not ``True``.
            params[k] = str(v).lower() if isinstance(v, bool) else v

        # ``doseq``: list-valued knobs (``keyterms``, ``secondary_languages``)
        # become repeated parameters — ``keyterms=Acme&keyterms=Timbal`` — which
        # is the only spelling Scribe accepts. Without it a list is stringified
        # into one bogus term (``keyterms=%5B%27Acme%27...``).
        query = urlencode(params, doseq=True)
        uri = f"wss://{host}/v1/speech-to-text/realtime?{query}"
        self._ws = await ws_connect(
            uri,
            additional_headers={"xi-api-key": self._api_key},
        )
        self._stop.clear()
        self._flusher = asyncio.create_task(self._periodic_flush())
        self._receiver = asyncio.create_task(self._receive_loop())

    async def push_audio(self, chunk: bytes) -> None:
        if chunk:
            async with self._buf_lock:
                self._buf.extend(chunk)

    async def commit(self) -> None:
        """Force-commit the current STT buffer (manual commit strategy)."""
        await self._flush_audio(commit=True)

    @property
    def last_commit_requested_at(self) -> float | None:
        """Monotonic time of the last commit asked of Scribe (the session's or the turn-probability rule's), if any.

        The committed text that answers it covers the audio sent up to then: speech after it is not in that text.
        """
        if not self._commit_requested_at or self._empty_answer_at >= self._commit_requested_at:
            return None  # none, or one Scribe answered with nothing: the next commit is its own
        return self._commit_requested_at

    @property
    def last_empty_answer_at(self) -> float | None:
        """Monotonic time of the last commit request Scribe answered with nothing, passed on as no commit: a pause
        score fired before it ended a pause that got no commit, and decides no later one."""
        return max(self._empty_answer_at, self._skipped_commit_at) or None

    def _commit_too_soon(self, now: float) -> bool:
        """A commit now would follow the previous one too closely.

        Scribe wants 0.3s of uncommitted audio before a commit. With less it
        answers ``commit_throttled`` and closes the session, which ends the
        call. The previous one is ours (the session's endpointer and the
        probability rule can ask for the same one) or Scribe's own, just
        reported.
        """
        gap = 1.0 if self._turn_commit_threshold is not None else _MIN_COMMIT_GAP_SECS
        return now - max(self._commit_requested_at, self._committed_at) < gap

    async def _flush_audio(self, commit: bool = False) -> None:
        if self._ws is None:
            return
        async with self._buf_lock:
            raw = bytes(self._buf)
            self._buf.clear()
        if commit:
            now = time.monotonic()
            if self._commit_too_soon(now):
                logger.info("el_stt_commit_skipped", reason="too close to the previous commit")
                commit = False
                if self._commit_requested_at <= max(self._committed_at, self._empty_answer_at):
                    # No earlier request is still waiting for the words of this pause: nothing answers this one.
                    self._skipped_commit_at = now
            else:
                self._commit_requested_at = now
        if not raw and not commit:
            return
        msg: dict[str, Any] = {
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(raw).decode("ascii") if raw else "",
            "commit": commit,
            "sample_rate": self._input_config.sample_rate if self._input_config else 16_000,
        }
        try:
            await self._ws.send(json.dumps(msg))
        except ConnectionClosed:
            # Dead socket: drop the audio. Acceptable only because the receive
            # loop's sentinel is already tearing the session down — and required,
            # because this path is called from the periodic flusher and from
            # commit() (VAD endpointing), neither of which may raise.
            pass

    async def _periodic_flush(self) -> None:
        try:
            while not self._stop.is_set():
                await asyncio.sleep(STT_FLUSH_INTERVAL)
                await self._flush_audio(commit=False)
        except asyncio.CancelledError:
            raise

    async def _maybe_commit_on_turn_probability(self, text: str, probability: float) -> None:
        """Force the commit once Scribe's own end-of-turn score is high enough.

        ``turn_prediction`` commits at a fixed score of about 0.9, which a
        short answer ("No.", "Okay.") takes two to three seconds of silence to
        reach. ``turn_commit_threshold`` (``stt_extra``, 0.75 on v3 Live)
        commits at a lower score, and ``turn_commit_partials`` asks for that
        many consecutive partials at or above it with the same words, so one
        spike at a sentence boundary mid-speech does not cut the caller off.
        Scribe's commit and the silence ceiling still apply after it.
        """
        threshold = self._turn_commit_threshold
        if threshold is None:
            return
        now = time.monotonic()
        if text != self._partial_text:
            self._partial_text, self._partial_text_since = text, now
        if self._turn_commit_sent or self._commit_too_soon(now):
            return
        if now - self._partial_text_since > self._silence_ceiling - 0.5:
            # The words have not changed for almost the silence ceiling, so
            # Scribe's own VAD commit is due. Leave it alone: two commits
            # within 0.3s of audio close the session (``commit_throttled``).
            return
        if probability < threshold:
            self._turn_commit_hits, self._turn_commit_text = 0, ""
            return
        if text != self._turn_commit_text:
            self._turn_commit_hits, self._turn_commit_text = 0, text
        self._turn_commit_hits += 1
        if self._turn_commit_hits < self._turn_commit_partials:
            return
        # A partial can replay just the tail of the previous commit. After "Eso es todo. Adiós.",
        # a high-scoring "Adiós." committed the caller's next sentence at "Espera." Require a second
        # hit on a proper suffix. A whole answer repeated ("Yes." twice) still qualifies immediately.
        if self._turn_commit_hits == 1 and self._last_commit_words:
            words = re.findall(r"\w+", text.casefold())
            if 0 < len(words) < len(self._last_commit_words) and words == self._last_commit_words[-len(words) :]:
                return
        self._turn_commit_sent = True
        logger.info("el_stt_turn_commit", turn_probability=probability, threshold=threshold, text_preview=text[:80])
        await self._flush_audio(commit=True)

    def _turn_committed(self) -> None:
        """Scribe committed: the next words start a new utterance for the probability rule."""
        self._committed_at = time.monotonic()
        self._turn_commit_hits, self._turn_commit_text, self._turn_commit_sent = 0, "", False
        # A caller who says the same words again ("Yes." after "Yes.") is new
        # speech: their stable time starts now, not at the last utterance.
        self._partial_text, self._partial_text_since = "", 0.0

    def _remember_commit(self, text: str) -> None:
        """Only remember words delivered to the session. Empty replies and timestamp twins add no words."""
        if self._last_commit_words is not None:
            self._last_commit_words = re.findall(r"\w+", text.casefold())

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw_msg in self._ws:
                msg = json.loads(raw_msg)
                mt = msg.get("message_type", "")

                # A probability-triggered request logs a partial. Trace a later
                # revision without recording either transcript a second time.
                if self._partial_text and mt in ("committed_transcript", "committed_transcript_with_timestamps"):
                    final = (msg.get("text") or "").strip()
                    if final and final != self._partial_text.strip():
                        logger.info("el_stt_final_differs_from_partial", turn_commit_sent=self._turn_commit_sent)

                if mt == "session_started":
                    logger.info("el_stt_session_started", session_id=msg.get("session_id"))

                elif mt == "partial_transcript":
                    text = msg.get("text", "")
                    if text:
                        # New speech: a plain commit after it is not the twin of an earlier one.
                        self._timed_commit = None
                        # Scribe v3 Live scores every partial. v2 sends no score.
                        probability = msg.get("turn_probability")
                        await self._queue.put(
                            TranscriptEvent(
                                type="partial",
                                text=text,
                                confidence=float(probability) if isinstance(probability, (int, float)) else None,
                            )
                        )
                        if isinstance(probability, (int, float)):
                            await self._maybe_commit_on_turn_probability(text, float(probability))

                elif mt == "committed_transcript":
                    text = (msg.get("text") or "").strip()
                    already_committed, self._timed_commit = self._timed_commit, None
                    is_twin = bool(text) and text == already_committed
                    self._untimed_commit = None if is_twin else (text or None)
                    self._turn_committed()
                    if not text:
                        self._queue.after_empty = True
                        self._empty_answer_at = time.monotonic()  # nothing to pass on, but a request is answered
                    if text and not is_twin:
                        self._remember_commit(text)
                        await self._queue.put(TranscriptEvent(type="committed", text=text))

                elif mt == "committed_transcript_with_timestamps":
                    # With ``include_timestamps`` the server sends the plain
                    # commit first and this one right after, same words.
                    # Passing both on committed every utterance twice. With
                    # ``include_language_detection`` alone the order is the
                    # other one (measured on scribe_v2_realtime): this message
                    # first, with ``language_code``, then the plain commit.
                    text = (msg.get("text") or "").strip()
                    language = reported_language(msg.get("language_code"))
                    already_committed, self._untimed_commit = self._untimed_commit, None
                    self._turn_committed()
                    if not text:
                        self._queue.after_empty = True
                    elif text != already_committed:
                        self._timed_commit = text
                        self._remember_commit(text)
                        await self._queue.put(TranscriptEvent(type="committed", text=text, language=language))
                    elif text and language:
                        # Both options on: the language is named after the commit went out.
                        await self._queue.put(TranscriptEvent(type="language", text=text, language=language))

                elif mt == "diarized_transcript":
                    # Follows the commit it labels (``diarize=true``, v3 Live).
                    # Its own event type, so it never reads as a second commit.
                    text = (msg.get("text") or "").strip()
                    speakers = _speaker_segments(msg.get("words"))
                    if text and speakers:
                        await self._queue.put(TranscriptEvent(type="diarized", text=text, speakers=speakers))

                elif mt == "warning":
                    logger.warning("el_stt_warning", warning=msg.get("warning"))

                elif mt == "error":
                    err = msg.get("error", "Unknown STT error")
                    logger.error("el_stt_error", error=err)
                    await self._queue.put(TranscriptEvent(type="error", text=f"STT error: {err}"))
                    break

                elif mt in STT_FATAL_MESSAGE_TYPES:
                    err = msg.get("error", mt)
                    logger.error("el_stt_fatal", error=err, type=mt)
                    await self._queue.put(TranscriptEvent(type="error", text=f"STT fatal ({mt}): {err}"))
                    break
        except ConnectionClosed as e:
            if self._stop.is_set():
                # Requested teardown; an error event here races session close and
                # can surface a spurious SessionError on a normal hangup.
                logger.debug("el_stt_ws_closed", error=str(e))
            else:
                logger.warning("el_stt_ws_closed_unrequested", error=str(e))
                await self._queue.put(TranscriptEvent(type="error", text=f"STT connection closed: {e}"))
        except Exception as e:
            logger.error("el_stt_receive_error", error=str(e), exc_info=True)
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
            if item.text:
                yield item

    async def close(self) -> None:
        self._stop.set()
        drain = False
        try:
            await cancel_and_reap(self._flusher)
            with contextlib.suppress(Exception):
                await self._flush_audio(commit=False)
            drain = True
        finally:
            self._flusher = None
            ws, self._ws = self._ws, None
            receiver, self._receiver = self._receiver, None
            await close_ws_receiver(ws, receiver, drain=drain)


# Voice settings, read from ``tts_extra``. They never go on the WebSocket query
# string, which ElevenLabs ignores for them. Flash, Turbo and Multilingual take
# each of the five that is set as ``voice_settings`` on each context's first
# text message. The dialogue models (Eleven v3, v4) take only ``stability`` and
# ``similarity_boost``, on each context's voice registration. ``style``,
# ``speed`` and ``use_speaker_boost`` are not sent there, and ``connect`` logs
# ``el_tts_voice_settings_dropped`` once; ``VoiceConfig.tts_tempo`` sets the
# speed on any model.
_VOICE_SETTING_KEYS = ("stability", "similarity_boost", "style", "speed", "use_speaker_boost")
_DIALOGUE_VOICE_SETTING_KEYS = ("stability", "similarity_boost")


class ElevenLabsStreamTTS(TextToSpeech):
    """ElevenLabs TTS via the **multi-context** WebSocket.

    Keeps ONE persistent WS connection across ``synthesize`` calls.  Each call
    creates an independent *context* — ElevenLabs returns per-context audio and
    ``is_final`` markers, which eliminates the "second segment silence" bug that
    occurred with one-connection-per-segment.

    Flash/Turbo/v2 use ``/v1/text-to-speech/{voice_id}/multi-stream-input``.
    Eleven v4 models use ``/v1/text-to-dialogue/multi-stream-input`` with
    voice registration and dialogue inputs for each context.
    """

    provider_id = "elevenlabs"

    def __init__(self, api_key: str | SecretStr | None = None) -> None:
        self._api_key_explicit = api_key
        self._api_key: str | None = None
        self._out: AudioOutputConfig | None = None
        # Persistent multi-context WS state
        self._ws: Any = None
        self._ws_open: bool = False
        self._reader_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._audio_queues: dict[str, asyncio.Queue[dict | None]] = {}
        # Contexts still accepting input; closed contexts may continue to
        # receive their final audio through _audio_queues.
        self._active_contexts: set[str] = set()
        self._ctx_counter: int = 0
        self._last_ws_error: str | None = None
        self._ws_lock = asyncio.Lock()
        self._preconnect_task: asyncio.Task[None] | None = None
        self._dialogue = False
        self._dialogue_contexts: set[str] = set()
        self._settings_sent: set[str] = set()
        # Registration, keep-alive, and close must be ordered: messaging a
        # closing dialogue context can make the server close the whole socket.
        self._context_send_lock = asyncio.Lock()

    def performs_audio_tags(self, config: AudioOutputConfig) -> bool:
        """The dialogue models perform ``[laughs]``; Flash and Multilingual read it aloud.

        Measured: ``benchmarks/voice/tts_audio_tags.py``.
        """
        return effective_tts_model(config).startswith(_DIALOGUE_MODEL_PREFIXES)

    async def connect(self, config: AudioOutputConfig) -> None:
        self._api_key = _resolve_api_key(self._api_key_explicit)
        if not config.voice:
            raise ValueError("AudioOutputConfig.voice (ElevenLabs voice_id) is required.")
        # A distinct config per connection lets a pending handshake detect close and
        # reconnect even when the caller reuses the same AudioOutputConfig.
        self._out = config.model_copy()
        # v4 and v3 are served only by the text-to-dialogue socket: the
        # per-voice multi-stream-input endpoint answers them with HTTP 400.
        self._dialogue = effective_tts_model(config).startswith(_DIALOGUE_MODEL_PREFIXES)
        if self._dialogue:
            dropped = [
                key
                for key in _VOICE_SETTING_KEYS
                if key not in _DIALOGUE_VOICE_SETTING_KEYS and config.extra.get(key) is not None
            ]
            if dropped:
                logger.warning(
                    "el_tts_voice_settings_dropped",
                    model=effective_tts_model(config),
                    dropped=dropped,
                    reason="the dialogue models take only stability and similarity_boost",
                    **({"speed": "set VoiceConfig.tts_tempo instead"} if "speed" in dropped else {}),
                )
        # Pre-open the multi-context WS in the background so the first
        # synthesize of the session doesn't pay the TCP+TLS+WS handshake
        # (~0.5-1s of the first reply's audio latency). Failures are logged
        # and ignored — the first synthesize retries via _ensure_ws anyway.
        self._preconnect_task = asyncio.create_task(self._preconnect())

    async def _preconnect(self) -> None:
        try:
            await self._ensure_ws()
        except Exception as e:
            logger.debug("el_tts_preconnect_failed", error=str(e))

    # -- persistent WS lifecycle --------------------------------------------

    async def _ensure_ws(self) -> None:
        """Lazily open the multi-context WS if not already connected.

        Lock-guarded: the connect() pre-warm task and the first synthesize can
        race here — without the lock they would open two sockets and leak one.
        """
        async with self._ws_lock:
            await self._ensure_ws_locked()

    async def _ensure_ws_locked(self) -> None:
        cfg = self._out
        if cfg is None or (self._ws is not None and self._ws_open):
            return
        if self._ws is not None:
            await self._teardown_ws()
            if self._out is not cfg:
                return

        extra = dict(cfg.extra)
        host = str(extra.pop("tts_host", "api.elevenlabs.io"))
        model_id = effective_tts_model(cfg)
        output_format = _tts_output_format(cfg)
        inactivity_timeout = int(extra.pop("inactivity_timeout", _DEFAULT_TTS_INACTIVITY_TIMEOUT))
        inactivity_timeout = max(20, min(inactivity_timeout, 180))
        auto_mode = str(extra.pop("auto_mode", "true")).lower() in ("1", "true", "yes")
        keepalive_interval = float(extra.pop("tts_keepalive_interval", _TTS_KEEPALIVE_INTERVAL_SEC))
        apply_text_normalization = str(extra.pop("apply_text_normalization", "on"))

        params: dict[str, Any] = {
            "model_id": model_id,
            "output_format": output_format,
            "inactivity_timeout": inactivity_timeout,
            "apply_text_normalization": apply_text_normalization,
        }
        if self._dialogue:
            params.pop("inactivity_timeout")
            keepalive_interval = min(keepalive_interval, _DIALOGUE_KEEPALIVE_INTERVAL_SEC)
        elif auto_mode:
            params["auto_mode"] = "true"
        for key in _VOICE_SETTING_KEYS:
            extra.pop(key, None)
        for k, v in extra.items():
            if v is not None and not str(k).startswith("_"):
                params[k] = v

        path = f"/v1/text-to-speech/{quote(cfg.voice, safe='')}/multi-stream-input"
        if self._dialogue:
            path = "/v1/text-to-dialogue/multi-stream-input"
        uri = f"wss://{host}{path}?{urlencode(params)}"

        logger.debug("el_tts_ws_connecting", uri=uri[:160])
        ws = await ws_connect(
            uri,
            additional_headers={"xi-api-key": self._api_key},
        )
        if self._out is not cfg:
            with contextlib.suppress(Exception):
                await ws.close()
            return
        self._ws = ws
        self._ws_open = True
        self._last_ws_error = None
        self._stop.clear()
        self._reader_task = asyncio.create_task(self._read_loop())
        self._keepalive_task = asyncio.create_task(
            self._keepalive_loop(max(5.0, keepalive_interval)),
        )
        logger.debug("el_tts_ws_connected")

    async def _teardown_ws(self) -> None:
        self._stop.set()
        self._ws_open = False
        try:
            await cancel_and_reap(self._keepalive_task, self._reader_task)
        finally:
            self._keepalive_task = self._reader_task = None
            for q in list(self._audio_queues.values()):
                with contextlib.suppress(Exception):
                    q.put_nowait(None)
            self._audio_queues.clear()
            self._active_contexts.clear()
            self._dialogue_contexts.clear()
            self._settings_sent.clear()
            ws, self._ws = self._ws, None
            if ws is not None:
                with contextlib.suppress(Exception):
                    await ws.close()

    async def _send_text(self, context_id: str, text: str, *, flush: bool = False) -> None:
        async with self._context_send_lock:
            # An in-flight feed/end may acquire this lock after abort/close.
            # Absence from the registered set must not reopen a closed context.
            if context_id not in self._active_contexts:
                return
            ws, cfg = self._ws, self._out
            if ws is None or cfg is None:
                return
            msg: dict[str, Any] = {"context_id": context_id}
            if self._dialogue:
                if context_id not in self._dialogue_contexts:
                    init: dict[str, Any] = {"context_id": context_id, "voices": [cfg.voice]}
                    settings = {
                        key: cfg.extra[key] for key in _DIALOGUE_VOICE_SETTING_KEYS if cfg.extra.get(key) is not None
                    }
                    if settings:
                        init["voice_settings"] = settings
                    await ws.send(json.dumps(init))
                    if self._ws is not ws or self._out is not cfg:
                        return
                    self._dialogue_contexts.add(context_id)
                    # abort() can invalidate input while registration awaits
                    # the socket; it will close the registration under this lock.
                    if context_id not in self._active_contexts:
                        return
                if text.strip():
                    msg["inputs"] = [{"text": text, "voice_id": cfg.voice}]
            else:
                msg["text"] = text
                if context_id not in self._settings_sent:
                    settings = {key: cfg.extra[key] for key in _VOICE_SETTING_KEYS if cfg.extra.get(key) is not None}
                    if settings:
                        msg["voice_settings"] = settings
                    self._settings_sent.add(context_id)
            if flush:
                msg["flush"] = True
            await ws.send(json.dumps(msg))

    async def _close_context(self, context_id: str) -> None:
        async with self._context_send_lock:
            self._active_contexts.discard(context_id)
            self._settings_sent.discard(context_id)
            if self._dialogue:
                if context_id not in self._dialogue_contexts:
                    return
                self._dialogue_contexts.discard(context_id)
            if self._ws is not None and self._ws_open:
                await self._ws.send(json.dumps({"context_id": context_id, "close_context": True}))

    async def _send_keepalive(self) -> None:
        async with self._context_send_lock:
            if self._ws is None or not self._ws_open:
                return
            if self._dialogue:
                for context_id in self._dialogue_contexts:
                    await self._ws.send(json.dumps({"context_id": context_id, "keep_alive": True}))
            else:
                await self._ws.send(json.dumps({"context_id": "_ka", "text": ""}))

    # -- background tasks ---------------------------------------------------

    async def _read_loop(self) -> None:
        """Dispatch incoming WS messages to per-context queues."""
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                if msg.get("error"):
                    # Dialogue protocol errors close the whole connection and
                    # may carry no context id. Wake every waiting consumer.
                    raise RuntimeError(f"ElevenLabs TTS error: {msg['error']}")
                ctx = msg.get("contextId") or msg.get("context_id")
                if ctx and ctx in self._audio_queues:
                    await self._audio_queues[ctx].put(msg)
        except ConnectionClosed as e:
            self._last_ws_error = str(e)
            logger.warning("el_tts_ws_closed", error=str(e))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._last_ws_error = str(e)
            logger.error("el_tts_reader_error", error=str(e), exc_info=True)
        finally:
            self._ws_open = False
            for q in list(self._audio_queues.values()):
                with contextlib.suppress(Exception):
                    q.put_nowait(None)

    async def _keepalive_loop(self, interval: float) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
                return
            except TimeoutError:
                pass
            try:
                await self._send_keepalive()
            except Exception:
                return

    # -- public interface ---------------------------------------------------

    def open_stream(self) -> _ElevenLabsTTSStream:
        """One streaming *context* per agent reply.

        Feeding every flush into a single context keeps prosody continuous —
        one context per segment gives each fragment independent "final
        sentence" intonation and an audible seam (the "choppy" feel).
        """
        return _ElevenLabsTTSStream(self)

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not self._api_key or not self._out:
            raise RuntimeError("Call connect() before synthesize().")
        stripped = text.strip()
        if not stripped:
            return

        cfg = self._out
        await self._ensure_ws()
        if self._out is not cfg:
            return
        self._ctx_counter += 1
        ctx_id = f"ctx_{self._ctx_counter}"
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        self._audio_queues[ctx_id] = queue
        self._active_contexts.add(ctx_id)

        chunk_count = 0
        try:
            logger.debug(
                "el_tts_context_send",
                context_id=ctx_id,
                text_chars=len(stripped),
                text_preview=stripped[:120],
            )
            await self._send_text(ctx_id, stripped + " ", flush=True)
            # Close the context right after flush so ElevenLabs finishes
            # generating audio for the buffered text and then sends is_final.
            # Without this, is_final never arrives and synthesize deadlocks.
            await self._close_context(ctx_id)

            while True:
                msg = await queue.get()
                if msg is None:
                    if self._last_ws_error:
                        raise RuntimeError(f"ElevenLabs TTS closed: {self._last_ws_error}")
                    break
                if msg.get("error"):
                    raise RuntimeError(f"ElevenLabs TTS error: {msg.get('error')}")
                if msg.get("audio"):
                    chunk_count += 1
                    yield base64.b64decode(msg["audio"])
                if msg.get("is_final") or msg.get("isFinal"):
                    break
        finally:
            self._audio_queues.pop(ctx_id, None)
            self._active_contexts.discard(ctx_id)
            if self._dialogue:
                with contextlib.suppress(Exception):
                    await self._close_context(ctx_id)
            logger.debug(
                "el_tts_context_done",
                context_id=ctx_id,
                audio_chunks=chunk_count,
            )

    async def close(self) -> None:
        # Invalidate pending connection attempts and sends before the first await.
        self._out = None
        self._active_contexts.clear()
        try:
            await cancel_and_reap(self._preconnect_task)
        finally:
            self._preconnect_task = None
            await self._teardown_ws()


class _ElevenLabsTTSStream(TTSStream):
    """One multi-context WS *context* fed incrementally over an agent reply.

    Text chunks are appended server-side to the same context, so ElevenLabs
    synthesizes them as one continuous utterance (``auto_mode`` generates at
    sentence boundaries). Contrast with ``synthesize``, which opens a fresh
    context per segment and gives each one independent final-sentence prosody.
    """

    def __init__(self, tts: ElevenLabsStreamTTS) -> None:
        self._tts = tts
        self._ctx_id: str | None = None
        # Created eagerly so ``audio()`` can be iterated before the first feed
        # opens the context (the session starts the pump task immediately).
        self._queue: asyncio.Queue[dict | None] = asyncio.Queue()
        self._ended = False
        self._aborted = False
        self._chunks = 0
        self._unflushed = False
        self._flushes_sent = 0
        self._flushes_completed = 0
        self._audio_finished = False
        self._audio_progress = asyncio.Event()

    async def _open_context(self) -> None:
        tts = self._tts
        if not tts._api_key or not tts._out:
            raise RuntimeError("Call connect() before open_stream().")
        cfg = tts._out
        await tts._ensure_ws()
        # The first feed can be interrupted or ended during the handshake.
        if self._ended or self._aborted:
            return
        if tts._out is not cfg:
            await self.abort()
            return
        tts._ctx_counter += 1
        self._ctx_id = f"ctx_{tts._ctx_counter}"
        tts._audio_queues[self._ctx_id] = self._queue
        tts._active_contexts.add(self._ctx_id)
        logger.debug("el_tts_stream_context_opened", context_id=self._ctx_id)

    async def feed(self, text: str) -> None:
        if self._ended or self._aborted or not text.strip():
            return
        if self._ctx_id is None:
            await self._open_context()
        if self._ctx_id is None:
            return
        logger.debug(
            "el_tts_stream_feed",
            context_id=self._ctx_id,
            text_chars=len(text),
            text_preview=text[:120],
        )
        # Without this a reply's first sentence waits for the next one: a model
        # that pauses after "Done." held its first audio for the whole pause.
        # Spaces and tabs only: a segment the session cut at a bare newline (a
        # list item, a paragraph) ends a clause too.
        flush = self._tts._dialogue and text.rstrip(" \t")[-1:] in _DIALOGUE_FLUSH_END_CHARS
        self._unflushed = not flush
        if flush:
            self._flushes_sent += 1
        await self._tts._send_text(self._ctx_id, text, flush=flush)

    async def flush(self) -> bool:
        if self._unflushed and not self._ended and not self._aborted and self._ctx_id is not None:
            self._unflushed = False
            self._flushes_sent += 1
            await self._tts._send_text(self._ctx_id, " ", flush=True)
        return True

    async def drain(self) -> bool:
        if not self._tts._dialogue:
            return False  # legacy endpoint has no per-generation completion marker
        await self.flush()
        target = self._flushes_sent
        while self._flushes_completed < target:
            self._audio_progress.clear()
            if self._audio_finished:
                raise RuntimeError("ElevenLabs audio ended before the flushed segment completed")
            await self._audio_progress.wait()
        return True

    async def end(self) -> None:
        if self._ended or self._aborted:
            return
        self._ended = True
        if self._ctx_id is None:
            # Nothing was ever fed — unblock audio() directly.
            self._queue.put_nowait(None)
            return
        tts = self._tts
        try:
            assert tts._ws is not None
            # close_context flushes any remaining generation and ends audio().
            # Only send an explicit flush when the previous feed left text buffered.
            if self._unflushed:
                self._unflushed = False
                self._flushes_sent += 1
                await tts._send_text(self._ctx_id, " ", flush=True)
            await tts._close_context(self._ctx_id)
        except Exception as e:
            logger.warning("el_tts_stream_end_failed", context_id=self._ctx_id, error=str(e))
            self._queue.put_nowait(None)

    async def abort(self) -> None:
        if self._aborted:
            return
        self._aborted = True
        tts = self._tts
        if self._ctx_id is not None:
            # Unroute first so in-flight audio for this context is dropped.
            tts._audio_queues.pop(self._ctx_id, None)
            tts._active_contexts.discard(self._ctx_id)
            if tts._ws is not None and tts._ws_open:
                with contextlib.suppress(Exception):
                    await tts._close_context(self._ctx_id)
        self._queue.put_nowait(None)

    async def audio(self) -> AsyncIterator[bytes]:
        try:
            while True:
                msg = await self._queue.get()
                if self._aborted:
                    return
                if msg is None:
                    if self._tts._last_ws_error:
                        raise RuntimeError(f"ElevenLabs TTS closed: {self._tts._last_ws_error}")
                    return
                if msg.get("error"):
                    raise RuntimeError(f"ElevenLabs TTS error: {msg.get('error')}")
                if msg.get("audio"):
                    self._chunks += 1
                    yield base64.b64decode(msg["audio"])
                if msg.get("is_final_audio_for_turn"):
                    self._flushes_completed += 1
                    self._audio_progress.set()
                if msg.get("is_final") or msg.get("isFinal"):
                    return
        finally:
            self._audio_finished = True
            self._audio_progress.set()
            if self._ctx_id is not None:
                self._tts._audio_queues.pop(self._ctx_id, None)
                self._tts._active_contexts.discard(self._ctx_id)
            logger.debug(
                "el_tts_stream_context_done",
                context_id=self._ctx_id,
                audio_chunks=self._chunks,
            )
