"""STT/TTS provider interfaces and their cross-provider configuration.

Implement these to plug a new speech provider into
:class:`~timbal.voice.session.VoiceSession`.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from typing import Any, ClassVar, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .events import VoiceUsageEvent

logger = structlog.get_logger(__name__)


class VoiceUsageEmitter:
    """Optional usage capability, without changing audio/transcript iterators.

    Listeners are synchronous, non-blocking callbacks (e.g. ``queue.put_nowait``).
    Persist/price events outside the callback. Listener failures are logged and
    isolated from speech; consumers are responsible for durable delivery.
    Other providers remain compatible and emit nothing until implemented.
    """

    def add_usage_listener(self, listener: Callable[[VoiceUsageEvent], None]) -> None:
        if not hasattr(self, "_usage_listeners"):
            self._usage_listeners: list[Callable[[VoiceUsageEvent], None]] = []
        if listener not in self._usage_listeners:
            self._usage_listeners.append(listener)

    def remove_usage_listener(self, listener: Callable[[VoiceUsageEvent], None]) -> None:
        listeners = getattr(self, "_usage_listeners", [])
        if listener in listeners:
            listeners.remove(listener)

    def _emit_usage(self, event: VoiceUsageEvent) -> None:
        for listener in tuple(getattr(self, "_usage_listeners", ())):
            try:
                listener(event.model_copy(deep=True))
            except Exception:
                logger.exception("voice_usage_listener_failed", usage_id=event.usage_id)


class AudioInputConfig(BaseModel):
    """Cross-provider STT configuration; provider-specific knobs go in ``extra``."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    language: str | None = None
    """Single transcription hint. Reply language is not this field."""
    languages: list[str] = Field(default_factory=list)
    """Expected languages for this connection. Empty means use ``language``."""
    keyterms: list[str] = Field(default_factory=list)
    """Copied per session. Replacing this list must not edit another session."""
    sample_rate: int = 16_000
    encoding: str = "pcm_s16le"
    extra: dict[str, Any] = Field(default_factory=dict)


class AudioOutputConfig(BaseModel):
    """Cross-provider TTS configuration; provider-specific knobs go in ``extra``."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    voice: str | None = None
    sample_rate: int = 16_000
    encoding: str = "pcm_s16le"
    extra: dict[str, Any] = Field(default_factory=dict)


class SpeakerSegment(BaseModel):
    """A run of consecutive words one speaker said, from a diarizing STT provider."""

    speaker_id: str | None = None
    """Provider label (``"speaker_0"``). Stable within one connection, not across calls."""
    text: str
    start: float | None = None
    """Seconds from the start of the connection's audio."""
    end: float | None = None


class TranscriptEvent(BaseModel):
    """Single event from an STT provider."""

    _after_empty: ClassVar[bool] = False

    type: Literal["partial", "committed", "error", "eager", "resumed", "diarized", "language"]
    text: str = ""
    confidence: float | None = None
    """Provider end-of-turn confidence, set on ``eager`` / ``resumed``.

    ``eager`` is a prediction while the caller may still continue (Deepgram
    Flux ``EagerEndOfTurn``). ``resumed`` cancels it. Neither is a commit.
    Speculative generation and during-speech prediction both consume these
    events. ``resumed`` is delivered even when ``text`` is empty.

    Also set on a ``partial`` from a turn-predicting transcriber (ElevenLabs
    Scribe v3 Live ``turn_probability``). It is informational there: the
    provider still decides the commit, and the session does not read it.
    """
    speakers: list[SpeakerSegment] | None = None
    """Who said what, set on ``diarized`` only.

    ``diarized`` repeats the text of the ``committed`` event before it, split
    by speaker (ElevenLabs Scribe v3 Live with ``diarize``). It is never a
    turn: :class:`~timbal.voice.VoiceSession` ignores it. Read it from
    :meth:`SpeechToText.events` in a custom pipeline.
    """
    language: str | None = None
    """The language the provider heard a ``committed`` utterance in, when it says.

    Deepgram Nova-3 with ``language="multi"`` and Flux multilingual report one
    per utterance; ElevenLabs Scribe does with ``include_language_detection``
    in ``stt_extra``. ``None`` everywhere else. It is the provider's guess:
    see :attr:`~timbal.voice.VoiceSession.spoken_language` for when the
    session believes it.

    A ``language`` event carries the same thing for the ``committed`` event
    before it, repeating its text, when the provider names the language only
    after the commit (Scribe with ``include_timestamps`` as well). It is never
    a turn.
    """

    def model_post_init(self, context: Any) -> None:  # noqa: ARG002
        # Local queue ordering only. Bypass field assignment and keep this out of both the provider
        # payload and event equality (Pydantic includes PrivateAttr values in equality).
        if self.type == "committed":
            object.__setattr__(self, "_created_ns", time.perf_counter_ns())


class _TranscriptQueue(asyncio.Queue[TranscriptEvent | None]):
    """Keep empty finals out of events(), but preserve their position for listened line timing."""

    after_empty = False

    def put_nowait(self, item: TranscriptEvent | None) -> None:
        # Mark the next words at enqueue time. A slow reader may still be processing the discarded caption.
        if self.after_empty and item is not None and item.type in ("partial", "committed") and item.text.strip():
            object.__setattr__(item, "_after_empty", True)
            self.after_empty = False
        super().put_nowait(item)


def reported_language(value: Any) -> str | None:
    """What a provider reported as an utterance's language: a tag, or the first of a list. None when it said nothing."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


class SpeechToText(VoiceUsageEmitter, ABC):
    """Abstract STT provider.

    Lifecycle: ``connect`` → push audio / consume ``events`` → ``close``.
    """

    native_eou: bool = False
    """Provider-native end-of-utterance detection.

    ``True`` when committed transcripts are real turn boundaries decided
    server-side (Deepgram Flux ``EndOfTurn``, Munsit ``speech_final`` /
    ``UtteranceEnd``). The voice server then forces the ``provider`` turn
    detector and disables the local VAD endpointing fast path — stacking
    Smart Turn HOLD on top of provider EOU is a second turn policy fighting
    the first, and these providers have no force-commit for the fast path
    to trigger anyway.
    """

    @abstractmethod
    async def connect(self, config: AudioInputConfig) -> None: ...

    @abstractmethod
    async def push_audio(self, chunk: bytes) -> None: ...

    @abstractmethod
    async def commit(self) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[TranscriptEvent]: ...

    @abstractmethod
    async def close(self) -> None: ...

    async def update_keyterms(self, keyterms: list[str]) -> bool:  # noqa: ARG002
        """Replace the connection's vocabulary. False when this provider cannot.

        Deepgram Flux replaces the whole list. An empty list clears it.
        Already committed audio is not retranscribed. The default does nothing.
        """
        return False

    async def update_language(self, language: str | None) -> bool:  # noqa: ARG002
        """Apply ``language`` on an already-open socket.

        ``None`` clears a hint where the provider can. Return True only when
        the live connection was updated. The default does nothing: the next
        :meth:`connect` reads ``AudioInputConfig.language``. Deepgram Flux
        ``flux-general-multi`` is the adapter that updates in place.
        """
        return False


class TTSStream(ABC):
    """One streaming synthesis unit (e.g. an ElevenLabs *context*): text is fed
    incrementally while audio is read concurrently from :meth:`audio`.

    Contract:

    * ``feed`` may be called any number of times (in order).
    * ``end`` signals no more text; ``audio()`` finishes once the provider
      drains the remaining synthesis.
    * ``abort`` (barge-in) stops generation ASAP and unblocks ``audio()``.
    * All methods are idempotent-safe after ``end``/``abort``.
    """

    @abstractmethod
    async def feed(self, text: str) -> None: ...

    async def flush(self) -> bool:
        """Request audio for buffered text without ending the context.

        Return True when supported. False lets the session end/drain this
        context at a tool boundary and open a new one for post-tool text.
        """
        return False

    async def drain(self) -> bool:
        """Wait until all text fed so far has passed through ``audio()``.

        Return True only when a provider completion marker guarantees a clean
        PCM boundary. The audio consumer must run concurrently. False requires
        ending the context before attributing audio to a new text segment.
        """
        return False

    @abstractmethod
    async def end(self) -> None: ...

    @abstractmethod
    async def abort(self) -> None: ...

    @abstractmethod
    def audio(self) -> AsyncIterator[bytes]: ...


class TextToSpeech(VoiceUsageEmitter, ABC):
    """Abstract TTS provider.

    Lifecycle: ``connect`` → ``synthesize`` (repeatable) → ``close``.
    """

    provider_id: str = "unknown"
    """Config-style provider id (``"elevenlabs"``, ``"munsit"``, ...) — matches
    playground / ``voice_config.tts_provider`` values, not the class name."""

    @abstractmethod
    async def connect(self, config: AudioOutputConfig) -> None: ...

    @abstractmethod
    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...

    def open_stream(self) -> TTSStream | None:
        """Optional capability: a per-reply streaming context.

        Providers supporting incremental text input with prosody continuity
        (ElevenLabs multi-context WS) return a fresh :class:`TTSStream` per
        call, so the session feeds every flush into ONE context. Independent
        segments each get "final sentence" intonation and an audible seam
        between them. Default ``None`` → per-segment ``synthesize``.
        """
        return None

    def performs_audio_tags(self, config: AudioOutputConfig) -> bool:  # noqa: ARG002
        """Optional capability: ``[laughs]`` in the text comes out as a laugh.

        ``False`` (default) means the voice would read the mark aloud, so a
        session with ``audio_tags`` set takes it out of the text. Answered for
        the ``config`` of the call: it depends on the model.
        """
        return False

    @abstractmethod
    async def close(self) -> None: ...


def is_gemini_tts_provider(provider: str | None) -> bool:
    """Use the same Gemini aliases for session overrides and the adapter factory."""
    return (provider or "").strip().lower() in ("gemini", "gemini-tts", "google")


def resolve_tts(
    provider: str | None = None,
    *,
    api_key: str | SecretStr | None = None,
) -> TextToSpeech:
    """TTS factory for the voice server — the counterpart of ``resolve_stt``.

    ``provider`` is case-insensitive: ``"elevenlabs"`` (default when empty;
    aliases ``"el"``, ``"11labs"``), ``"munsit"`` (alias ``"faseeh"``), or
    ``"fishaudio"`` (aliases ``"fish"``, ``"fish-audio"``), or ``"deepgram"``
    (alias ``"deepgram-aura"``), ``"gemini"`` (aliases ``"gemini-tts"``,
    ``"google"``), or ``"openai"``. Unknown ids raise
    ``ValueError`` so the caller can log and fall back explicitly.

    Provider modules import lazily — selecting Munsit never imports the
    ElevenLabs/Fish WebSocket stacks.
    """
    p = (provider or "").strip().lower() or "elevenlabs"
    if p == "openai":
        from .openai import OpenAIStreamTTS

        return OpenAIStreamTTS(api_key=api_key)
    if p in ("elevenlabs", "el", "11labs"):
        from . import elevenlabs

        return elevenlabs.ElevenLabsStreamTTS(api_key=api_key)
    if p in ("munsit", "faseeh"):
        from . import munsit

        return munsit.MunsitStreamTTS(api_key=api_key)
    if p in ("fishaudio", "fish-audio", "fish"):
        from . import fish_audio

        return fish_audio.FishAudioStreamTTS(api_key=api_key)
    if p in ("deepgram", "deepgram-aura"):
        from .deepgram_tts import DeepgramStreamTTS

        return DeepgramStreamTTS(api_key=api_key)
    if is_gemini_tts_provider(p):
        from .gemini_tts import GeminiStreamTTS

        return GeminiStreamTTS(api_key=api_key)
    raise ValueError(f"Unknown TTS provider: {provider!r}")
