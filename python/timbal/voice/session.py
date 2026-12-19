"""
VoiceSession — voice-enabled agent session.

Orchestrates a real-time voice conversation:
    Audio input → STT → Agent → TTS → Audio output

All provider-specific logic (STT/TTS) is injected via abstract classes,
keeping VoiceSession provider-agnostic.

Interruption policy:
    User barge-in cancels both TTS playback and the current agent turn.
    A tool may opt out with ``interruption_mode`` (ElevenLabs Agents:
    allow / disable_during_tool / disable_during_tool_and_turn; the strictest
    mode in a parallel batch wins). While barge-in is suppressed the caller
    is still transcribed, and those words open the next turn — LiveKit's
    ``allow_interruptions=False`` with ``discard_audio_if_uninterruptible=False``
    (Apache-2.0), not a dropped buffer. System interrupts (session close, an
    ``announce="interrupt"`` event) still cut the turn.
    Background tasks (run_in_background) are NOT cancelled — the agent
    decides their lifecycle via get_background_task or explicit cancellation.

TTS is scheduled on a chained background task so the agent stream can drain
(LLM ``OutputEvent`` + trace ``OUTPUT``) without waiting for audio synthesis.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import math
import random
import re
import time
import unicodedata
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Collection, Coroutine
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import structlog
from uuid_extensions import uuid7

from ..core.agent import Agent, _render_sections, is_call_tool_name, is_dispatcher
from ..core.llm.prompt_cache import (
    SystemPrompt,
    bind_prompt_cache_key,
    reset_prompt_cache_key,
    system_prompt_text,
)
from ..core.session_scheduler import Followup, OnBusy, SessionScheduler, apply_message_options, is_parked
from ..core.voice_context import CURRENT_VOICE_SESSION
from ..guardrails.types import GuardrailContext, GuardrailStage
from ..state import get_run_context, set_run_context
from ..state.background import (
    Announce,
    BackgroundTaskStore,
    SessionEvent,
    SessionEventSource,
    adopt_background_store,
    bind_background_store,
    ensure_background_store,
    forget_idle_background_store,
    store_joined_from,
)
from ..state.context import RunContext
from ..state.tracing.providers import TRACING_UNSET
from ..tools.bridge_call import BRIDGE_TOOL_NAME, MAX_BRIDGE_SECS, handover_status
from ..types.content import TextContent, ToolUseContent
from ..types.events import ApprovalEvent, GuardrailEvent, InteractionEvent, OutputEvent, StartEvent
from ..types.events.delta import DeltaEvent, Text, TextDelta, ToolUse
from ..types.message import Message
from ..utils import dump
from ._tasks import reap
from .adaptive_tempo import CallerPace
from .audio_tags import AudioTagPolicy, audio_tags_note
from .backchannel import Backchanneler, prepare_clip
from .call_terms import CallTerms
from .config import (
    DEFAULT_GREETING_SYSTEM_PROMPT,
    DEFAULT_USER_IDLE_SYSTEM_PROMPT,
    AdaptiveTempoConfig,
    AudioTagsConfig,
    BackchannelConfig,
    FillerConfig,
    GreetingConfig,
    HesitationConfig,
    SpeculativeGeneration,
    SpeechRhythm,
    UserIdleConfig,
    coerce_adaptive_tempo,
    coerce_audio_tags,
    coerce_backchannel,
    coerce_greeting,
    coerce_hesitation,
    coerce_speech_rhythm,
    language_key,
    normalize_hangup_grace_secs,
    omit_empty_voice_blocks,
    validate_digit_readback_lengths,
    validate_pronunciations,
)
from .entity_patience import (
    FLUX_PATIENCE_EOT_THRESHOLD,
    apply_entity_patience,
    ends_in_number,
    entity_capture,
    entity_capture_with_held,
    repeats_held,
)
from .events import (
    AgentApproval,
    AgentInteraction,
    AgentStatus,
    AgentTextDelta,
    AgentTextDone,
    AudioOutput,
    BackchannelSpoken,
    EventTurnStarted,
    FillerSpoken,
    SessionEnded,
    SessionError,
    SessionInterrupted,
    SessionStarted,
    TranscriptCommitted,
    TranscriptEntry,
    TranscriptPartial,
    VoiceSessionEvent,
    VoiceUsageEvent,
)
from .hesitation import SOUND_AUDIO_WEIGHT, Hesitated, Hesitator
from .language import (
    normalize_language_tag,
    parse_reply_language,
    reply_language_instruction,
    resolve_reply_language,
    with_reply_language,
)
from .metrics import TurnMetrics, TurnMetricsEvent
from .mic_activity import MicActivity
from .playback import BufferedPlaybackTracker, PlaybackTracker, map_played_bytes_to_text
from .pronunciation import Pronouncer, digit_language_hint, read_digits
from .providers import (
    AudioInputConfig,
    AudioOutputConfig,
    SpeechToText,
    TextToSpeech,
    TTSStream,
)
from .segments import clause_boundary_ends, sentence_boundary_ends, word_count
from .speculative import (
    AudioHold,
    SpeculativeAttempt,
    SpeculativeGate,
    install_speculative_gate,
    number_spans,
    reset_speculative_gate,
    transcripts_equivalent,
)
from .turn_detection import (
    _BACKCHANNEL_GRACE_SECS,
    _BACKCHANNEL_PHRASES,
    _BACKCHANNEL_WORDS,
    _ECHO_GRACE_SECS,
    _HESITATION_TOKENS,
    _INTERRUPT_COMMANDS,
    MAX_UNVOICED_COMMIT_WORDS,
    CommitAction,
    CommitDecision,
    PartialDecision,
    ProviderTurnDetector,
    TurnDetector,
    TurnState,
    _ends_unfinished,
    _is_pure_backchannel,
    _is_same_user_utterance_refinement,
    _likely_stt_echo,
    _normalize_spoken,
    ends_with_question,
    is_contentless_utterance,
    resolve_turn_detector,
)

if TYPE_CHECKING:
    from .endpointing import VadEndpointer
    from .predictive_eou import SpeechEouPredictor
    from .providers import TranscriptEvent
    from .recording import CallRecorder

logger = structlog.get_logger("timbal.voice.session")

# ElevenLabs tool interruption modes. Higher rank wins inside one parallel batch.
_INTERRUPTION_RANK = {
    "allow": 0,
    "disable_during_tool": 1,
    "disable_during_tool_and_turn": 2,
}
_PAUSE_OUTPUT_REASONS = frozenset({"approval_required", "input_required"})

# Platform session-id contract (see server/recording_upload.py): the id is a
# file stem and a URL path segment, so no separators and a bounded length.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
# Letters and digits. Punctuation is not part of a word, so "there." and
# "there?" match, while an added word does not.
_SPOKEN_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _spoken_tokens(text: str, *, strict: bool) -> list[tuple[str, int, int]]:
    """Words and numbers of ``text``, each ``(key, start, end)`` in the original string.

    A number is one token with its sign and units ("-20", "$12", "12%"), keyed by its value (``strict``)
    or by the words it is said with (also "1,000" as "1000"): :func:`~.speculative.number_spans`.
    Words are casefolded; punctuation between them is not a token.
    """
    text = text or ""
    tokens: list[tuple[str, int, int]] = []
    pos = 0
    for number in number_spans(text):
        tokens.extend(
            (m.group(0).lower(), m.start(), m.end()) for m in _SPOKEN_WORD_RE.finditer(text, pos, number.start)
        )
        tokens.append(("#" + (number.value if strict else number.spoken), number.start, number.end))
        pos = number.end
    tokens.extend((m.group(0).lower(), m.start(), m.end()) for m in _SPOKEN_WORD_RE.finditer(text, pos))
    return tokens


def _same_spoken_words(a: str, b: str) -> bool:
    """True when two transcripts say the same thing, ignoring case and punctuation between words.

    Not inside a number: "-20" is not "20", "1.50" is not "150", "$12" is not "12%", and "1.250" is not
    "1250" (a separator that could change the quantity keeps them apart).
    """
    left = [key for key, _, _ in _spoken_tokens(a, strict=True)]
    return bool(left) and left == [key for key, _, _ in _spoken_tokens(b, strict=True)]


def _last_spoken_run(text: str, words: str) -> tuple[int, int] | None:
    """Span of the last run of ``words`` in ``text`` (any case or punctuation, "1,000" found as "1000")."""
    needle = [key for key, _, _ in _spoken_tokens(words, strict=False)]
    tokens = _spoken_tokens(text, strict=False)
    if not needle or len(needle) > len(tokens):
        return None
    keys = [key for key, _, _ in tokens]
    for start in range(len(tokens) - len(needle), -1, -1):
        if keys[start : start + len(needle)] == needle:
            begin = tokens[start][1]
            end = tokens[start + len(needle) - 1][2]
            # The run's own closing punctuation goes with it, up to the next word.
            nxt = tokens[start + len(needle)][1] if start + len(needle) < len(tokens) else len(text)
            tail = text[end:nxt]
            return begin, end + len(tail) - len(tail.lstrip(".,;:!?…¿¡\"'»”"))
    return None


def _contains_spoken_words(text: str, words: str) -> bool:
    """True when ``words`` appear in ``text`` as consecutive words, ignoring case and punctuation."""
    return _last_spoken_run(text or "", words or "") is not None


def _without_spoken_words(text: str, words: str) -> str:
    """``text`` without its last run of ``words`` (same words, any case or punctuation), and the
    punctuation that closed that run. The rest is ``text`` as written. ``text`` unchanged when the words
    are not in it."""
    run = _last_spoken_run(text, words)
    if run is None:
        return text
    begin, end = run
    return f"{text[:begin].rstrip()} {text[end:].lstrip()}".strip()


def _closes_utterance(commit: str, attempt: str, source: str) -> bool:
    """Whether a commit the detector dropped is the final transcript of the utterance ``attempt`` was
    started on, so nothing else will settle the attempt.

    The same text or words, or two contentless utterances (a revision of the same non-turn: "uh" → "um").
    Beyond that it depends on what the attempt was started on. A Flux ``EagerEndOfTurn``
    (``source="eager_eot"``) carries the turn's transcript, which its ``EndOfTurn`` repeats unless a
    ``TurnResumed`` came between: any other commit is another utterance ("Okay" during "Okay book
    Friday", an echo of the greeting that contains "cancel"), and the attempt's own final is still to
    come. A Smart Turn attempt was started on a partial, which its final may extend, trim or revise: one
    containing the other is that final ("book a table" → "book a table for two"; "um okay" → "Um."), and so
    is one that respells it ("by then" → "Bye then.", "si a dios" → "Sí, adiós.") or, both acknowledgements,
    says it another way ("ok" → "Okay.", "yup" → "Yep.").
    """
    commit, attempt = (commit or "").strip(), (attempt or "").strip()
    if not commit or not attempt:
        return False
    if commit == attempt or _same_spoken_words(commit, attempt):
        return True
    if is_contentless_utterance(commit) and is_contentless_utterance(attempt):
        return True
    if source == "eager_eot":
        return False
    left, right = _spoken_letters(commit), _spoken_letters(attempt)
    return (
        _contains_spoken_words(commit, attempt)
        or _contains_spoken_words(attempt, commit)
        or (_acknowledgement_only(commit, left) and _acknowledgement_only(attempt, right))
        or (bool(left and right) and SequenceMatcher(None, left, right).ratio() >= _RESPELLED_RATIO)
    )


def _words_past(attempt: str, commit: str) -> list[str] | None:
    """``attempt``'s words after ``commit``'s, normalized, when it starts with them, a sound before either aside
    («no» in «vale no» past «Vale.», «okay» in «um okay» past «Um.»); ``None`` when it does not."""
    words, said = _normalize_spoken(attempt).split(), _normalize_spoken(commit).split()
    while words and words[0] in _LEADING_SOUNDS:
        words.pop(0)
    while said and said[0] in _LEADING_SOUNDS:
        said.pop(0)
    if not said or words[: len(said)] != said:
        return None
    return words[len(said) :]


def _goes_on_past(attempt: str, commit: str) -> bool:
    """Whether ``attempt`` starts with ``commit``'s words and goes on past them with more than hesitations, a sound
    before either aside: «okay so» past «Okay.», not «okay um», «pues vale» or «um okay» past «Um.».
    :func:`_closes_utterance` ties the two (a final may trim its partial), but the commit may as well be another,
    shorter utterance that starts the same: an acknowledgement of the goodbye before a request."""
    past = _words_past(attempt, commit)
    return past is not None and any(word not in _HESITATION_TOKENS for word in past)


# How alike two transcripts' letters must be for one to respell the other: "by then" / "Bye then." is 0.92,
# "for" / "Four." 0.86, "Hello, hello." / "book a table" 0.1.
_RESPELLED_RATIO = 0.8


def _spoken_letters(text: str) -> str:
    """``text``'s words run together, folded as the hangup classifier folds them (case, accents): "Sí, adiós"
    and "si a dios" are both ``siadios``, "o k" is ``ok``."""
    return _normalize_spoken(text).replace(" ", "")


# Spellings a transcriber gives one word in, as ``_first_spoken_word`` keys them: "OK", "o k", "okay", "okey".
_WORD_SPELLINGS = {"okay": "ok", "okey": "ok", "k": "ok"}
# Sounds before an utterance's first word, which one transcript of it keeps and another drops ("um okay" / "Okay,
# bye."): the hesitations every detector drops, and "oh".
_LEADING_SOUNDS = _HESITATION_TOKENS | {"oh"}


def _first_spoken_word(text: str) -> str:
    """``text``'s first word, folded as the hangup classifier folds words (case, accents), past any leading sound
    ("um", "eh", "oh"), a run of letters spelled out joined ("o k by" → "ok"), and "okay" / "okey" as "ok". Two
    transcripts of one utterance start alike: "okay but" / "Okay, bye.", "o k by" / "Okay, bye.", "um okay" /
    "Okay, bye.", "eh vale" / «Vale, adiós.», not "okay so" / «Vale, adiós.». Only the same word, spelled alike:
    "ciao" / "Chao.", "thank you" / "Thanks." are not (``_note_left_attempt`` then waits)."""
    words = _normalize_spoken(text).split()
    while words and words[0] in _LEADING_SOUNDS:
        words.pop(0)
    letters = 0
    while letters < len(words) and len(words[letters]) == 1:
        letters += 1
    first = "".join(words[:letters]) if letters > 1 else (words[0] if words else "")
    return _WORD_SPELLINGS.get(first, first)


def _acknowledgement_only(text: str, letters: str) -> bool:
    """Every word an acknowledgement ("Okay.", "Sí, sí.", "yup"), also spelled out letter by letter ("o k")."""
    return _is_ack_only(_normalize_spoken(text)) or (bool(letters) and _is_ack_only(letters))


def _merged_deferred(prev: str, text: str) -> str:
    """``prev`` (a deferred buffer) with ``text`` added: a refinement replaces it, a new fragment is appended."""
    text = (text or "").strip()
    if not prev:
        return text
    if not text:
        return prev
    if text.startswith(prev) or _is_same_user_utterance_refinement(prev, text):
        return text if len(text) >= len(prev) else prev
    return f"{prev.rstrip()} {text.lstrip()}"


_CLOSING_PUNCTUATION = ".,;:!?…¿¡\"'»”"
_ANCHOR_WORDS = 4


@dataclass
class _ReplyAsWritten:
    """An interrupted turn's memory as the model wrote it, kept while its unheard tail may be resumed.

    The truncation rewrote ``ctx``'s root memory (from ``start``) and output to what the caller heard.
    A resumed tail is heard after all, so the memory is rebuilt from these: the model's messages, cut
    again to everything heard so far. ``written`` is that slice as the session last wrote it; anything
    else there now (another turn, a compaction) is not the session's to rewrite.
    """

    ctx: RunContext
    start: int
    originals: list
    output: Any
    completed: list
    iteration_prefix: str
    assistant_text: str
    # The reply up to the tail: what had been heard when it was cut.
    heard_before: str
    written: list


@dataclass
class _ResumedTail:
    """The unheard end of a reply, spoken on its own after an acknowledgement.

    ``record`` is its ``[text, bytes]`` audio record and ``baseline`` the played-bytes count it started
    at: a barge-in over it keeps what was heard (``heard``), as for a reply.
    """

    text: str
    baseline: int
    entry: TranscriptEntry
    reply: _ReplyAsWritten | None
    record: list | None = None
    heard: str | None = None


@dataclass(frozen=True)
class _EagerAddition:
    """What an eager event did to a buffer, so a retraction takes back that and nothing else.

    ``before`` / ``after``: the buffer around the event. While the buffer still reads ``after`` (or starts
    with it, more requests queued behind), a retraction puts ``before`` back as it was written, whatever
    the refinement rewrote ("booking" → "bookings", "two" → "2", a comma). Only when the STT has rewritten
    the buffer since does it fall back to its words: ``words`` (value keys) followed ``anchor``, the
    buffer's last words before the event (empty when they did not simply follow it), and ``tail`` is the
    punctuation the buffer ended with before ("Check the booking." → ``"."``). A newer answer that
    replaced the buffer, or said the eager words itself, drops the record: what is there is the caller's.
    """

    before: str
    after: str
    anchor: tuple[str, ...]
    words: tuple[str, ...]
    tail: str


def _keys(text: str, *, strict: bool = False) -> list[str]:
    return [key for key, _, _ in _spoken_tokens(text, strict=strict)]


def _eager_addition(before: str, after: str, eager: str) -> _EagerAddition | None:
    """How ``eager`` changed a buffer from ``before`` to ``after``; None when it added nothing (a repeat of
    a request the buffer held already, deduplicated).

    Decided on values (strict keys): "Record 5 - 3" changed "Record 5 + 3", and "1.250" changed "1250",
    though they are said with the same words.
    """
    b, a = _keys(before, strict=True), _keys(after, strict=True)
    if a == b:
        return None
    if b and a[: len(b)] == b:
        last_end = _spoken_tokens(before, strict=True)[-1][2]
        return _EagerAddition(before, after, tuple(b[-_ANCHOR_WORDS:]), tuple(a[len(b) :]), before[last_end:].strip())
    # Not an extension: the eager words rewrote the buffer (or it was empty). Their words are the fallback.
    words = tuple(a) if not b else tuple(_keys(eager, strict=True))
    return _EagerAddition(before, after, (), words, "") if words else None


def _rejoin(before: str, rest: str, after: str) -> str:
    """``before`` with ``rest`` (what followed ``after`` in the buffer) put back behind it."""
    if not rest.strip():
        return before
    if not before:
        return rest.strip()
    if not rest[:1].isspace():
        return before + rest  # ", please" stays attached
    # "Check the booking" + " Send a receipt.": the sentence the refinement closed ("today.") still ends here.
    closer = after.rstrip()[-1:]
    sep = closer if closer in ".!?…" and before[-1] not in _CLOSING_PUNCTUATION else ""
    return f"{before}{sep} {rest.lstrip()}"


def _replace_span(text: str, start: int, end: int, replacement: str) -> str:
    """``text`` with ``text[start:end]`` replaced by ``replacement``, punctuation and spacing kept sane."""
    left, right, rep = text[:start].rstrip(), text[end:], replacement.strip()
    if not rep or rep[-1] in _CLOSING_PUNCTUATION:
        # Removed outright, the words take their closing punctuation with them; replaced by text with its own,
        # that stands for what followed them.
        right = right.lstrip(_CLOSING_PUNCTUATION)
    joined = f"{left} {rep}".strip() if rep else left
    if not right.strip():
        return joined.strip()
    if not joined:
        return right.strip()
    return f"{joined} {right.lstrip()}" if right[:1].isspace() else joined + right


def _without_addition(text: str, addition: _EagerAddition) -> str:
    """``text`` as it would read without the eager event: ``before`` put back where the buffer still says
    ``after`` (as written, at its start with more requests behind: "Check the booking today. Send a
    receipt." → "Check the booking. Send a receipt."; or the same words recased or repunctuated since),
    else ``text`` without the event's words (found after their anchor, at the start for a buffer that was
    empty, else as their last run)."""
    if text == addition.after:
        return addition.before
    if addition.after and text.startswith(addition.after):
        return _rejoin(addition.before, text[len(addition.after) :], addition.after)
    # By value: a newer answer that says other numbers ("Record 5 * 3" over the eager "Record 5 - 3") is not
    # the eager text, and is left alone.
    tokens = _spoken_tokens(text, strict=True)
    keys = [key for key, _, _ in tokens]
    after_keys = tuple(_keys(addition.after, strict=True))
    n = len(after_keys)
    if n and len(keys) >= n:
        # The buffer still says what the event left, written differently: put the earlier text in its place.
        # At the start first (requests queue behind), else its last run.
        starts = [0] if tuple(keys[:n]) == after_keys else []
        starts += [i for i in range(len(keys) - n, 0, -1) if tuple(keys[i : i + n]) == after_keys]
        if starts:
            i = starts[0]
            return _replace_span(text, tokens[i][1], tokens[i + n - 1][2], addition.before)
    words, m = addition.words, len(addition.words)
    span: tuple[int, int] | None = None
    anchored = False
    if not addition.before and tuple(keys[:m]) == words and m:
        span = (tokens[0][1], tokens[m - 1][2])  # the buffer was empty: the words opened it
    for anchor in ((addition.anchor, ()) if addition.anchor else ((),)) if span is None else ():
        n = len(anchor)
        for i in range(len(keys) - n - m, -1, -1):
            if tuple(keys[i : i + n]) == anchor and tuple(keys[i + n : i + n + m]) == words:
                span = (tokens[i + n][1], tokens[i + n + m - 1][2])
                break
        if span is not None:
            anchored = bool(anchor)
            break
    if not m or span is None:
        return text
    start, end = span
    left, right = text[:start].rstrip(), text[end:]
    stripped = right.lstrip(_CLOSING_PUNCTUATION)
    lead, rest = right[: len(right) - len(stripped)], stripped
    if not anchored or (left and left[-1] in _CLOSING_PUNCTUATION):
        lead = ""  # the punctuation after the words was theirs, or the buffer's own is already left of them
    elif lead:
        lead = addition.tail  # a refinement wrote the buffer's own punctuation after its words
    joined = left + lead
    if rest.strip():
        joined = f"{joined} {rest.lstrip()}" if joined else rest.lstrip()
    return joined.strip()


def _text_before_spoken_words(text: str, words: str) -> str:
    """What ``text`` says before ``words`` when it ends with them: the fragment a merged turn added in
    front of them. ``""`` when ``text`` is only those words; :func:`_without_spoken_words` when they are
    not at its end."""
    run = _last_spoken_run(text, words)
    if run is None:
        return text
    begin, end = run
    if text[end:].strip(" \t\n.,;:!?…¿¡\"'»”"):
        return _without_spoken_words(text, words)
    return text[:begin].rstrip()


# Wall-clock cap on a single agent turn (LLM stream + in-turn TTS drains).
# Without this a hung provider leaves the caller in silence forever.
DEFAULT_TURN_TIMEOUT_SECS = 60.0
# Spoken when the turn times out before any audio was produced. Empty / None
# disables the apology; the session stays open either way.
DEFAULT_TURN_TIMEOUT_FALLBACK = "Sorry, I lost that for a moment. Could you say that again?"

# Lives in core so Agent and Runnable can check it without importing this module.
_current_voice_session: contextvars.ContextVar[VoiceSession | None] = CURRENT_VOICE_SESSION


def _extra_float(extra: dict, key: str, default: float | None) -> float | None:
    if key not in extra or extra[key] is None:
        return default
    try:
        value = float(extra[key])
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return value


#: How a :meth:`VoiceSession.transfer_call` went.
CallTransferOutcome = Literal["transferred", "failed", "cancelled", "closed"]


def current_voice_session() -> VoiceSession | None:
    """The :class:`VoiceSession` running the calling code, or ``None`` outside a call.

    Set for everything a running session starts — its turns, the tools those
    turns call, and tasks spawned from either — so a tool can hand the live
    call to work that reports back later through :meth:`VoiceSession.notify`.
    """
    return _current_voice_session.get()


async def _no_audio_score() -> float | None:
    """Audio-EOU scorer for detectors that have none — always abstains.

    Bound instead of the detector's ``score_recent_audio`` so the endpointer
    takes its documented "no audio score" path and sizes the delay from the
    text EOU, rather than the session having to special-case the binding.
    """
    return None


def _trace_debug_fields() -> dict[str, Any]:
    """Best-effort tracing ids for debug logs (safe when no RunContext)."""
    ctx = get_run_context()
    if ctx is None:
        return {}
    out: dict[str, Any] = {"run_id": ctx.id}
    try:
        sp = ctx.current_span()
        out["span_path"] = sp.path
        out["span_call_id"] = sp.call_id
    except Exception:
        pass
    return out


# Strip markdown formatting before TTS so bold/headers/lists don't get read aloud.
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
# Preserve longer numbers at the start of spoken confirmations, including order IDs and phone numbers.
_MD_NUMBERED_LIST = re.compile(r"^\d{1,3}\.\s+", re.MULTILINE)
_MD_BULLET = re.compile(r"^[-*]\s+", re.MULTILINE)
# A link is said as its words; a bare URL as its domain ("h t t p s colon slash
# slash…" is never what the caller wants, and dropping it whole leaves "The source
# is."). ``[warm]``-style delivery tags have no ``(…)`` after them and are left alone.
_MD_LINK = re.compile(r"\[([^\[\]\n]+)\]\([^)\s]+\)")
# Trailing punctuation belongs to the sentence, not the URL.
_BARE_URL = re.compile(r"\(?\bhttps?://[^\s)]*[^\s).,;:!?…]\)?")
_MD_INLINE_CODE = re.compile(r"`([^`\n]+)`")
# Stripping runs per TTS segment, so a segment must not end inside a link or a
# URL: ``https:`` and ``ine.`` end in clause characters and would flush mid-way.
# Once ``](`` has streamed it is a link, however long its label; before that the
# label is bounded, so a stray ``[`` cannot hold the reply back.
_UNFINISHED_LINK_OR_URL = re.compile(r"(?:\[[^\[\]\n]*\]\([^)\s]*|\[[^\[\]\n]{0,60}|\bhttps?:/{0,2}[^\s)]*)$")


def _url_domain(match: re.Match[str]) -> str:
    try:
        host = urlsplit(match.group(0).strip("()")).hostname or ""
    except ValueError:
        return ""
    return host.removeprefix("www.")


# Internal IDs sometimes leak immediately after a sentence/clause terminator.
# Do not match +/hyphens (phone numbers), whitespace-separated IDs, or decimals.
_LEAKED_DIGITS = re.compile(r"(?<!\d)([.!?…;:])\d{12,}")
_TRAILING_DIGITS = re.compile(r"\d+$")


def _strip_markdown(text: str, *, previous_text: str = "") -> str:
    # A punctuation-only segment may already have been sent to TTS when the
    # number arrives. Carry enough raw context to recognize that boundary.
    prefix = previous_text[-2:]
    text = _LEAKED_DIGITS.sub(r"\1", prefix + text)[len(prefix) :]
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_HEADER.sub("", text)
    text = _MD_NUMBERED_LIST.sub("", text)
    text = _MD_BULLET.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _BARE_URL.sub(_url_domain, text)
    text = _MD_INLINE_CODE.sub(r"\1", text)
    return text


# TTS flush: send text once a sentence is closed so audio tracks the LLM without
# waiting for the whole reply. Later segments stay sentence-based. The first
# segment may also close on a comma when ``first_flush_min_words`` is set
# (recommended 4). Boundaries skip abbreviations, initials, and numbers (see
# ``segments``). When audio is already playing, _flush_segment skips these
# thresholds and buffers up to MAX_TTS_BUFFER_CHARS for prosody.
MIN_FLUSH_CHARS = 24
FIRST_SEGMENT_MIN_CHARS = 6
# Recommended ``VoiceConfig.first_flush_min_words``. The flush stays off until
# that option is set. Four words is a speakable clause ("I can check that,")
# and still early in a long first sentence.
RECOMMENDED_FIRST_FLUSH_MIN_WORDS = 4
MAX_TTS_BUFFER_CHARS = 200

# Clause-ending chars for flush heuristics (ASCII + common Spanish + fullwidth variants +
# Arabic ؟/؛ — Arabic uses the Latin period for full stops, so "." already covers those).
_CLAUSE_END_CHARS = frozenset(".!?;\n:\uff1f\uff01\u061f\u061b")
# What a caption that reads as a finished sentence ends in (a listening sound is not due after one).
_SENTENCE_CLOSED = (".", "!", "?", "\u3002", "\uff1f", "\uff01", "\u061f")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _nfc_aligned_prefix_end(final_assistant: str, scheduled: str) -> int | None:
    """Byte index in ``final_assistant`` after a prefix whose NFC equals NFC(``scheduled``)."""
    sn = _nfc(scheduled)
    if not sn:
        return 0
    acc = ""
    for i, ch in enumerate(final_assistant):
        acc += ch
        na = _nfc(acc)
        if na == sn:
            return i + 1
        if not sn.startswith(na):
            return None
    return None


def _optional_min_words(value: int | None) -> int | None:
    """``None`` leaves comma flush off. Otherwise an integer >= 1."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("first_flush_min_words must be an integer >= 1")
    return value


def _finite_secs(name: str, value: float | None, *, upper: float) -> float | None:
    """``None`` or a finite seconds value in ``[0, upper]``. Rejects bools."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number between 0 and {upper}")
    value = float(value)
    if value < 0 or value > upper:
        raise ValueError(f"{name} must be a finite number between 0 and {upper}")
    return value


# Tools whose only job is to hang up. A soft-timeout line on these ("One moment.")
# is what the caller answers, and that answer used to cancel the goodbye.
_HANGUP_TOOL_NAMES = frozenset({"end_call", "commit_hangup", "hangup", "hang_up", "endcall"})

# Whole-utterance goodbyes, after punctuation and accents are folded.
_HANGUP_GOODBYE_EXACT = frozenset(
    {
        "bye",
        "goodbye",
        "good bye",
        "bye bye",
        "byebye",
        "adios",
        "hasta luego",
        "hasta pronto",
        "hasta la vista",
        "chao",
        "chau",
        "nos vemos",
        "see you",
        "see ya",
        "talk later",
        "thats all",
        "that is all",
        "nothing else",
        "hang up",
        "please hang up",
        "hang up the call",
        "cuelga",
        "cuelga ya",
        "cuelgame",
        "cuelga la llamada",
        "never mind bye",
        "ok bye",
        "okay bye",
        "alright bye",
        "vale adios",
        "adeu",
    }
)
# Words said only to part. One closes the caller's turn whatever came before it, unless the word before
# makes it a mention ("me dijo adiós"): see ``_closes_with_goodbye``.
_FAREWELL_INTERJECTIONS = (
    "goodbye",
    "good bye",
    "bye bye",
    "bye",
    "adios",
    "adeu",
    "a reveure",
    "chao",
    "chau",
    "hasta luego",
    "hasta pronto",
    "hasta la vista",
)
# Farewells made of a phrase and when the two will talk again: "see you", "see you later", "talk to you
# soon", "nos vemos mañana", "hasta mañana", "fins aviat". The same words also run on inside a sentence
# ("my wife will see you tomorrow", "la oferta vale hasta el lunes"), so one parts only with nothing but closing
# words around it in its clause (``_farewell_phrase_parts``). Accents are folded, as in ``_normalize_spoken``.
_WEEKDAYS_EN = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAYS_ES = ("lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo")
_FAREWELL_WHEN = {
    "en": (
        "later",
        "later on",
        "soon",
        "real soon",
        "very soon",
        "tomorrow",
        "tonight",
        "then",
        "around",
        "next time",
        "next week",
        "in a bit",
        "in a while",
        *_WEEKDAYS_EN,
        *(f"on {day}" for day in _WEEKDAYS_EN),
    ),
    "es": (
        "luego",
        "pronto",
        "manana",
        "despues",
        "mas tarde",
        "en un rato",
        "la proxima",
        "otra",
        "otro dia",
        "la semana que viene",
        *(f"el {day}" for day in _WEEKDAYS_ES),
    ),
    "ca": ("aviat", "dema", "despres", "ara", "la propera", "llavors"),
}
# A time said first, before a farewell verb: "mañana nos vemos", "luego hablamos". Not before "hasta" / "fins",
# where it makes a span ("mañana hasta el lunes"), and not the times that are also other words ("otra", "around",
# "ara", which is also "now").
_FAREWELL_WHEN_LEADS = {
    language: frozenset(whens) - {"otra", "around", "ara"} for language, whens in _FAREWELL_WHEN.items()
}
# A first-person subject before an English farewell verb: "I'll see you tomorrow", "we'll talk soon".
_FAREWELL_SUBJECTS = frozenset({"i'll", "we'll", "i will", "we will", "i shall", "we shall"})
# Each phrase: whether it parts on its own, its "when"s, and what else may come before it in its clause besides
# closing words (``_farewell_phrase_parts``): a time or a first-person subject before a verb; "sí" before a
# preposition, which with its accent folded is also "if" ("si nos vemos mañana" is a condition), and Catalan "i"
# ("gràcies i fins demà"). "again" is a "when" for "see you" only: "speak again" asks the agent to talk.
_FAREWELL_PHRASES = {
    "see you": (True, (*_FAREWELL_WHEN["en"], "again"), _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "see ya": (True, (*_FAREWELL_WHEN["en"], "again"), _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "talk to you": (False, _FAREWELL_WHEN["en"], _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "speak to you": (False, _FAREWELL_WHEN["en"], _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "talk": (False, _FAREWELL_WHEN["en"], _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "speak": (False, _FAREWELL_WHEN["en"], _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "catch you": (False, _FAREWELL_WHEN["en"], _FAREWELL_SUBJECTS | _FAREWELL_WHEN_LEADS["en"]),
    "nos vemos": (True, _FAREWELL_WHEN["es"], _FAREWELL_WHEN_LEADS["es"]),
    "hablamos": (False, _FAREWELL_WHEN["es"], _FAREWELL_WHEN_LEADS["es"]),
    "hasta": (False, _FAREWELL_WHEN["es"], frozenset({"si"})),
    "fins": (False, _FAREWELL_WHEN["ca"], frozenset({"si", "i"})),
}
# Forms that also mean "so far" ("molt bé fins ara"): a farewell only as a clause of their own.
_FAREWELL_CLAUSE_ONLY = frozenset({"fins ara"})
# Farewell phrases that still part when asked ("See you?"): no time in them, so nothing to propose or check.
_FAREWELL_ASKED_ALONE = frozenset({"see you", "see ya"})
# Every farewell phrase form, with what else its phrase may follow.
_FAREWELL_PHRASE_LEADS = {
    form: leads
    for lead, (alone, whens, leads) in _FAREWELL_PHRASES.items()
    for form in ((lead,) if alone else ()) + tuple(f"{lead} {when}" for when in whens)
    if form not in _FAREWELL_INTERJECTIONS
}
_FAREWELL_PHRASE_FORMS = frozenset(_FAREWELL_PHRASE_LEADS)
# Every form a caller's turn can close on. Longest first, so "good bye" wins over "bye" and "see you later"
# over "see you".
_HANGUP_GOODBYE_TAILS = tuple(
    sorted({*_FAREWELL_INTERJECTIONS, *_FAREWELL_PHRASE_FORMS}, key=lambda form: (-len(form), form))
)
_FAREWELLS = frozenset(_HANGUP_GOODBYE_TAILS)
_FAREWELL_LENGTHS = sorted({len(form.split()) for form in _FAREWELLS}, reverse=True)
_HANGUP_ACKS = frozenset(
    {
        "ok",
        "okay",
        "k",
        "alright",
        "all right",
        "right",
        "sure",
        "yeah",
        "yep",
        "yup",
        "yes",
        "fine",
        "cool",
        "got it",
        "thanks",
        "thank you",
        "gracias",
        "de acuerdo",
        "vale",
        "claro",
        "si",
        "d'acord",
        "dacord",
        "entesos",
        "molt be",
        "aja",
        "mm",
        "mhm",
        "uh huh",
    }
)
_HANGUP_GOODBYE_PREFIXES = _HANGUP_ACKS | {"never mind", "please", "ok then", "alright then"}
# A follow-up that keeps the call up, wherever it is said. Matched on word
# boundaries, and checked before goodbye tails so "bye, wait" stays a retract.
# Not after a word that negates it: "No, ninguna otra cosa. Adiós." is done.
_HANGUP_RETRACT_MARKERS = (
    "wait",
    "hold on",
    "espera",
    "esperate",
    "para por favor",
    "para ya",
    "not yet",
    "dont hang",
    "don't hang",
    "do not hang",
    "no cuelgues",
    "todavia",
    "aun no",
    "still need",
)
_HANGUP_RETRACT_NEGATORS = frozenset({"ninguna", "ninguno", "ningun", "ni"})
# Markers that ask for something more. A negation right before one, or right before the verb that has it, says
# there is nothing more: "not one more thing", "there isn't another thing", "I don't have one more question", "no
# tengo otra cosa", "no me queda otra cosa". In Spanish they may also close on "no" ("otra cosa no, gracias"). A
# negation further back belongs to another verb ("never mind, one more thing", "no quiero molestar pero tengo
# otra cosa", "no entiendo una cosa"), and a "no" right before the marker is the interjection with its comma lost
# ("oh no one more thing", "no otra cosa").
_HANGUP_MORE_MARKERS = frozenset({"one more", "another thing", "una cosa", "otra cosa"})
_HANGUP_MORE_MARKERS_ES = frozenset({"una cosa", "otra cosa"})
_HANGUP_MORE_NOTS = frozenset({"not", "never", "nunca"})
_HANGUP_MORE_VERBS = frozenset(
    {"have", "has", "need", "needs", "want", "got", "hay", "tengo", "tenemos", "tiene", "necesito", "necesitamos"}
    | {"necesita", "quiero", "queremos", "quiere", "queda", "quedan", "hace falta"}
)
_HANGUP_MORE_CLITICS = frozenset({"me", "te", "nos", "le", "les", "se"})
# Retracts only said as a command: a clause of its own, with acknowledgements at most ("Para, para.", "Vale,
# para.", "Ok, stop.", "Actually, ..."). Inside a sentence they are everyday words: "eso era todo para hoy",
# "I'll stop by tomorrow", "that's actually all".
_HANGUP_RETRACT_COMMANDS = frozenset({"para", "stop", "actually"})
_HANGUP_STOP_COMMANDS = frozenset({"para", "stop"})
# What a command clause may hold besides commands and acknowledgements.
_HANGUP_COMMAND_FILLERS = frozenset({"no", "oh", "ah", "eh", "oye", "hey", "but", "pero", "and", "y"})
# What "actually" may open instead of a retract: the caller is done ("Actually, that's all. Bye.").
_HANGUP_CLOSINGS = (
    "that's all",
    "that is all",
    "thats all",
    "that's it",
    "that is it",
    "thats it",
    "that's everything",
    "i'm good",
    "i am good",
    "im good",
    "i'm fine",
    "i'm all set",
    "i'm done",
    "we're good",
    "we're done",
    "all good",
    "nothing else",
    "never mind",
    "no thanks",
    "no thank you",
    "eso es todo",
    "eso era todo",
    "nada mas",
    "ya esta",
    "res mes",
    "aixo es tot",
    "aixo era tot",
)
_HANGUP_FAREWELL_BY_LANGUAGE = {
    "es": "Adiós.",
    "ca": "Adéu.",
    "fr": "Au revoir.",
    "pt": "Adeus.",
    "de": "Auf Wiederhören.",
    "it": "Arrivederci.",
    "en": "Goodbye.",
}
# Phrases a hangup partial may still be growing into. Flux emits "Al" / "All" /
# "Alri" before "Alright."; those are not retracts. A finished "wait" or "no" is.
_HANGUP_NON_RETRACT = frozenset(
    _HANGUP_ACKS
    | _HANGUP_GOODBYE_EXACT
    | set(_HANGUP_GOODBYE_TAILS)
    | _BACKCHANNEL_WORDS
    | _BACKCHANNEL_PHRASES
    | {
        f"{prefix} {tail}"
        for prefix in _HANGUP_GOODBYE_PREFIXES
        for tail in (*_FAREWELL_INTERJECTIONS, *(lead for lead, (alone, _, _) in _FAREWELL_PHRASES.items() if alone))
    }
)
# Where a transcript breaks a turn into clauses. "?" is left out: a question is never a goodbye.
_CLAUSE_BREAK_RE = re.compile(r"[.,;:!¡…\n]+")
# "Para de" introduces a stop command before an infinitive, including attached
# pronouns ("para de repetírmelo"). Exclude time expressions like "de ayer
# a hoy" even though "ayer" ends in -er.
_PARA_DE_COMMAND_RE = re.compile(
    r"\bpara de (?!(?:ante)?ayer\b)(?:una vez|[a-z]*[aei]r(?:me|te|se|nos|os|les?)?(?:l[oa]s?)?)\b"
)
# A break after "para" leaves a complete stop command. A break after "un"
# can be a hesitation within a request or a duration ("solo era para un… momento").
_HANGUP_PAUSE_RE = re.compile(
    r"\b(?:para(?P<duration> un\s+(?:segundo|segundito|instante|minuto|momento|momentito))?"
    r"|(?P<hold>un\s+momento))\b"
)
# The words a plain wait is said with in its own clause, accents folded: "Espera un momento", "Un momento, por favor",
# "Dame un momento", "No, un momento", "Un momento, que me lío".
_PLAIN_WAIT_WORDS = frozenset(
    {
        "espera", "esperate", "espere", "esperame", "aguanta", "aguarda", "aguardame", "dame", "deme", "solo",
        "por", "favor", "porfa", "oye", "eh", "pero", "no", "mira", "perdon", "perdona", "disculpa", "a", "ver",
        "vale", "bueno", "pues", "que", "me", "lio",
    }
)  # fmt: skip
# Asking for one more thing after the wait, which the caller takes back with it ("Un momento, una cosa más. No, nada.").
_ONE_MORE_THING = frozenset(
    {"una cosa mas", "una cosa", "otra cosa", "una ultima cosa", "una pregunta", "otra pregunta", "one more thing"}
)
_PAUSE_LEAD_RE = re.compile(r"\b(?:por favor|porfa|oye|eh|pero|no|mira|perdon|perdona|disculpa|a ver)$")
# The word before a closing goodbye that makes it a mention of one, not a goodbye:
# "me dijo adiós", "don't say goodbye", "it was a goodbye".
_GOODBYE_MENTION_LEADS = frozenset(
    {"say", "says", "said", "saying", "a", "the", "my", "your", "his", "her", "not", "is", "was", "of", "without"}
    | {"read", "write", "to", "if", "when", "whether", "si", "cuando"}
    | {"decir", "digo", "dice", "dices", "dijo", "dije", "dijiste", "dijeron", "diga", "digas", "di", "dicho"}
    | {"diciendo", "un", "el", "mi", "tu", "su", "es", "era", "fue", "de", "del", "sin"}
)


# What a call is closed with, and so what may share a clause with a farewell phrase, on either side: thanks,
# acknowledgements, praise, a closing ("that's all", "thank you for calling", "eso es todo", "pues nada"), a
# wish ("have a good day"), who the caller is talking to ("mate", "guys"), another farewell. Matched as whole
# items, any number in any order (``_closing_words``). Anything else ties the phrase into a sentence ("my wife
# will see you tomorrow", "la oferta vale hasta el lunes", "can I come in and see you tomorrow"), and it does
# not end the call: a goodbye missed for it keeps the call up until the caller says one again, a false one
# hangs up on a caller who is still talking. "sí" is left out: with its accent folded it is also "if".
_CLOSING_WORDS = frozenset(
    _HANGUP_ACKS
    | _BACKCHANNEL_WORDS
    | _BACKCHANNEL_PHRASES
    | set(_FAREWELL_INTERJECTIONS)
    | _FAREWELL_PHRASE_FORMS
    | {"then", "for now", "for today"}
    # Thanks, how much, and for what.
    | {"thank u", "thx", "ta", "cheers", "many thanks", "much appreciated", "appreciate it", "appreciate that"}
    | {"i appreciate it", "really appreciate it", "i really appreciate it", "gracies", "merci"}
    | {"so much", "very much", "a lot", "a million", "again", "muchas", "muchisimas", "moltes", "mil"}
    | {"for calling", "for your help", "for all your help", "for the help", "for all the help", "for helping"}
    | {"for helping me", "for your time", "for your patience", "for the info", "for the information"}
    | {"for everything", "for that", "por todo", "por tu ayuda", "por su ayuda", "por la ayuda", "por llamar"}
    | {"por tu tiempo", "por su tiempo", "per tot", "per l'ajuda", "per la teva ajuda", "per la seva ajuda"}
    # Done, and pleased with it.
    | {"that's all", "that is all", "thats all", "that's it", "that is it", "thats it", "that's everything"}
    | {"that is everything", "i'm done", "i am done", "im done", "i'm good", "i am good", "im good", "i'm fine"}
    | {"i'm all set", "all set", "i'm off", "im off", "we're good", "we're done", "we're all set", "all good"}
    | {"all done", "nothing else", "no thanks", "no thank you", "sounds good", "sounds great", "sounds perfect"}
    | {"that sounds good", "that sounds great", "great stuff", "good stuff", "that's great", "that's perfect"}
    | {"that's fine", "that's good", "that's lovely", "that's brilliant", "that's helpful", "that's very helpful"}
    | {"that was helpful", "that was very helpful", "very helpful", "really helpful", "so helpful"}
    | {"super helpful", "you've been very helpful", "you've been so helpful", "you've been really helpful"}
    | {"you've been a great help", "you've been a big help", "you've been great", "you've been amazing"}
    | {"perfect", "great", "good", "awesome", "excellent", "fantastic", "lovely", "brilliant", "wonderful"}
    | {"super", "cool", "nice", "grand", "amazing", "a pleasure", "my pleasure", "it was a pleasure"}
    | {
        f"{lead}{how} {what}"
        for lead in ("", "it was ", "it's been ", "its been ", "was ", "been ")
        for how in ("nice", "good", "great", "lovely", "a pleasure")
        for what in ("talking to you", "talking with you", "speaking to you", "speaking with you", "chatting")
        + ("chatting with you", "seeing you", "to talk to you", "to talk with you", "to speak to you")
        + ("to speak with you",)
    }
    # Wishes.
    | {f"have a {how} {when}" for how in ("good", "nice", "great", "lovely") for when in ("day", "one")}
    | {f"have a {how} {when}" for how in ("good", "nice", "great", "lovely") for when in ("weekend", "night")}
    | {f"have a {how} {when}" for how in ("good", "nice", "great", "lovely") for when in ("evening", "afternoon")}
    | {"enjoy your day", "enjoy the rest of your day", "enjoy your weekend", "take care", "take it easy"}
    | {"all the best", "good night", "goodnight", "night", "you too", "same to you", "likewise"}
    # Spanish and Catalan.
    | {"pues nada", "eso es todo", "eso era todo", "ya esta", "perfecto", "genial", "estupendo", "fenomenal"}
    | {"muy bien", "muy amable", "igualmente", "de nada", "a ti", "a usted", "un saludo", "saludos", "un abrazo"}
    | {"un beso", "besos", "que vaya bien", "que te vaya bien", "que le vaya bien", "buen dia", "buenas tardes"}
    | {"que tengas buen dia", "que tengas un buen dia", "que tenga buen dia", "que tenga un buen dia"}
    | {"buenas noches", "buen fin de semana", "cuidate", "cuidese", "venga", "dale", "hala", "res mes"}
    | {"aixo es tot", "aixo era tot", "perfecte", "molt amable", "bon dia", "bona nit", "bona tarda"}
    | {"que vagi be", "doncs res", "vinga", "igualment", "una abracada"}
    # Who the caller is talking to.
    | {"mate", "man", "guys", "you guys", "buddy", "dude", "pal", "bro", "love", "love you", "dear", "hon"}
    | {"honey", "folks", "everyone", "everybody", "y'all", "you all", "sir", "ma'am", "maam", "madam", "miss"}
    | {"boss", "chief", "senor", "senora", "senorita", "guapa", "guapo", "carino", "tio", "tia", "chicos"}
    | {"chicas", "amigo", "amiga", "jefe", "hombre", "maja", "majo", "noi", "noia", "nois", "maco", "maca"}
) - {"si"}
# Closing words that may only lead into a farewell phrase: after it they open more words ("see you tomorrow
# and ...", "hasta mañana, bueno ...").
_CLOSING_LEAD_INS = frozenset(
    {"and", "so", "well", "anyway", "anyways", "oh", "ah", "um", "uh", "er", "erm", "eh", "hmm", "never mind"}
    | {"y", "pues", "pos", "bueno", "entonces", "ya", "doncs"}
)
# After a farewell, closing words may be joined by "and" ("bye and thanks"), but not end on it: "see you tomorrow
# and ..." goes on.
_CLOSING_JOINS = frozenset({"and", "y"})
_CLOSING_AFTER = _CLOSING_WORDS | _CLOSING_JOINS
# What may come before each farewell phrase form in its clause.
_FAREWELL_BEFORE_BY_LEADS = {
    leads: _CLOSING_WORDS | _CLOSING_LEAD_INS | leads for leads in set(_FAREWELL_PHRASE_LEADS.values())
}
_FAREWELL_BEFORE = {form: _FAREWELL_BEFORE_BY_LEADS[leads] for form, leads in _FAREWELL_PHRASE_LEADS.items()}
_CLOSING_MAX_WORDS = max(len(item.split()) for items in _FAREWELL_BEFORE.values() for item in items)


def _closing_words(words: list[str], allowed: frozenset[str]) -> bool:
    """``words`` are nothing but items of ``allowed``, one after another (none at all counts)."""
    reached = {0}
    for start in range(len(words)):
        if start not in reached:
            continue
        for size in range(1, min(len(words) - start, _CLOSING_MAX_WORDS) + 1):
            if " ".join(words[start : start + size]) in allowed:
                reached.add(start + size)
    return len(words) in reached


def _closing_after(words: list[str]) -> bool:
    """``words`` may follow a farewell, in its clause or as clauses of their own: closing words, nothing else."""
    return not words or (words[-1] not in _CLOSING_JOINS and _closing_words(words, _CLOSING_AFTER))


def _farewell_phrase_parts(form: str, before: list[str], after: list[str] | None = None) -> bool:
    """The farewell phrase ``form`` parts with ``before`` and ``after`` around it in its clause.

    Only closing words may share the clause with it (``_CLOSING_WORDS``; before it also a lead-in, and per phrase a
    time or a subject). A form that also means "so far" ("fins ara") parts only as a clause of its own.
    """
    after = after or []
    if form in _FAREWELL_CLAUSE_ONLY:
        return not before and not after
    return _closing_words(before, _FAREWELL_BEFORE[form]) and _closing_after(after)


_NO_RECORD = object()


def _drop_result(task: asyncio.Future) -> None:
    if not task.cancelled():
        task.exception()


def _only_held_words(held: str, text: str) -> bool:
    """``text`` says nothing the held fragment does not: a run of its words (all of them, a prefix, a tail like
    "my order.", the trailing caption of a commit merged into it), or a revision of them. For the early release,
    where new words stop it and repeats need not."""
    words = _normalize_spoken(text).split()
    have = _normalize_spoken(held).split()
    n = len(words)
    return any(have[i : i + n] == words for i in range(len(have) - n + 1)) or _repeats_consumed(held, text)


def _repeats_consumed(consumed: str, text: str) -> bool:
    """``text`` is the handled utterance again, or a revision of it, with no words past it."""
    if len(_normalize_spoken(text).split()) > len(_normalize_spoken(consumed).split()):
        return False
    return _is_same_user_utterance_refinement(consumed, text) or _is_same_user_utterance_refinement(text, consumed)


def _hangup_marker_in(norm: str, marker: str) -> bool:
    return f" {marker} " in f" {norm} "


def _has_hangup_retract(text: str, norm: str) -> bool:
    """The caller takes the goodbye back somewhere in ``text``: a retract marker, said as one.

    A marker phrase counts anywhere it is not negated ("wait", "una cosa más", not "ninguna otra cosa", "no
    hay otra cosa", "otra cosa no"). A command that is also an everyday word counts only as a clause of its
    own ("Para, para", not "era todo para hoy"), and "actually" not when it opens a closing ("Actually,
    that's all.").
    """
    if any(_hangup_marker_in(norm, marker) for marker in _HANGUP_RETRACT_MARKERS):
        return True
    if _has_spanish_pause(text, norm):
        return True
    clauses = [words for words in (_normalize_spoken(part).split() for part in _CLAUSE_BREAK_RE.split(text)) if words]
    for index, words in enumerate(clauses):
        # A hesitation can split "one… more" or "otra, cosa". Keep negations
        # local to the marker's clause, even when it spans that boundary.
        following = clauses[index + 1] if index + 1 < len(clauses) else []
        for start, word in enumerate(words):
            context = words if start + 1 < len(words) else words + following
            if start + 1 == len(context):
                break
            marker = word + " " + context[start + 1]
            if marker in _HANGUP_MORE_MARKERS and not _retract_negated(marker, context, start):
                return True
        if not any(word in _HANGUP_RETRACT_COMMANDS for word in words):
            continue
        # "Please stop talking" is a command. "I'll stop by" is a statement.
        if "stop" in words:
            lead = words[: words.index("stop")]
            if all(w in _HANGUP_COMMAND_FILLERS or w in _HANGUP_ACKS or w == "please" for w in lead):
                return True
        # Speech recognition can omit the comma after "actually". Keep a leading
        # correction even when its request shares the clause with the command.
        if "actually" in words:
            last = len(words) - 1 - words[::-1].index("actually")
            lead = [w for w in words[:last] if w != "actually" and w not in _HANGUP_COMMAND_FILLERS]
            if not lead or _is_ack_only(" ".join(lead)):
                if _opens_closing([words[last + 1 :], *clauses[index + 1 :]]):
                    continue
                return True
        rest = [w for w in words if w not in _HANGUP_RETRACT_COMMANDS and w not in _HANGUP_COMMAND_FILLERS]
        if not rest or _is_ack_only(" ".join(rest)):
            return True
    return False


def _has_stop_command(text: str, norm: str) -> bool:
    """``text`` asks the agent to stop, read as :func:`_has_hangup_retract` reads a command.

    "Para, para.", "Stop.", "Please stop talking", "Para un segundo"; not "para" as a preposition ("Es para mi
    madre"), and not a wait ("Un momento", like "espera").
    """
    if _has_spanish_pause(text, norm, stops_only=True):
        return True
    for part in _CLAUSE_BREAK_RE.split(text):
        words = _normalize_spoken(part).split()
        if not any(word in _HANGUP_STOP_COMMANDS for word in words):
            continue
        if "stop" in words and all(
            w in _HANGUP_COMMAND_FILLERS or w in _HANGUP_ACKS or w == "please" for w in words[: words.index("stop")]
        ):
            return True
        rest = [w for w in words if w not in _HANGUP_STOP_COMMANDS and w not in _HANGUP_COMMAND_FILLERS]
        if not rest or _is_ack_only(" ".join(rest)):
            return True
    return False


def _retract_negated(marker: str, words: list[str], start: int) -> bool:
    """The retract marker at ``words[start]`` is negated in its clause."""
    before = words[:start]
    if before and before[-1] in _HANGUP_RETRACT_NEGATORS:
        return True
    if before and (before[-1] in _HANGUP_MORE_NOTS or before[-1].endswith("n't")):
        return True
    for size in (2, 1):
        if len(before) > size and " ".join(before[-size:]) in _HANGUP_MORE_VERBS:
            rest = before[:-size]
            if len(rest) > 1 and rest[-1] in _HANGUP_MORE_CLITICS:
                rest = rest[:-1]
            if rest[-1] in _HANGUP_MORE_NOTS or rest[-1] == "no" or rest[-1].endswith("n't"):
                return True
            break
    if marker not in _HANGUP_MORE_MARKERS_ES:
        return False
    after = words[start + len(marker.split()) :]
    return bool(after) and after[0] == "no" and (len(after) == 1 or _is_ack_only(" ".join(after[1:])))


def _opens_closing(clauses: list[list[str]]) -> bool:
    """The first clause past fillers and acknowledgements starts with a closing ("that's all", "eso es todo").

    A closing is matched before the word it starts with is passed over as a filler or an acknowledgement: "no
    thanks" and "no thank you" are closings.
    """
    for words in clauses:
        while words:
            text = " ".join(words)
            if any(text == closing or text.startswith(closing + " ") for closing in _HANGUP_CLOSINGS):
                return True
            if words[0] not in _HANGUP_COMMAND_FILLERS and not _is_ack_only(words[0]):
                return False
            words = words[1:]
    return False


def _goodbye_prefix(prefix: str) -> bool:
    """What may come before a goodbye tail: one known prefix, or only acknowledgements ("vale, gracias")."""
    return not prefix or prefix in _HANGUP_GOODBYE_PREFIXES or _is_ack_only(prefix)


def _is_hangup_goodbye(norm: str) -> bool:
    if norm in _HANGUP_GOODBYE_EXACT or norm in _FAREWELLS:
        return True
    words = norm.split()
    for size in _FAREWELL_LENGTHS:
        if size >= len(words):
            continue
        tail = " ".join(words[-size:])
        if tail not in _FAREWELLS:
            continue
        prefix = " ".join(words[:-size])
        if tail not in _FAREWELL_PHRASE_FORMS:
            if _goodbye_prefix(prefix):
                return True
        # A farewell phrase after closing words only ("molt bé fins ara" is "so far"). Not after "please": "please
        # speak later" asks for something.
        elif _farewell_phrase_parts(tail, prefix.split()):
            return True
    return False


def _closes_with_goodbye(text: str) -> bool:
    """The caller's turn ends on a goodbye, whatever they said before it.

    Callers close in their own words: "Eso era todo, gracias. Hasta luego.", "Perfecto, muchas
    gracias. Adiós.", "Great, thanks a lot. Bye." A list of what may come before the goodbye
    cannot keep up with that, and each miss refuses a hangup the agent has already said goodbye
    for. The last clause with a goodbye is enough, with closing words after it, in its clause or
    in clauses of their own ("Hasta luego, gracias.", "Bye thanks", "Adiós, que vaya bien."). The
    word before a farewell word must not make it a mention ("me dijo adiós"). A farewell phrase
    ("see you later", "hasta mañana", "nos vemos") must have nothing but closing words around it in
    its clause (``_farewell_phrase_parts``): the same words run on inside a sentence. Only goodbyes
    count: "that's all" closing a request is not one.
    """
    clauses = [clause.split() for clause in (_normalize_spoken(part) for part in _CLAUSE_BREAK_RE.split(text))]
    for words in reversed([words for words in clauses if words]):
        if _clause_says_goodbye(words):
            return True
        if not _closing_after(words):
            return False
    return False


def _clause_says_goodbye(words: list[str]) -> bool:
    """A farewell in the clause ``words``, with closing words after it.

    Before a farewell word anything but a word that makes it a mention; before a farewell phrase closing words
    only. A farewell inside a longer one is not one of its own: "bye" in "say good bye".
    """
    # Match the longest form at each position. This bounds work by the
    # length of the utterance rather than the number of known phrases.
    covered = 0
    for start in range(len(words)):
        for size in _FAREWELL_LENGTHS:
            end = start + size
            if end <= len(words) and end > covered and (tail := " ".join(words[start:end])) in _FAREWELLS:
                covered = end
                break
        else:
            continue
        before, after = words[:start], words[end:]
        if not _closing_after(after):
            continue
        if tail in _FAREWELL_PHRASE_FORMS:
            if _farewell_phrase_parts(tail, before, after):
                return True
        elif not before or before[-1] not in _GOODBYE_MENTION_LEADS:
            return True
    return False


def _grows_into_non_retract(norm: str) -> bool:
    """True when ``norm`` is an unfinished ack or goodbye, not a new request.

    "alri" is still "alright". "all" is still "all right". "no" is not still
    "nos vemos": a finished interrupt word does not hide inside a longer goodbye.
    """
    if not norm:
        return False
    for phrase in _HANGUP_NON_RETRACT:
        if phrase.startswith(norm + " "):
            return True
        if not phrase.startswith(norm) or phrase == norm:
            continue
        if " " in norm:
            return True
        first = phrase.split(" ", 1)[0]
        if not first.startswith(norm) or first == norm:
            continue
        if norm in _HANGUP_ACKS or norm in _INTERRUPT_COMMANDS or norm in _HANGUP_GOODBYE_EXACT:
            return False
        return True
    return False


def _is_ack_only(norm: str) -> bool:
    """True when every word is an acknowledgement, including a repeat.

    "Alright. Alright." is still the caller accepting the goodbye. One extra
    word ("Alright, wait", "thank you so much") is not.
    """
    words = norm.split()
    if not words:
        return False
    phrases = tuple(
        phrase.split()
        for phrase in sorted(
            (item for item in (_HANGUP_ACKS | _BACKCHANNEL_WORDS) if " " in item),
            key=lambda item: len(item.split()),
            reverse=True,
        )
    )
    index = 0
    while index < len(words):
        matched = False
        for phrase in phrases:
            size = len(phrase)
            if words[index : index + size] == phrase:
                index += size
                matched = True
                break
        if matched:
            continue
        if words[index] in _HANGUP_ACKS or words[index] in _BACKCHANNEL_WORDS:
            index += 1
            continue
        return False
    return True


def _plain_wait(words: str) -> bool:
    """Every "un momento" in ``words`` (normalized clauses, one per line) is a plain wait, like "espera".

    Read from what a turn of plain waits is made of, not from the ways to ask the agent to stop, which never end
    ("Para ahí, un momento", "Cállate un momento", "No hables, un momento", "Corta el rollo", "Pon pausa"): wait words
    (``_PLAIN_WAIT_WORDS``) in its own clause, acknowledgements before it, and after it also withdrawals, goodbyes and
    one more thing. A turn with anything else ("Es para mi madre. Un momento.") counts as a stop, which only keeps
    the call up, as every "un momento" did before a wait could be withdrawn.
    """
    marked = _HANGUP_PAUSE_RE.sub(lambda pause: " \x00 " if pause["hold"] else pause[0], words)
    seen = False
    for clause in marked.split("\n"):
        clause_words = clause.split()
        if "\x00" in clause_words:
            seen = True
            if not all(word == "\x00" or word in _PLAIN_WAIT_WORDS for word in clause_words):
                return False
            continue
        clause = " ".join(clause_words)
        if not clause or all(word in _PLAIN_WAIT_WORDS for word in clause_words) or _is_ack_only(clause):
            continue
        while clause_words and clause_words[0] in _WITHDRAWAL_LEADS:
            clause_words = clause_words[1:]
        bare = " ".join(clause_words)
        if seen and (not bare or bare in _RETRACT_WITHDRAWALS or bare in _ONE_MORE_THING or _is_hangup_goodbye(clause)):
            continue
        return False
    return True


def _has_spanish_pause(text: str, norm: str, *, stops_only: bool = False) -> bool:
    """A Spanish stop or wait request: "Para un segundo", "para de repetirlo", "Un… momento".

    ``stops_only``: only those that ask the agent to stop ("para …", a "un momento" in a turn that is not a plain
    wait, :func:`_plain_wait`), not a wait ("Un momento"), which asks for one more thing like "espera".
    """
    if not _hangup_marker_in(norm, "para") and not _hangup_marker_in(norm, "un momento"):
        return False
    if _PARA_DE_COMMAND_RE.search(norm):
        return True
    # A hesitation can split a phrase ("Un… momento"). Keep clause breaks as
    # whitespace inside the match and as boundaries for its surrounding words.
    clauses = (_normalize_spoken(part) for part in _CLAUSE_BREAK_RE.split(text))
    words = "\n".join(clause for clause in clauses if clause)
    for pause in _HANGUP_PAUSE_RE.finditer(words):
        lead = words[: pause.start()].rpartition("\n")[2].strip()
        if pause["hold"]:
            # Negated, it asks for nothing ("No tengo ni un momento").
            if lead.rpartition(" ")[2] in _HANGUP_RETRACT_NEGATORS or (stops_only and _plain_wait(words)):
                continue
            return True
        # "Oye para un segundo" is a request. "Solo era para un segundo"
        # describes a duration, even when the next word is a goodbye.
        if pause["duration"] and lead and not (_PAUSE_LEAD_RE.search(lead) or _is_ack_only(lead)):
            continue
        # A following noun can make "para" a preposition ("para un segundo pedido").
        tail = _drop_hangup_politeness(words[pause.end() :].partition("\n")[0])
        # "Para mañana" is a date even if the recognizer joins it to "nos vemos".
        if not pause["duration"] and any(tail.startswith(when + " ") for when in _FAREWELL_WHEN_LEADS["es"]):
            continue
        if not tail or _is_hangup_goodbye(tail) or (pause["duration"] and tail.startswith("que ")):
            return True
    return False


# How a caller withdraws "wait" / "one more thing" before saying goodbye after all ("Una cosa más. No, déjalo.
# Adiós.", "Wait. Never mind. Bye.", "Una cosa més. No, és igual. Adeu.").
# Commits dropped as turns that are still the caller speaking: they restart a hold's wait (see the IGNORE branch).
_HOLD_RESTARTING_DROPS = frozenset({"hesitation", "contentless", "backchannel"})
_RETRACT_WITHDRAWALS = frozenset(
    _normalize_spoken(p)
    for p in (
        "never mind", "nevermind", "forget it", "it's fine", "it's okay", "that's fine", "nothing",
        "no worries", "not important", "all good", "it doesn't matter", "doesn't matter",
        "nada", "déjalo", "da igual", "no importa", "olvídalo", "no pasa nada", "es igual", "ya está", "mejor no",
        "res", "deixa-ho", "és igual", "oblida-ho", "tant se val", "ja està", "millor no",
    )
)  # fmt: skip
# After any clause mark: "Una cosa más, no, déjalo, adiós." is the same as with full stops.
_RETRACT_PIECE_RE = re.compile(r"(?<=[.,;:!?…])\s+")
# Words a withdrawal may open with ("Actually, never mind.", "Bueno, da igual.").
_WITHDRAWAL_LEADS = frozenset({"actually", "well", "oh", "ah", "bueno", "pues", "vale", "doncs", "be", "ok", "okay"})
# A "no" clause of its own may lead into one ("No, déjalo."), never stand for one: alone it repeats a negation ("No
# cuelgues, no.") or objects. Run into the next words it negates them: "No es igual" is not "es igual".
_WITHDRAWAL_NOS = frozenset({"no", "nope"})
# Retractions nothing withdraws: the caller asked to stay on the line, not for one more thing.
_UNWITHDRAWABLE_RETRACTS = (
    "not yet", "todavia no", "aun no", "dont hang", "don't hang", "do not hang", "no cuelgues", "para por favor",
    "para ya",
)  # fmt: skip
# A withdrawal and its goodbye are a few clauses at the end; older text is not searched (each step reads a suffix).
_WITHDRAWAL_MAX_PIECES = 12


def _retract_withdrawn(text: str) -> bool:
    """After its last retraction, ``text`` withdraws it and says goodbye ("Una cosa más. No, déjalo. Adiós.").

    What follows the last clause that retracts must open with a withdrawal (``_RETRACT_WITHDRAWALS``), hold
    nothing but withdrawals, acknowledgements and goodbyes, and close the call on its own. A goodbye with nothing
    withdrawn ("Espera. Adiós.") or a new request ("Una cosa más. No, cambia la dirección. Adiós.") is not enough:
    hanging up cannot be undone.
    """
    # "Para" / "stop" asks the agent to stop, and "no cuelgues" / "not yet" to stay: not for one more thing, so
    # nothing withdraws it ("Para, nada, adiós.", "No cuelgues, no. Adiós.", "Not yet. One more thing. Never mind.
    # Bye."), wherever in the turn it was said. A caller who also mentioned "todavía no he cenado" says bye again.
    norm = _normalize_spoken(text)
    if _has_stop_command(text, norm) or any(_hangup_marker_in(norm, marker) for marker in _UNWITHDRAWABLE_RETRACTS):
        return False
    pieces = [p for p in _RETRACT_PIECE_RE.split(text.strip()) if _normalize_spoken(p)]
    # The last clause a retraction starts in, read with what follows it ("Actually, never mind. Bye." is not one).
    last = next(
        (
            i
            for i in range(len(pieces) - 1, max(-1, len(pieces) - 1 - _WITHDRAWAL_MAX_PIECES), -1)
            if _has_hangup_retract(" ".join(pieces[i:]), _normalize_spoken(" ".join(pieces[i:])))
        ),
        None,
    )
    if last is None or last + 1 >= len(pieces):
        return False
    rest = " ".join(pieces[last + 1 :])
    clauses = [c for c in (_normalize_spoken(part) for part in _CLAUSE_BREAK_RE.split(rest)) if c]
    withdrawn = False
    for clause in clauses:
        if all(word in _WITHDRAWAL_NOS for word in clause.split()):
            continue  # "No, déjalo, no.", "No no. Never mind.": a "no" of its own adds nothing
        words = clause.split()
        while words and words[0] in _WITHDRAWAL_LEADS:
            words = words[1:]
        clause = " ".join(words)
        if not clause:
            continue
        if clause in _RETRACT_WITHDRAWALS:
            withdrawn = True
        elif not withdrawn or not (_is_ack_only(clause) or _is_hangup_goodbye(clause)):
            return False
    return withdrawn and _hangup_utterance_kind(rest) == "goodbye"


def _hangup_utterance_kind(text: str) -> str:
    """``goodbye``, ``ack``, ``pending``, or ``retract``.

    A short acknowledgement of the goodbye ("Alright.") and another goodbye
    are not a retract. "Wait", "one more thing", and any other request are.
    ``pending`` is an unfinished partial that can still become an ack or a
    goodbye ("Al", "All", "Alri", "Oka"). It must not cancel the hangup.
    Empty text is a retract: a commit with no words we can read still counts.
    """
    if "?" in text or "？" in text:
        return "retract"
    norm = _normalize_spoken(text)
    if not norm:
        return "retract"
    if _has_hangup_retract(text, norm) and not _retract_withdrawn(text):
        return "retract"
    if norm in _INTERRUPT_COMMANDS:
        return "retract"
    if _is_hangup_goodbye(norm) or _closes_with_goodbye(text):
        return "goodbye"
    if _is_ack_only(norm) or _is_pure_backchannel(text):
        return "ack"
    if _grows_into_non_retract(norm) or _acks_then_growing(norm):
        return "pending"
    return "retract"


def _answers_farewell(text: str, asked: str = "") -> bool:
    """While a hangup is open, ``text`` is the caller answering the goodbye, not taking it back.

    An acknowledgement, another goodbye, or a partial of one ("Al", "Alri", "Oka"). A final that is
    such a partial counts the same: it is what the caller said, and nothing in it asks for more.
    One rule for every place that reads the caller during a hangup: the hangup wait, the turn a
    commit or an expired hold would start, a speculative reply. ``asked`` is the line the caller is
    answering: a farewell phrase that answers its question does not answer the goodbye
    (``_farewell_phrase_answers``).
    """
    return (
        bool(text.strip()) and _hangup_utterance_kind(text) != "retract" and not _farewell_phrase_answers(text, asked)
    )


def _farewell_phrase_answers(text: str, asked: str) -> bool:
    """``text`` answers the question ``asked`` ends on with the words of a farewell phrase: it is no goodbye.

    "¿Hasta qué día necesita la reserva?" → "Hasta el viernes.", "¿La necesita hasta el lunes?" → "Sí, hasta el
    lunes.": the words "hasta mañana" or "nos vemos el lunes" part with. After a question, a farewell phrase parts
    only with a farewell word in the line ("Hasta el viernes, adiós."). Not with thanks, which closes an answer as
    well ("Hasta el viernes, gracias."). One said that way to "¿Algo más?" ("Gracias, nos vemos.") is missed, and
    safely: the call stays up, and the caller's next goodbye, or a yes to the agent's, ends it.
    """
    if not _asks(asked):
        return False
    norm = _normalize_spoken(text)
    if any(_hangup_marker_in(norm, word) for word in _FAREWELL_INTERJECTIONS):
        return False
    return any(_hangup_marker_in(norm, form) for form in _FAREWELL_PHRASE_FORMS)


def _asks(line: str) -> bool:
    """The agent's ``line`` ends on a question, or stops inside one: a Spanish one opened and not closed, cut by the
    caller ("Claro. ¿Hasta qué día necesita la")."""
    if ends_with_question(line):
        return True
    opened = line.rfind("¿")
    return opened >= 0 and "?" not in line[opened:] and "？" not in line[opened:]


# Where a sentence ends: its stop, and the quotes or brackets that close it.
_SENTENCE_END_RE = re.compile(r"[.!?…？]+[\"'»”’)\]]*")


def _line_as_cut(heard: str, said: str) -> str:
    """The agent's line as the caller cut it: what played of it (``heard``), and the rest of the sentence the cut fell
    in, as the line was generated (``said``). The caller answers that sentence: "Claro. ¿Hasta qué día" of "Claro.
    ¿Hasta qué día necesita la reserva? Así lo anoto." is "Claro. ¿Hasta qué día necesita la reserva?". A cut right
    at a sentence's end is that sentence: the next one did not start. ``heard`` as it is when it is not a beginning
    of ``said``, spaces aside.
    """
    target = "".join(heard.split())
    if not target:
        return heard
    matched = 0
    for index, char in enumerate(said):
        if char.isspace():
            continue
        if char != target[matched]:
            return heard
        matched += 1
        if matched == len(target):
            end = _SENTENCE_END_RE.search(said, index)
            return said[: end.end()] if end else said
    return heard


def _acks_then_growing(norm: str) -> bool:
    """Acknowledgements, then a partial still growing into one ("vale gracias ad")."""
    words = norm.split()
    for cut in range(len(words) - 1, 0, -1):
        if _is_ack_only(" ".join(words[:cut])) and _grows_into_non_retract(" ".join(words[cut:])):
            return True
    return False


# A caller hangup request is the whole turn: optional acknowledgements and
# politeness, one of these forms, then politeness or "the call". A phrase
# that only mentions hanging up ("I don't want to hang up", "Did you hang up
# on me?", "no me cuelgues") is not one.
_HANGUP_REQUEST_FORMS = (
    frozenset(
        f"{lead}{verb}"
        for lead in ("", "can you ", "could you ", "would you ", "will you ", "you can ", "you may ", "go ahead and ")
        for verb in ("hang up", "end the call", "end this call")
    )
    | frozenset(
        f"{lead}{verb}"
        for lead in ("", "ya ", "puedes ", "puede ", "podrias ", "podria ", "ya puedes ", "ya puede ", "me puedes ")
        for verb in (
            "cuelga",
            "cuelgue",
            "cuelgame",
            "colgar",
            "corta la llamada",
            "termina la llamada",
            "cortar la llamada",
            "terminar la llamada",
        )
    )
    | frozenset({"penja", "pots penjar", "ja pots penjar"})
)
_HANGUP_REQUEST_LEAD = frozenset({"please", "so", "then", "just", "now", "por", "favor"})
_HANGUP_REQUEST_TRAIL = frozenset(
    {
        "please",
        "now",
        "then",
        "thanks",
        "thank",
        "you",
        "the",
        "phone",
        "call",
        "for",
        "me",
        "por",
        "favor",
        "ya",
        "gracias",
        "si",
        "us",
        "plau",
    }
)
# Politeness that may sit anywhere in a request ("can you please hang up").
_HANGUP_REQUEST_POLITE = (" please ", " por favor ", " si us plau ")
# Words in the agent's question that make a "yes" mean something else: a
# negation, a condition ("if you're done"), or an alternative ("or").
_HANGUP_NEGATIONS = frozenset(
    {"don't", "dont", "not", "no", "never", "nunca", "won't", "wont", "can't", "cant", "cannot"}
    | {"if", "si", "when", "cuando", "once", "unless", "until", "hasta", "after", "before", "antes", "después"}
    | {"or", "o"}
)
_HANGUP_ASK_MARKERS = (
    "hang up",
    "end the call",
    "end this call",
    "cuelgue",
    "cuelgo",
    "colgar",
    "termine la llamada",
    "penjo",
    "pengi",
)
_HANGUP_AFFIRMATIVES = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "alright",
        "please",
        "si",
        "vale",
        "claro",
        "dale",
        "venga",
        "perfecto",
        "d'acord",
        "dacord",
    }
)


def _asks_for_hangup(norm: str) -> bool:
    """The caller's whole turn is a request to end the call ("Yes, please hang up.")."""
    words = _drop_hangup_politeness(norm).split()
    while words and (words[0] in _HANGUP_REQUEST_LEAD or _is_ack_only(words[0])):
        words = words[1:]
    for form in _HANGUP_REQUEST_FORMS:
        size = len(form.split())
        if " ".join(words[:size]) == form and all(word in _HANGUP_REQUEST_TRAIL for word in words[size:]):
            return True
    return False


def _asked_whether_to_hang_up(assistant: str) -> bool:
    """The agent's last sentence is a plain question about ending the call ("Shall I hang up?")."""
    text = (assistant or "").strip()
    if not text.endswith("?"):
        return False
    last = re.split(r"(?<=[.!?])\s+", text)[-1]
    # Accents kept: "¿Cuelgo, sí?" is not the conditional "si".
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", unicodedata.normalize("NFC", last.lower().replace("’", "'")))
    plain = _drop_hangup_politeness(" ".join(words)).split()
    if any(word in _HANGUP_NEGATIONS for word in plain):
        return False
    norm = _normalize_spoken(last)
    return any(_hangup_marker_in(norm, marker) for marker in _HANGUP_ASK_MARKERS)


def _drop_hangup_politeness(text: str) -> str:
    padded = f" {text} "
    for polite in _HANGUP_REQUEST_POLITE:
        while polite in padded:
            padded = padded.replace(polite, " ")
    return " ".join(padded.split())


def _caller_ends_call(text: str, last_assistant: str = "") -> bool:
    """Whether this caller turn ends the call, so a model's hangup may proceed.

    A turn that closes on a goodbye ("Eso era todo, gracias. Hasta luego."), an
    explicit hangup request ("Can you hang up?"), a goodbye with only
    acknowledgements around it ("Bye, thank you."), or a yes to the agent
    asking whether to end the call. Thanks alone, "vámonos", a goodbye that is
    only mentioned ("me dijo adiós"), any retract ("wait", "don't hang up"), and
    a farewell phrase answering the agent's question ("¿Hasta qué día?" →
    "Hasta el viernes.", ``_farewell_phrase_answers``) are not.
    """
    if _farewell_phrase_answers(text, last_assistant):
        return False
    if _hangup_utterance_kind(text) == "goodbye":
        return True
    norm = _normalize_spoken(text)
    if not norm or _has_hangup_retract(text, norm):
        return False
    if _asks_for_hangup(norm):
        return True
    # A goodbye with acknowledgements only around it; a farewell phrase only where its rule lets it part.
    # Asked, a farewell word or a bare "see you" ("Bye?", "See you?": a goodbye said rising, with no time in it):
    # a farewell that says when is a proposal or a check ("See you tomorrow?", "¿Nos vemos el lunes?"), and
    # "¿Nos vemos?" alone proposes a meeting ("shall we meet?").
    question = "?" in text or "？" in text
    for tail in _HANGUP_GOODBYE_TAILS:
        if not _hangup_marker_in(norm, tail):
            continue
        phrase = tail in _FAREWELL_PHRASE_FORMS
        if phrase and question and tail not in _FAREWELL_ASKED_ALONE:
            continue
        before, _, after = f" {norm} ".partition(f" {tail} ")
        rest = " ".join((before + " " + after).split())
        if (not rest or _is_ack_only(rest)) and (
            not phrase or _farewell_phrase_parts(tail, before.split(), after.split())
        ):
            return True
    words = _drop_hangup_politeness(norm).split() or norm.split()
    return (
        bool(words)
        and all(word in _HANGUP_AFFIRMATIVES for word in words)
        and _asked_whether_to_hang_up(last_assistant)
    )


def _is_hangup_tool_name(name: str) -> bool:
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    return key in _HANGUP_TOOL_NAMES


def _is_bridge_tool_name(name: str) -> bool:
    """``bridge_call`` (:class:`timbal.tools.BridgeCall`), recognized by name: where the session only sees the
    agent's events (the platform runs the call's audio, the agent's tools run elsewhere), a name is all it has."""
    return re.sub(r"[\s\-]+", "_", name.strip().lower()) == BRIDGE_TOOL_NAME


#: After a bridge's ring, the turn's time for its reply.
_BRIDGE_REPLY_SECS = 20.0


def _hangup_farewell_phrase(language: str | None) -> str:
    return _HANGUP_FAREWELL_BY_LANGUAGE.get(language_key(language), "Goodbye.")


def _unheard_suffix(full: str, heard: str) -> str:
    """The generated reply the playhead did not reach. Empty when nothing remains."""
    full_text = (full or "").strip()
    heard_text = (heard or "").strip()
    if not full_text:
        return ""
    if not heard_text:
        return full_text
    if full_text.startswith(heard_text):
        return full_text[len(heard_text) :].strip()
    return ""


def _rewrite_reply_to_heard(
    root: Any,
    heard_text: str,
    *,
    start: int,
    completed_replies: list,
    iteration_prefix: str,
    assistant_text: str,
) -> bool:
    """Rewrite a turn's assistant messages in ``root.memory`` (from ``start``) and its output to ``heard_text``.

    ``completed_replies`` pairs each finished model message with the reply text before it, ``iteration_prefix``
    is the text before the last iteration, ``assistant_text`` the whole reply. Returns whether anything
    was rewritten.
    """
    # Completed iterations may contain tool_use blocks and must stay in
    # memory, but only their heard text may survive. ``_append_memory`` runs
    # ``without_empty_text_blocks()``, which returns a new ``Message`` copy
    # whenever empty ``TextContent`` blocks were stripped, so match by
    # identity first and fall back to a reverse text+role cursor over this
    # turn's slice of ``root.memory``. The last iteration can also be
    # salvaged by Agent during cancellation before its OutputEvent.
    completed = {id(message): prefix for message, prefix in completed_replies}
    remaining_completed = list(completed_replies)
    rewritten = False
    last_index = len(root.memory) - 1
    start_index = min(max(0, start), len(root.memory))
    for index in range(last_index, start_index - 1, -1):
        message = root.memory[index]
        if getattr(message, "role", None) != "assistant":
            continue
        text = message.collect_text()
        if not text:
            continue
        if id(message) in completed:
            prefix = completed[id(message)]
            for comp_idx in range(len(remaining_completed) - 1, -1, -1):
                if remaining_completed[comp_idx][0] is message:
                    remaining_completed.pop(comp_idx)
                    break
        elif index == last_index and (not remaining_completed or remaining_completed[-1][1] != iteration_prefix):
            prefix = iteration_prefix
            iteration_text = assistant_text[len(prefix) :]
            if not iteration_text or not (text.startswith(iteration_text) or iteration_text.startswith(text)):
                continue
        else:
            matched_prefix = None
            for comp_idx in range(len(remaining_completed) - 1, -1, -1):
                comp_msg, comp_prefix = remaining_completed[comp_idx]
                if comp_msg.collect_text() == text:
                    matched_prefix = comp_prefix
                    remaining_completed.pop(comp_idx)
                    break
            if matched_prefix is None:
                continue
            prefix = matched_prefix
        spoken_prefix = _strip_markdown(prefix).strip()
        spoken_text = _strip_markdown(text).strip()
        remaining = heard_text
        if spoken_prefix:
            remaining = heard_text[len(spoken_prefix) :].lstrip() if heard_text.startswith(spoken_prefix) else ""
        heard_iteration = remaining[: len(spoken_text)].rstrip()
        non_text = [c for c in message.content if not isinstance(c, TextContent)]
        content = [TextContent(text=heard_iteration), *non_text] if heard_iteration else non_text
        heard_reply = Message(
            role="assistant",
            content=content,
            stop_reason=message.stop_reason,
            metadata={**message.metadata, "interrupted": True},
        )
        # Leave the LLM span's original Message intact for observability.
        if content:
            root.memory[index] = heard_reply
        else:
            root.memory.pop(index)
        output = root.output
        if isinstance(output, Message) and (
            output is message or (index == last_index and output.collect_text() == text)
        ):
            root.output = heard_reply
        rewritten = True
    return rewritten


def false_interrupt_followup(text: str) -> bool:
    """An empty commit or a pure acknowledgement is not a new request."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    return _is_pure_backchannel(stripped)


def _pending_tts_after_scheduled(scheduled: str, final_assistant: str) -> str:
    """Substring of ``final_assistant`` not yet passed to TTS this turn.

    We concatenate every ``_schedule_tts`` argument into ``scheduled``; if streaming
    flush rules skip a tail (or a delta is dropped), this catches it at LLM OUTPUT.

    Uses NFC-aligned prefix matching because the streamed deltas and the terminal
    ``Message`` text can differ in Unicode normalization (Gemini / OpenAI-compatible).
    """
    if not final_assistant:
        return ""
    if not scheduled:
        return final_assistant
    if final_assistant.startswith(scheduled):
        return final_assistant[len(scheduled) :]
    end = _nfc_aligned_prefix_end(final_assistant, scheduled)
    if end is not None:
        return final_assistant[end:]
    return ""


class VoiceSession:
    """Voice-enabled agent session.

    Composes a Timbal :class:`Agent` with pluggable STT / TTS providers to
    run a real-time voice conversation.  Consumes an async stream of audio
    bytes and yields :class:`VoiceSessionEvent` instances.

    Interruption policy
    -------------------
    A user barge-in (new committed transcript while the agent is speaking)
    cancels **both** TTS playback **and** the in-flight agent turn.
    Background tasks spawned via ``run_in_background`` are **not** cancelled;
    the agent decides their lifecycle.

    Turn timeout
    ------------
    Each agent turn is capped by ``turn_timeout_secs`` (default 60s). On
    expiry the session emits :class:`SessionError`, speaks
    ``turn_timeout_fallback`` when no audio has gone out yet, and stays open
    for the next user turn. Set ``turn_timeout_secs <= 0`` to disable.

    Event turns
    -----------
    :meth:`notify` (and a finished background task, by its announce policy)
    starts a turn the caller did not: the agent reads a note that is never
    recorded as the caller's words, and decides what, if anything, to say.
    ``when_idle`` waits for a quiet line; ``interrupt`` cuts in like a barge-in.
    Another channel's turn on the same conversation (a text turn chained on
    this call) is refused or queued while a call turn runs (``on_busy``), and
    the call's next turn continues from it.

    After the session closes, :attr:`transcript` contains the ordered list of
    committed user/assistant text, and (when ``record_audio=True``)
    :attr:`input_audio` / :attr:`output_audio` hold raw PCM bytes.
    """

    def __init__(
        self,
        agent: Agent,
        stt: SpeechToText,
        tts: TextToSpeech,
        audio_input: AudioInputConfig | None = None,
        audio_output: AudioOutputConfig | None = None,
        *,
        turn_detector: TurnDetector | str | None = None,
        playback_tracker: PlaybackTracker | None = None,
        record_audio: bool = False,
        recorder: CallRecorder | None = None,
        session_id: str | None = None,
        hold_timeout_secs: float = 1.5,
        ignore_backchannels: bool = False,
        hold_unfinished_secs: float | None = None,
        entity_patience: bool = False,
        entity_patience_secs: float = 2.5,
        phone_fragment_grace_secs: float = 0.0,
        keyterms_from_call: bool = False,
        tool_beat_secs: float | None = None,
        max_tts_pause_secs: float | None = None,
        tts_quiet_dbfs: float = -45.0,
        tts_tempo: float | None = None,
        tts_rhythm: SpeechRhythm | dict[str, Any] | bool | None = None,
        hangup_grace_secs: float | None = None,
        turn_timeout_secs: float = DEFAULT_TURN_TIMEOUT_SECS,
        turn_timeout_fallback: str | None = DEFAULT_TURN_TIMEOUT_FALLBACK,
        vad_endpointing: bool | VadEndpointer | None = None,
        min_delay_secs: float | None = None,
        stop_silence_secs: float | None = None,
        first_flush_min_words: int | None = None,
        predict_during_speech: bool = False,
        eager_eot_threshold: float | None = None,
        model: str | None = None,
        filler: FillerConfig | dict[str, Any] | None = None,
        hesitation: HesitationConfig | dict[str, Any] | bool | None = None,
        adaptive_tempo: AdaptiveTempoConfig | dict[str, Any] | bool | None = None,
        backchannel: BackchannelConfig | dict[str, Any] | bool | None = None,
        audio_tags: AudioTagsConfig | dict[str, Any] | list[str] | bool | None = None,
        digit_readback_lengths: list[int] | None = None,
        pronunciations: dict[str, str] | dict[str, dict[str, str]] | None = None,
        greeting: GreetingConfig | dict[str, Any] | str | None = None,
        user_idle: UserIdleConfig | dict[str, Any] | None = None,
        call_context: dict[str, str] | None = None,
        prompt_call_context_keys: Collection[str] | None = None,
        parent_run_id: str | None = None,
        announce_background_results: bool = False,
        client_events: bool = False,
        on_busy: OnBusy = "reject",
        speculative_generation: SpeculativeGeneration | bool | None = None,
        reply_language: str | None = None,
    ):
        self.agent = agent
        self.stt = stt
        self.tts = tts
        # Optional per-session LLM override (playground model picker). Passed
        # through to ``agent(prompt=..., model=...)`` — does not mutate the Agent.
        self.model = model.strip() if isinstance(model, str) and model.strip() else None
        # Always clone: the session owns the detector's start/push_audio/close
        # lifecycle, and the spec may be a shared instance (server voice_config)
        # or a factory returning a singleton. Inspect ``session.turn_detector``,
        # not the object you passed in.
        self.turn_detector = resolve_turn_detector(turn_detector).clone()
        if ignore_backchannels:
            self.turn_detector.ignore_backchannels = True
        if hold_unfinished_secs is not None:
            if not isinstance(self.turn_detector, ProviderTurnDetector):
                raise ValueError("hold_unfinished_secs requires the provider turn detector")
            # Validate direct session construction the same way VoiceConfig does.
            self.turn_detector.hold_unfinished_secs = ProviderTurnDetector(
                hold_unfinished_secs=hold_unfinished_secs
            ).hold_unfinished_secs
        self.audio_input = audio_input or AudioInputConfig()
        self.audio_output = audio_output or AudioOutputConfig()
        # PCM16 mono: 2 bytes per sample.
        self._output_bytes_per_second = max(1, self.audio_output.sample_rate * 2)
        self.playback = playback_tracker or BufferedPlaybackTracker(
            bytes_per_second=self._output_bytes_per_second,
        )
        # Default HOLD timeout when a detector returns CommitAction.HOLD without
        # a per-decision override. Heuristic never HOLDs. Provider HOLDs only
        # when hold_unfinished_secs is set (and then puts the timeout on the
        # decision). Local / lexical hold on their own.
        self.hold_timeout_secs = hold_timeout_secs
        # Opt-in. Off → commits and Flux eager behave exactly as before.
        self.entity_patience = bool(entity_patience)
        if not math.isfinite(entity_patience_secs) or entity_patience_secs <= 0:
            raise ValueError("entity_patience_secs must be finite and > 0")
        self.entity_patience_secs = float(entity_patience_secs)
        if not 0 <= phone_fragment_grace_secs <= 1:
            raise ValueError("phone_fragment_grace_secs must be between 0 and 1")
        self.phone_fragment_grace_secs = float(phone_fragment_grace_secs)
        # Opt-in. Off → the transcriber keeps the list it connected with.
        self._call_terms: CallTerms | None = CallTerms() if keyterms_from_call else None
        # The application's own phrases: the agent's, or the last ``set_keyterms``.
        # ``audio_input.keyterms`` is what the transcriber has, which with
        # ``keyterms_from_call`` is these plus words of the call.
        self._keyterms_base: list[str] | None = None
        self._keyterms_lock = asyncio.Lock()
        self._call_terms_task: asyncio.Task[None] | None = None
        self._entity_kind: str | None = None
        self._flux_patience_sent = False
        self._flux_eager_dirty = False
        extra = self.audio_input.extra if isinstance(self.audio_input.extra, dict) else {}
        self._flux_eot_threshold = float(_extra_float(extra, "eot_threshold", 0.8) or 0.8)
        self._flux_eot_timeout_ms = int(_extra_float(extra, "eot_timeout_ms", 2000.0) or 2000)
        self._flux_eager_eot_threshold = _extra_float(extra, "eager_eot_threshold", None)
        if tool_beat_secs is not None and (not math.isfinite(tool_beat_secs) or tool_beat_secs < 0):
            raise ValueError("tool_beat_secs must be finite and non-negative")
        self.tool_beat_secs = tool_beat_secs
        # Both default off. Pause trimming runs before tempo so a capped gap is
        # not first sped up, and neither touches audio unless the caller opts in.
        if max_tts_pause_secs is not None and (
            isinstance(max_tts_pause_secs, bool)
            or not isinstance(max_tts_pause_secs, (int, float))
            or not math.isfinite(max_tts_pause_secs)
            or max_tts_pause_secs < 0
        ):
            raise ValueError("max_tts_pause_secs must be finite and non-negative")
        self.max_tts_pause_secs = None if max_tts_pause_secs is None else float(max_tts_pause_secs)
        if (
            isinstance(tts_quiet_dbfs, bool)
            or not isinstance(tts_quiet_dbfs, (int, float))
            or not math.isfinite(tts_quiet_dbfs)
        ):
            raise ValueError("tts_quiet_dbfs must be finite")
        self.tts_quiet_dbfs = float(tts_quiet_dbfs)
        if tts_tempo is not None and (
            isinstance(tts_tempo, bool)
            or not isinstance(tts_tempo, (int, float))
            or not math.isfinite(tts_tempo)
            or tts_tempo <= 0
        ):
            raise ValueError("tts_tempo must be finite and positive")
        self.tts_tempo = None if tts_tempo is None else float(tts_tempo)
        # Off unless a share is set. ``True`` is the measured preset, and an
        # empty block is unset, as in VoiceConfig.
        tts_rhythm = coerce_speech_rhythm(tts_rhythm)
        if isinstance(tts_rhythm, dict):
            tts_rhythm = SpeechRhythm.model_validate(tts_rhythm) if tts_rhythm else None
        if tts_rhythm is not None and not isinstance(tts_rhythm, SpeechRhythm):
            raise ValueError("tts_rhythm must be a SpeechRhythm, a dict of its fields, or a boolean")
        self.tts_rhythm: SpeechRhythm | None = tts_rhythm if tts_rhythm is not None and tts_rhythm.enabled else None
        # Logged once when pace is configured but the session audio is not PCM16.
        self._tts_pace_encoding_warned = False
        # Confirmation window after end_call's goodbye. 0 hangs up as soon as
        # that audio has been heard — the historical behaviour.
        self.hangup_grace_secs = normalize_hangup_grace_secs(hangup_grace_secs)
        self._turn_audio_playing_until = 0.0
        # Wall-clock cap for one agent turn. ``<= 0`` disables. On expiry the
        # session emits SessionError, speaks ``turn_timeout_fallback`` if no
        # audio has gone out yet, and stays open for the next user turn.
        self.turn_timeout_secs = turn_timeout_secs
        self.turn_timeout_fallback = turn_timeout_fallback
        if speculative_generation is True:
            self.speculative_generation = SpeculativeGeneration(enabled=True)
        elif speculative_generation is False or speculative_generation is None:
            self.speculative_generation = SpeculativeGeneration(enabled=False)
        elif isinstance(speculative_generation, dict):
            # Same rule as VoiceConfig: a dict turns the feature on unless it
            # sets ``enabled`` itself.
            data = dict(speculative_generation)
            data.setdefault("enabled", True)
            self.speculative_generation = SpeculativeGeneration.model_validate(data)
        else:
            self.speculative_generation = speculative_generation
        # Session-lifetime counters. Also copied onto each TurnMetrics event.
        self.speculative_generations_started = 0
        self.speculative_generations_discarded = 0
        self._speculative_attempts = 0
        self._speculative_attempt: SpeculativeAttempt | None = None
        # An attempt a dropped commit left to its own utterance, and when (``_note_left_attempt``).
        self._left_attempt: tuple[SpeculativeAttempt, float] | None = None
        # One left only because the call was ending (``_discard_speculative_on``): it goes if the call goes on.
        self._left_for_ending: SpeculativeAttempt | None = None
        self._speculative_gate: SpeculativeGate | None = None
        self._audio_hold: AudioHold | None = None
        self._speculative_tts_stash: list[tuple[str, str]] = []
        self._speculative_text_deltas: list[str] = []
        self._speculative_final_text: str | None = None
        self._speculative_prior_context: Any = None
        self._speculative_prior_head: str | None = None
        # Run id of an attempt already rewound off the scheduler head. The
        # in-flight turn can note_run after that rewind; the turn finally and
        # the discard await put the head back only while it still names this id.
        self._speculative_discarded_run_id: str | None = None
        self._drop_speculative_context = False
        self._turn_speculative = False
        # The confirmed wording replaced the attempt's user message in memory: the turn's last save
        # re-serializes memory, which serializing providers store instead of the live messages.
        self._turn_memory_reconciled = False
        self._caller_speech_started_at: float | None = None
        self._turn_deadline: float | None = None
        # VAD endpointing fast path (Silero speech-stop → audio EOU → stt.commit()).
        # None = auto: on when the detector exposes an audio EOU model and the
        # timbal[voice] extra is installed; False = off; True = on (warn when
        # unavailable); a VadEndpointer instance = use as-is (custom knobs).
        self._vad_endpointing = vad_endpointing
        # None → VadEndpointer's own defaults (0.45s / 0.20s). VoiceConfig passes
        # the same numbers through; a VadEndpointer instance keeps its own knobs.
        self._endpoint_min_delay_secs = _finite_secs("min_delay_secs", min_delay_secs, upper=3.0)
        self._endpoint_stop_silence_secs = _finite_secs("stop_silence_secs", stop_silence_secs, upper=2.0)
        self._first_flush_min_words = _optional_min_words(first_flush_min_words)
        # Opt-in: score partials and audio while the caller is still speaking
        # and confirm a finished pause on a short silence. Off leaves the
        # silence-then-score endpointer unchanged.
        self._predict_during_speech = predict_during_speech
        # Flux EagerEndOfTurn confidence required to start a turn early.
        # None → :data:`timbal.voice.predictive_eou.FLUX_COMPLETE` (0.5).
        self.eager_eot_threshold = eager_eot_threshold
        # Unset keeps the reply pin on ``audio_input.language``. ``"follow"``
        # or a tag is explicit and does not move the STT hint.
        self.reply_language = parse_reply_language(reply_language)
        # The language the caller speaks: what the application said (``set_spoken_language``), and what the
        # transcriber reported for an utterance long enough to tell. See ``spoken_language``.
        self._spoken_language_set: str | None = None
        self._spoken_language_heard: str | None = None
        self._unheard_tail = ""
        # True only when the tail is the unplayed end of a reply the model
        # finished. A cancel mid-generation is a fragment, not a script.
        self._unheard_tail_resumable = False
        # The truncated reply's memory as written, while its tail may still be resumed.
        self._unheard_tail_reply: _ReplyAsWritten | None = None
        # The tail being spoken, until a barge-in cuts it.
        self._resumed_tail: _ResumedTail | None = None
        self._continuation_note = ""
        self._arm_flux_eager_query()
        self._eou_predictor: SpeechEouPredictor | None = None
        # Text of an EagerEndOfTurn turn that EndOfTurn has not confirmed.
        self._eager_unconfirmed: str | None = None
        # Name → non-allow interruption_mode of this call's tools as its agent last resolved them (set by
        # ``Agent._resolve_tools`` on this session, not on the Agent that concurrent calls share).
        self._tool_interruption_modes: dict[str, str] = {}
        # Names of the tools the agent resolved for this call's latest step (``Agent._resolve_tools``): what a
        # ``call_tool`` dispatch can run. None until a step resolved them.
        self._resolved_tool_names: frozenset[str] | None = None
        # Holds the tools of a turn an EagerEndOfTurn started until EndOfTurn confirms it (the speculative gate,
        # without holding audio): TurnResumed then discards it, so no tool of a cancelled turn has run.
        self._eager_gate: SpeculativeGate | None = None
        # The eager words the gate belongs to, and whether a turn took the gate (set by ``_eager_gate_for``).
        self._eager_gate_text = ""
        self._eager_gate_taken = False
        # The turn that took the gate, its transcript row, and the words that row carried before the eager
        # ones (a held fragment or a deferred prefix): what TurnResumed takes back.
        self._eager_turn_task: asyncio.Task | None = None
        self._eager_row: TranscriptEntry | None = None
        self._eager_prefix = ""
        # What the eager words added to the held / deferred buffer (``_EagerAddition``). A buffer that
        # already said them (an earlier, confirmed request they repeat) is not theirs to take back.
        self._eager_appended: dict[str, _EagerAddition] = {}
        self._eager_commit = False
        # Mic PCM for a Smart Turn vote when the turn detector does not buffer
        # (provider mode on Flux). Unused when the detector already has audio.
        self._predict_pcm: deque[bytes] = deque()
        self._predict_pcm_bytes = 0
        # Stream positions in that buffer, as the local detector keeps them: the end of the newest
        # chunk, and where the caller's current turn starts.
        self._predict_pcm_end = 0
        self._predict_turn_start = 0
        # The gate of the eager turn last taken: the audio windows move when EndOfTurn confirms it.
        self._audio_window_gate: SpeculativeGate | None = None
        self._predict_audio_model: Any = None
        self._predict_audio_model_loaded = False
        self._predict_audio_load_task: asyncio.Task[None] | None = None
        self._endpointer: VadEndpointer | None = None
        # Whether Silero's speech history may be used as *evidence* about the
        # user (barge-in vetoes, hold extension), as opposed to merely driving
        # the commit fast path. False when the endpointer armed on a text EOU
        # alone: those three behaviours were written for detectors that have
        # always had an audio model, and switching them on as a side effect of
        # a latency fix would change barge-in and hold behaviour under the
        # guise of committing sooner.
        self._vad_evidence = False
        # time.monotonic() of the last endpointer-forced stt.commit(); the next
        # committed transcript within a short window is attributed to it.
        self._endpoint_commit_sent_at: float | None = None
        self._endpoint_commit_sent_ns = 0  # order against transcripts already in the STT queue
        # The same, kept through the commits that answer it, empty ones included (see ``_handle_committed_inner``).
        self._endpoint_commit_asked_at = 0.0
        self._turn_vad_endpointed = False
        self._turn_predictive_endpoint = False
        # (ms, "vad" | "partial") — the user's ASR wait for this turn's
        # transcript; measured when the commit arrives, consumed by the turn.
        self._pending_stt_latency: tuple[float, str] | None = None
        self._turn_stt_latency: tuple[float, str] | None = None
        self._llm_warmup_task: asyncio.Task[None] | None = None
        # Tool-call filler: an LLM-generated phrase masks tool dead air (see
        # FillerConfig). The generator Agent is built lazily on first use.
        behaviors = omit_empty_voice_blocks({"filler": filler, "greeting": greeting, "user_idle": user_idle})
        filler = behaviors.get("filler")
        greeting = behaviors.get("greeting")
        user_idle = behaviors.get("user_idle")
        self.filler = FillerConfig.model_validate(filler) if isinstance(filler, dict) else filler
        self._filler_agent: Agent | None = None
        self._turn_filler_task: asyncio.Task[None] | None = None
        self._turn_filler_count = 0
        self._turn_filler_spoken: list[str] = []
        self._turn_filler_spoke_at = 0.0
        self._turn_filler_text = ""
        # The last reply whose audio played, for echo checks while a speculative reply is held, and when the
        # audio sent so far finishes playing (gapless real time from each chunk, cut at an interrupt): its
        # echo can land for ``_ECHO_GRACE_SECS`` after that.
        self._last_heard_text = ""
        self._audio_plays_until = 0.0
        # The latest turn is a speculative attempt none of whose audio has played (unconfirmed, or
        # discarded): echo checks use ``_last_heard_text`` instead of its text.
        self._latest_turn_unheard = False
        # Segments/bytes as of the last filler — "spoken since then" checks.
        self._turn_filler_segments_baseline = 0
        self._turn_filler_audio_baseline = 0
        # A hesitation sound at the opening of some replies (see
        # HesitationConfig). Off unless a rate is set: ``True`` is the default
        # rate and an empty block is unset, as in VoiceConfig.
        hesitation = omit_empty_voice_blocks({"hesitation": coerce_hesitation(hesitation)}).get("hesitation")
        if isinstance(hesitation, dict):
            hesitation = HesitationConfig.model_validate(hesitation)
        if hesitation is not None and not isinstance(hesitation, HesitationConfig):
            raise ValueError("hesitation must be a HesitationConfig, a dict of its fields, or a boolean")
        self.hesitation: HesitationConfig | None = hesitation if hesitation is not None and hesitation.enabled else None
        self._hesitator: Hesitator | None = None
        if self.hesitation is not None:
            self._hesitator = Hesitator(self.hesitation.rate, self.hesitation.openers, seed=self.hesitation.seed)
        # True until the first segment of a model step has been spoken: from
        # the start of the turn, and again once a tool boundary has gone by.
        self._turn_hesitation_due = False
        self._turn_hesitations = 0
        # ``id(record) -> (offset, chars)``: a sound that is in a segment
        # record's audio and not in its text.
        self._turn_tts_added: dict[int, tuple[int, int]] = {}
        self._hesitation_rewind: tuple[bool, str] | None = None
        # Reply languages already reported as having no openers.
        self._hesitation_unavailable: set[str | None] = set()
        # The caller's pace and mood slow the reply down (see ``timbal.voice.adaptive_tempo``).
        # ``_tempo_factor`` multiplies ``tts_tempo`` and is fixed when a turn starts.
        adaptive_tempo = coerce_adaptive_tempo(adaptive_tempo)
        if isinstance(adaptive_tempo, dict):
            adaptive_tempo = AdaptiveTempoConfig(**adaptive_tempo)
        self.adaptive_tempo: AdaptiveTempoConfig | None = (
            adaptive_tempo if adaptive_tempo is not None and adaptive_tempo.enabled else None
        )
        self._caller_pace: CallerPace | None = None
        if self.adaptive_tempo is not None:
            self._caller_pace = CallerPace(
                slowest=self.adaptive_tempo.slowest,
                slow_rate=self.adaptive_tempo.slow_rate,
                normal_rate=self.adaptive_tempo.normal_rate,
                upset_tempo=self.adaptive_tempo.upset_tempo,
                upset_turns=self.adaptive_tempo.upset_turns,
                upset_words=self.adaptive_tempo.upset_words,
            )
        self._tempo_factor = 1.0
        # ``MicActivity.speech_secs`` when the caller's last utterance was heard.
        self._utterance_speech_mark = 0.0
        self._turn_caller_rate: float | None = None
        # Listening sounds while the caller talks (see ``timbal.voice.backchannel``).
        backchannel = coerce_backchannel(backchannel)
        if isinstance(backchannel, dict):
            backchannel = BackchannelConfig(**backchannel)
        self.backchannel: BackchannelConfig | None = (
            backchannel if backchannel is not None and backchannel.enabled else None
        )
        self._backchanneler: Backchanneler | None = None
        if self.backchannel is not None:
            self._backchanneler = Backchanneler(
                self.backchannel.phrases,
                pause_secs=self.backchannel.pause_secs,
                min_speech_secs=self.backchannel.min_speech_secs,
                min_gap_secs=self.backchannel.min_gap_secs,
                max_per_turn=self.backchannel.max_per_turn,
                rate=self.backchannel.rate,
                long_speech_secs=self.backchannel.long_speech_secs,
                seed=self.backchannel.seed,
            )
        # The clips, by language key and phrase, and the task preparing each language's.
        self._backchannel_clips: dict[str, dict[str, bytes]] = {}
        self._backchannel_clip_tasks: dict[str, asyncio.Task[None]] = {}
        self._backchannel_task: asyncio.Task[None] | None = None
        # True while a listening sound is the only audio queued at the client:
        # that is not the assistant speaking (see ``_assistant_audio_playing``).
        self._backchannel_only = False
        self._backchannel_ends_at = 0.0
        # ``MicActivity.speech_secs`` at the last sound.
        self._backchannel_speech_mark = 0.0
        # Sounds said while the caller said what the current turn answers.
        self._turn_backchannels = 0
        # Counts ``interrupt()`` calls: a clip synthesized across one may be cut short.
        self._interrupt_serial = 0
        # The caller's talking and pausing from the mic level. Only built for
        # the behaviours that read it, and only for PCM16 mic audio.
        self._mic_activity: MicActivity | None = None
        # Laughs and sighs the model writes as ``[laughs]`` (see ``timbal.voice.audio_tags``):
        # performed by voices that can, taken out of the spoken text for the rest.
        audio_tags = coerce_audio_tags(audio_tags)
        if isinstance(audio_tags, dict):
            audio_tags = AudioTagsConfig(**audio_tags)
        self.audio_tags: AudioTagsConfig | None = audio_tags if audio_tags is not None and audio_tags.enabled else None
        self._audio_tag_policy: AudioTagPolicy | None = None
        if self.audio_tags is not None:
            self._audio_tag_policy = AudioTagPolicy(
                self.audio_tags.tags,
                max_per_reply=self.audio_tags.max_per_reply,
                rest_replies=self.audio_tags.rest_replies,
            )
        self._turn_audio_tags = 0
        self._audio_tags_rewind: tuple[int, int] | None = None
        # Spoken forms for terms the voice reads badly (see ``timbal.voice.pronunciation``):
        # in the text sent to the voice, never in the reply's own text.
        self.digit_readback_lengths = validate_digit_readback_lengths(digit_readback_lengths)
        self._turn_digit_language: str | None = None
        self.pronunciations = validate_pronunciations(pronunciations)
        self._pronouncer: Pronouncer | None = Pronouncer(self.pronunciations) if self.pronunciations else None
        # Audio counters when the current soft-timeout quiet window opened.
        self._soft_audio_baseline = 0
        self._soft_segments_baseline = 0
        # The turn's first tool call (when, and the latest tool's name): the
        # flow armed at turn start (``think_delay_secs``) waits on it too.
        self._turn_tool_seen = asyncio.Event()
        self._turn_tool_seen_at: float | None = None
        self._turn_tool_name: str | None = None
        # When the agent's tools started running with none before (None: none running), and the spans they ran
        # (start, end): a tool's wait is not the caller's silence (``UserIdleConfig.hangup_after_secs``).
        self._tools_busy_since: float | None = None
        self._tool_busy_spans: list[tuple[float, float]] = []
        # Set when a ``bridge_call`` reported that the agent is out of the call, or may be (``bridged``,
        # ``call_ended``, ``unresolved``): the agent says nothing more, and no turn starts.
        self._handover_status: str | None = None
        # The ready-made lines said this call, each once, by when it was last
        # said (oldest first), so the next turn picks one said long ago.
        self._filler_phrases_said: list[str] = []

        # Agent-speaks-first opener (see GreetingConfig). Spoken from run() at
        # t=0 instead of from a turn, so it lives entirely outside the turn
        # machinery: no RunContext, no agent memory (there is no prior run to
        # chain onto yet) — the first turn is told about it through a
        # system-prompt line instead. See _greeting_flow.
        self.greeting = coerce_greeting(greeting)
        self._greeting_agent: Agent | None = None
        self._greeting_task: asyncio.Task[None] | None = None
        self._greeting_text = ""
        # Set while the opener is *synthesizing*. Barge-in stays gated past
        # this — until the audio has actually drained — see
        # _greeting_holds_interrupt.
        self._greeting_speaking = False
        # The opener's speak task. Held separately from ``_tts_tail`` because a
        # reply cancelled behind the opener nulls the tail in its ``finally``,
        # and the next reply must still chain behind the opener rather than
        # interleave with it.
        self._greeting_speak_task: asyncio.Task[None] | None = None
        # The opener's ``_speak`` segment record (text, emitted_bytes), kept
        # live so a barge-in can map played bytes back to heard words and the
        # first turn can account for audio still queued ahead of its reply.
        self._greeting_record: list | None = None

        # User-idle re-engagement (see UserIdleConfig). A watchdog task started
        # from run(); speaks a prompt after ``timeout_secs`` of user silence
        # once the agent has drained, at most ``max_count`` times, and ends the
        # session after ``hangup_after_secs`` without a word from the user.
        self.user_idle: UserIdleConfig | None = (
            user_idle
            if isinstance(user_idle, UserIdleConfig) or user_idle is None
            else UserIdleConfig.model_validate(user_idle)
        )
        self._idle_agent: Agent | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._idle_prompt_count = 0
        self._idle_prompt_speaking = False
        # The prompt's ``[text, bytes]`` TTS record, its transcript entry and
        # the played-bytes origin it started from — what ``interrupt()`` needs
        # to rewrite the prompt to the heard prefix on barge-in. Kept apart from
        # the greeting's so the two never overwrite each other.
        self._idle_record: list | None = None
        self._idle_entry: TranscriptEntry | None = None
        self._idle_played_baseline = 0
        self._idle_since: float | None = None
        # Monotonic time of the last thing the user did (partial or commit).
        # Starts at run(); the hang-up clock is measured from here.
        self._last_user_activity_at: float | None = None
        # The opener's transcript entry, held by identity so a barge-in can
        # rewrite it to the heard prefix after later entries have piled on top.
        self._greeting_entry: TranscriptEntry | None = None

        # Telephony identity (rep_id, task, from/to/call_id). Not VoiceConfig —
        # leftover custom params that must survive turn-2 context forks via
        # the session bag. Do not pass these as agent(prompt=..., rep_id=...);
        # leftover kwargs leak into ``_llm._stream(**kwargs)``.
        self.call_context: dict[str, str] = dict(call_context or {})
        # The call_context fields each turn's system prompt shows. None: no
        # field (the whole bag stays in session data for a callable prompt).
        # It can hold tokens and caller-supplied text, so the server opts in.
        if isinstance(prompt_call_context_keys, str) or not all(
            isinstance(key, str) for key in prompt_call_context_keys or ()
        ):
            raise TypeError("prompt_call_context_keys must be a collection of strings")
        self.prompt_call_context_keys: tuple[str, ...] = tuple(prompt_call_context_keys or ())

        # Run id this call continues from (text → voice). Session identity, not
        # a voice knob: it says which conversation the caller is joining, so it
        # must come from whoever authorized the call (the dial / boot env), not
        # the browser hello. Applies to turn 1 only — from turn 2 on the
        # session's own ``_last_run_context`` chaining takes over unchanged.
        self.parent_run_id = parent_run_id.strip() if isinstance(parent_run_id, str) and parent_run_id.strip() else None

        self._event_queue: asyncio.Queue[VoiceSessionEvent | None] = asyncio.Queue()
        self._cancel_turn = asyncio.Event()
        self._current_turn_task: asyncio.Task | None = None
        self._is_speaking = False
        self._closed = False
        # ``end_call()``: waits for the goodbye to be heard, then (if
        # ``hangup_grace_secs`` / ``grace_secs`` say so) a quiet confirmation
        # window, then closes. Speech in that window cancels the hangup.
        self._end_call_task: asyncio.Task[None] | None = None
        self._end_call_commit_at: float = 0.0
        self._end_call_grace_secs: float = 0.0
        # The task in the slot now serves a commit_hangup that passed its gate: started bare, then kept by
        # ``end_call()`` for it. A caller answering the goodbye ("Alright.") then no longer takes it back.
        self._end_call_committed = False
        #: Hands this call to another number: ``await call_transferer(to)``, raising when the provider refuses.
        #: Set by the transport that can (the telephony bridge, with the provider's credentials in the
        #: environment); a host with its own credentials sets its own. ``None``: the call cannot be transferred.
        self.call_transferer: Callable[[str], Awaitable[None]] | None = None
        # ``transfer_call()``: where to, and the future that says how it went. The wait is ``end_call``'s.
        self._transfer_to: str | None = None
        self._transfer_outcome: asyncio.Future[CallTransferOutcome] | None = None
        # The transfer once it has been asked of the provider. Its outcome is then the provider's answer: the
        # carrier ends the media stream as it dials, and the ``close()`` that follows does not cancel the request.
        # Its deadline: ``TRANSFER_TIMEOUT_SECS``, brought forward to ``TRANSFER_CLOSE_GRACE_SECS`` by that close.
        self._transfer_request: asyncio.Task[None] | None = None
        self._transfer_deadline: asyncio.Timeout | None = None
        # ``on_close()``: each callback with the context it was registered in.
        self._close_callbacks: list[tuple[Callable[[], Any], contextvars.Context]] = []
        self._close_callbacks_due = False
        self._close_callbacks_runner: asyncio.Task[None] | None = None
        self._close_callback_tasks: set[asyncio.Task[None]] = set()
        # commit_hangup is in flight (or teardown was requested and not retracted).
        # An acknowledgement during that window is not a new request.
        # ``_settle_hangup_open`` closes it once neither is left.
        self._hangup_open = False
        # commit_hangup calls still waiting (a model may call the tool twice in one batch).
        self._hangup_commits = 0
        # True once commit_hangup has requested teardown. Later assistant text
        # in this turn is not spoken: the farewell already went out.
        self._hangup_committed = False
        # commit_hangup ran at least once, or refused a farewell phrase only for
        # answering a question. A later clear goodbye may re-arm even if that
        # attempt was cancelled. A call that never tried does not.
        self._hangup_attempted = False
        # This turn's commit_hangup returned false on a real retract. The
        # caller's original "bye" must not hang up again at the end of the turn.
        self._hangup_retracted = False
        self._hangup_filler_blocked = False
        # Set once this turn ends the call (commit_hangup past its gate, end_call, transfer_call): a tool beat
        # waiting ends. A fresh one when the caller takes it back (``_take_back_call_ending``).
        self._turn_call_ending = asyncio.Event()
        # The call ending that cut a tool beat short, and the turn it cut: taken back, the turn gets the rest.
        self._turn_beat_cut: tuple[asyncio.Event, asyncio.Task | None] | None = None
        self._hangup_farewell_text = ""
        self._hangup_ignored_text = ""
        #: STT/TTS connections opened (``prepare()``), so ``run()`` skips them.
        self._prepared = False
        self._held_user_text: str | None = None
        self._held_user_segment = ""  # provider words that ended this hold, even through ignored commits
        self._hold_task: asyncio.Task | None = None
        self._hold_armed_timeout_secs: float | None = None
        # The held text whose hold may end early when a streaming audio model reads the pause as done (None: no
        # release). Kept as the text, not a flag, so it never carries over to a fragment held some other way.
        self._hold_release_for: str | None = None
        # Since when the caller must have been quiet for that hold to end early: when its fragment ended.
        self._hold_quiet_since = 0.0
        self._hold_partial_since = 0.0  # and with no new words captioned after this (the commit it held)
        self._hold_more_words = False  # a later repeat of the held words must not erase a continuation
        # The last commit of the caller's words (not a replay of words already taken) and when it came: new words
        # since a held fragment stop its early release.
        self._caller_commit_at = 0.0
        self._caller_commit_text = ""
        self._empty_commit_at = 0.0  # the last empty commit: it answers a commit request as much as a full one
        self._hold_deadline = 0.0  # when the hold armed last expires, before any extension for resumed speech
        # What the hold armed last measures resumed speech from, and the VAD extension it has used: a hold that
        # continues after a dropped commit keeps both.
        self._hold_anchor = 0.0
        self._hold_vad_extended_secs = 0.0
        # Serializes interrupt + _begin_user_turn. Speech commits run on the
        # STT loop (one at a time); taps arrive as fire-and-forget tasks and
        # would otherwise both pass interrupt() and orphan the first turn.
        self._user_turn_lock = asyncio.Lock()

        # Tracks the RunContext from the last completed turn so the agent's
        # __call__ auto-chains parent_id for multi-turn memory.
        self._last_run_context: RunContext | None = None

        # Event turns (see notify()). announce_background_results is the default
        # for finished background tasks (a tool's background_announce wins);
        # events default to when_idle. client_events lets transports pass on
        # the caller device's notify frames.
        self.announce_background_results = announce_background_results
        self.client_events = client_events
        self._scheduler = SessionScheduler(
            channel=self,
            completions="when_idle" if announce_background_results else "silent",
            events="when_idle",
            on_busy=on_busy,
            can_interrupt=True,
            # Work posted between turns (report_progress, post_session_event) has no notify() to start the watcher.
            on_work=self._watch_for_event_turns,
            # A chat open on the conversation lends it to the call while it is live, and answers what is typed.
            borrows=True,
            user_messages=False,
        )
        self._event_task: asyncio.Task[None] | None = None
        # The in-flight turn's run, from its first event until the turn ends.
        self._turn_run_context: RunContext | None = None
        # A store notify() made before any turn had a run to hang it on; the
        # first turn's run adopts it.
        self._unbound_store: BackgroundTaskStore | None = None
        self._turn_is_event = False
        # The in-flight turn's run asked the caller (an approval, ask_user): it ends parked on them.
        self._turn_asked_caller = False
        # What every turn starts from: call identity seeded, this session
        # current. Snapshotted in run() because turns are also started by code
        # outside the session (notify, taps), whose context must not leak in.
        self._session_context: contextvars.Context | None = None
        self._current_session_token: contextvars.Token | None = None

        # Assistant text accumulated during the in-flight turn (for STT echo suppression).
        self._turn_assistant_text: str = ""
        self._turn_iteration_prefix = ""
        self._turn_completed_replies: list[tuple[Message, str]] = []
        self._turn_memory_baseline = 0
        self._turn_tts_boundary_chars = 0
        # Last time the assistant was observed speaking, for the echo grace window.
        # Sampled rather than hooked because `_assistant_active` is derived from
        # playback draining, which has no event to hang a callback on. Every partial
        # and commit samples it, and echo is exactly what produces partials, so the
        # reading is dense when it matters. A stale sample can only over-state the
        # elapsed time and close the window early, which is the safe direction.
        self._last_assistant_active_at: float = 0.0

        # User text for the in-flight turn.  Streaming STT (e.g. ElevenLabs VAD) often
        # emits a second ``committed_transcript`` that extends the first; without this,
        # we treat it as barge-in and cancel the agent mid-reply.
        self._active_turn_user_text: str = ""
        self._turn_started_at: float = 0.0
        self._last_commit_at: float = 0.0
        # The last commit the session took as caller speech (a turn, a hold). ``_last_commit_at`` also moves
        # for one it dropped (an acknowledgement over the reply, an echo, a late twin), whose words are kept
        # in ``_dropped_commit_text``: they are in no transcript row.
        self._taken_commit_at: float = 0.0
        self._taken_commit_segment = ""
        self._dropped_commit_text = ""
        self._partials_since_last_commit: int = 0
        self._last_partial_at: float = 0.0
        self._partial_words_at: float = 0.0
        # Latest non-empty STT partial text — fed to the VAD endpointer's
        # optional text_score so a mid-thought hedge can bump the delay even
        # before the provider commits.
        self._latest_partial_text: str = ""
        # A pending HOLD must not expire while the user is audibly mid-utterance
        # (recent STT partial): the upcoming commit merges with / supersedes the
        # hold. Must exceed the STT VAD silence threshold (~1.2s default) so the
        # commit always lands before the extended expiry re-fires.
        self._hold_partial_grace_secs = 2.0
        # When the last STT commit event arrived. Anchors the hold-expiry
        # extension: only partials *newer* than the commit mean the user
        # resumed speaking — the committed fragment's own trailing partial
        # refinements must not stretch the hold.
        self._commit_event_at: float = 0.0
        # Committed STT utterances currently in ``_handle_committed`` (awaiting
        # ``turn_detector.on_committed`` or starting the turn).
        self._commits_in_flight: int = 0
        # Watchdog for transcripts the provider never commits: STT can emit a
        # partial (e.g. quiet speech ducked by AEC during assistant playback)
        # whose VAD never registers an utterance — no commit ever fires and the
        # words hang as a "…" caption forever. After this much silence past the
        # last partial (comfortably beyond the provider's ~1.2s debounce, so it
        # only fires when the provider clearly won't), force ``stt.commit()``.
        self._stale_partial_commit_secs = 2.5
        self._stale_partial_poll_secs = 0.5
        self._stale_commit_sent_at = 0.0
        # Last value ``_event_stamp`` handed out (caller events are ordered by their stamps).
        self._last_event_stamp = 0.0
        # Words of a commit we already handled (ignored ack, noise). The
        # stranded-partial watchdog must not turn that same caption into a
        # later turn. Cleared when a different utterance arrives.
        self._consumed_utterance = ""
        self._consumed_utterance_at = 0.0

        # Serial TTS runs off the agent ``async for`` critical path so we keep pulling
        # LLM/Agent events (and emit trace OUTPUT) while audio still synthesizes.
        self._tts_tail: asyncio.Task | None = None
        self._tts_tasks: set[asyncio.Task] = set()
        # Concatenation of all strings passed to ``_schedule_tts`` this turn (OUTPUT tail catch-up).
        self._turn_tts_scheduled_text: str = ""
        # Streaming TTS (providers with ``open_stream``): one context per reply,
        # fed incrementally, drained by one pump task. ``None`` → per-segment
        # ``synthesize`` fallback.
        self._turn_tts_stream: TTSStream | None = None
        self._turn_tts_pump: asyncio.Task | None = None
        self._turn_stream_record: list | None = None

        # Per-turn playback accounting for interruption truncation: played bytes
        # at turn start, spoken (text, bytes) records per TTS segment, and the
        # heard-bytes snapshot captured by interrupt() before the buffer clears.
        self._turn_played_baseline = 0
        self._turn_tts_segment_records: list[list] = []
        self._turn_heard_bytes: int | None = None
        self._last_interruption_heard_text: str | None = None
        # The transcript entry that holds what was heard of a reply the caller cut, and the reply as generated.
        self._cut_line: tuple[TranscriptEntry, str] | None = None
        # True between a turn's normal completion and the next turn start; a
        # barge-in in that window must truncate the already-committed entry.
        self._turn_finalized_ok = False

        # Per-tool barge-in (see ``_interruptions_suppressed``). Reset each turn.
        self._turn_tool_call_ids: set[str] = set()
        self._turn_open_tools: dict[str, int] = {}
        self._turn_unmatched_arms: dict[str, int] = {}
        self._turn_tool_batch_inflight = 0
        self._turn_tool_batch_mode = "allow"
        # Latched once a disable_during_tool_and_turn tool finishes, until this
        # turn's playback ends. A tool that paused (approval / ask_user) has not
        # finished: the turn that resumes it runs it again, sees its START and
        # OUTPUT, and latches the reply the caller hears after answering.
        self._turn_uninterruptible_reply = False
        # Caller speech accepted while barge-in was suppressed. Opens the next
        # turn once the protected tool and (if latched) its reply have played.
        self._deferred_user_text = ""
        self._deferred_user_segment = ""
        self._deferred_turn_task: asyncio.Task[None] | None = None

        # -- Session recording --------------------------------------------------
        self._transcript: list[TranscriptEntry] = []
        self._record_audio = record_audio
        self._input_audio_chunks: list[bytes] = []
        self._output_audio_chunks: list[bytes] = []
        # Persistent call recording (MP3 + manifest; see voice/recording.py).
        # Distinct from the in-memory record_audio seam above.
        self._session_id = session_id or uuid7(as_type="hex")
        self._recorder = recorder
        #: Wall-clock session start (set when run() begins); transcript offsets
        #: in the recording manifest and session_transcript are relative to it.
        self.started_at: float | None = None
        #: Resolved identity (model, stt, transport, ...) a transport may attach
        #: for the recording manifest.
        self.recording_meta: dict[str, Any] | None = None

        # -- Per-turn latency metrics (time.monotonic stamps) --------------------
        self._metrics: list[TurnMetrics] = []
        self._turn_index = 0
        self._turn_eou_at = 0.0
        self._turn_first_token_at: float | None = None
        self._turn_first_audio_at: float | None = None
        self._turn_llm_done_at: float | None = None
        self._turn_tts_started_at: float | None = None
        self._turn_tts_ended_at: float | None = None
        self._turn_tts_segments = 0
        self._turn_audio_bytes = 0

    # -- Public: session recording ------------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @session_id.setter
    def session_id(self, value: str) -> None:
        """Pin identity. Retargets an already-opened recorder onto ``{id}.mp3``.

        Only valid before any audio has been recorded (a host's
        ``on_session_built`` hook is the intended caller). Raises rather than
        half-applying: the recording file stem, the manifest ``session_id``
        and the platform upload path must all be the same string, so a pin
        that cannot be carried onto the file is refused and the previous id
        stays in force. Ids follow the platform contract ``[A-Za-z0-9_-]{1,128}``.
        """
        if not isinstance(value, str) or not _SESSION_ID_RE.fullmatch(value):
            raise ValueError(f"session_id must match [A-Za-z0-9_-]{{1,128}}, got {value!r}")
        recorder = self._recorder
        if recorder is not None:
            current = recorder.audio_path
            if current.stem != value:
                # Raises on a closed/failed recorder, after audio, or on a
                # failed reopen — in all cases the recorder is left as it was.
                recorder.retarget(current.with_name(f"{value}{current.suffix}"))
        self._session_id = value

    @property
    def transcript(self) -> list[TranscriptEntry]:
        """Ordered transcript of committed user/assistant text for this session."""
        return list(self._transcript)

    @property
    def metrics(self) -> list[TurnMetrics]:
        """Per-turn latency metrics accumulated this session (one entry per turn attempt)."""
        return list(self._metrics)

    @property
    def input_audio(self) -> bytes:
        """Raw PCM of mic input (empty when ``record_audio=False``)."""
        return b"".join(self._input_audio_chunks)

    @property
    def output_audio(self) -> bytes:
        """Raw PCM of TTS output (empty when ``record_audio=False``)."""
        return b"".join(self._output_audio_chunks)

    # -- Playback tracking --------------------------------------------------

    @property
    def _assistant_audio_playing(self) -> bool:
        """True if the client likely still has queued audio of the assistant's to play.

        A listening sound ("ajá") is not the assistant speaking: the caller who
        goes on talking over it interrupts nothing, and what they say is not
        an answer to it.
        """
        return self.playback.is_playing and not self._backchannel_only

    @property
    def _assistant_active(self) -> bool:
        """True if the agent is generating OR audio is still playing in the browser."""
        return self._is_speaking or self._assistant_audio_playing

    def _assistant_heard_speaking(self) -> bool:
        """The assistant is speaking as the caller hears it.

        An unconfirmed speculative reply is silence: its audio is held until the caller's words are final, so a
        "sí" to the question they just heard is an answer to it, not a backchannel over the agent. So is a discarded
        one whose task is still unwinding: its audio went with it.
        """
        hold = self._audio_hold
        return self._assistant_audio_playing or (self._is_speaking and (hold is None or hold.released))

    # -- Public API ---------------------------------------------------------

    async def submit_user_text(
        self,
        text: str,
        *,
        interaction_id: str | None = None,
        run_id: str | None = None,
    ) -> bool:
        """Start a user turn as if STT committed ``text``.

        The LiveKit / WS ``interaction_answer`` path (tap an ``ask_user``
        option) lands here so it shares interrupt + turn-begin with speech.
        A runnable that implements ``answer_interaction`` can bind the
        value to the exact parked id; otherwise the text is the utterance.

        Returns whether the text was accepted. A turn starts immediately, or the
        words are kept for the next turn when a tool is blocking barge-in.
        """
        text = (text or "").strip()
        if self._closed or not text:
            return False
        if self.started_at is None:
            logger.info("interaction_answer_dropped", reason="session_not_started")
            return False
        answer = getattr(self.agent, "answer_interaction", None)
        if callable(answer) and interaction_id:
            answer(interaction_id=interaction_id, value=text, run_id=run_id)
        async with self._user_turn_lock:
            if self._closed:
                return False
            # Same disarm as a real STT accept — a pending HOLD expiry would
            # otherwise interrupt() this tap and start a turn on leftover speech.
            self._cancel_hold()
            self._held_user_text = None
            self._hold_armed_timeout_secs = None
            if self._interruptions_suppressed():
                # A tap during a protected tool is caller speech, not a forced cut.
                self._defer_user_speech(text)
                return True
            # Cutting the reply finishes the call's turn: hold the session until the caller's starts.
            with self._scheduler.holding():
                await self.interrupt()
                text = self._take_deferred_prefix(text)
                if self._closed:
                    return False
                self._cancel_turn.clear()
                await self._begin_user_turn(text, replace_user_entry=False)
            return True

    async def notify(
        self,
        text: str,
        *,
        key: str | None = None,
        source: SessionEventSource = "app",
        announce: Announce | None = None,
    ) -> SessionEvent:
        """Tell the agent something happened, so it can speak up without waiting for the caller.

        ``text`` is a note for the model ("Background task 'report' finished:
        …"), not something the caller said. It reaches the model as a runtime
        message that stays in memory for later turns, never enters the
        transcript, and the model may decide nothing is worth saying. Events
        go to the conversation's session, so a later text turn continuing it
        receives any the call did not deliver.

        Returns the event's receipt as soon as it is queued, without waiting
        for a turn: ``await event.settled()`` is ``"delivered"`` once a turn's
        run has it (``event.run_id``), or ``"superseded"`` when a later event
        with the same ``key`` replaced it first.

        ``announce`` (default ``"when_idle"``): ``when_idle`` gets a turn of
        its own once the line is quiet — no turn running, the agent's audio
        finished playing, no greeting or idle prompt pending, no caller
        fragment held, no recent partial or commit, local VAD silent — and
        never interrupts; if the caller speaks first, it reaches the model with
        their turn instead, ahead of what they said. ``silent`` only reaches
        the next turn. ``interrupt`` cuts in at once like a barge-in (a held
        caller fragment is dropped). Events waiting together share one turn.
        While the last run is parked on the caller (``ask_user``, an approval)
        no event turn starts.

        ``source="client"`` is for text the caller's device sent (transport
        ``notify`` frames): refused unless the session has ``client_events``,
        never allowed to ``interrupt``, screened by the agent's input
        guardrails, and labelled for the model as information rather than
        instructions. Call on the session's event loop.
        """
        if self._closed:
            raise RuntimeError("The call has ended.")
        records: list[Any] = []
        if source == "client":
            if not self.client_events:
                raise PermissionError("This session does not accept events from the caller's device.")
            if announce == "interrupt":
                raise PermissionError("Events from the caller's device cannot interrupt.")
            text, records = await self._screen_client_event(text)
            if self._closed:
                # Hung up during screening: cleanup already let go of the store and forgot it.
                raise RuntimeError("The call has ended.")
        store = self._session_store(create=True)
        event = store.post_event(text, key=key, source=source, announce=announce)
        event.guardrails = records
        logger.info(
            "voice_event_posted",
            event_id=event.id,
            key=event.key,
            source=source,
            announce=announce,
            pending=len(store.pending_events()),
            text_preview=event.text[:120],
        )
        self._ensure_event_watch()
        return event

    def end_call(self, *, grace_secs: float | None = None) -> None:
        """Hang up once what the agent is saying has been heard.

        For an agent that ends the call itself, from a tool it calls with its
        goodbye: the turn that asked finishes, its audio plays out, and the
        session closes as when the caller hangs up. The caller saying anything
        new first keeps the call up. Calling it again changes nothing.

        ``grace_secs`` overrides :attr:`hangup_grace_secs` for this request.
        ``None`` uses the session value. ``0`` hangs up as soon as the goodbye
        has been heard. A positive value waits that many quiet seconds afterwards;
        any further caller speech in the window cancels the hangup.
        """
        if self._closed:
            return
        if (
            self._end_call_task is not None
            and not self._end_call_task.done()
            and (self._last_commit_at <= self._end_call_commit_at or self._transfer_to is not None)
        ):
            # Also while a transfer waits: the caller was told they are being put through, and a model
            # that answers their "thanks, bye" with a hangup tool must not drop them instead.
            if self._hangup_committed:
                # commit_hangup passed its gate and keeps this task (started by a bare ``end_call()``): it now waits
                # as commit_hangup's own would. An acknowledgement of the goodbye, swallowed as no turn, is not a
                # retraction, and the quiet window commit_hangup already waited out is not opened again (the task
                # has not opened its own: it waits while the turn running commit_hangup is alive).
                kept_grace = None if grace_secs is None else normalize_hangup_grace_secs(grace_secs)
                self._end_call_committed = True
                if kept_grace is not None:
                    self._end_call_grace_secs = min(self._end_call_grace_secs, kept_grace)
            return
        # Resolve before touching the in-flight task so a bad override leaves it alone.
        grace = self.hangup_grace_secs if grace_secs is None else normalize_hangup_grace_secs(grace_secs)
        self._stop_end_call()
        self._turn_call_ending.set()
        self._end_call_commit_at = self._last_commit_at
        self._end_call_grace_secs = grace
        baseline = max(self._last_commit_at, self._last_partial_at if self._turn_is_event else 0.0)
        logger.info("end_call_requested", grace_secs=grace)
        self._end_call_task = self._spawn_session_task(
            self._end_call_when_heard(baseline, committed=self._hangup_committed, ending=self._turn_call_ending),
            name="voice-end-call",
        )

    @property
    def can_transfer(self) -> bool:
        """Whether :meth:`transfer_call` can hand this call to another number.

        True on a phone call whose transport knows how (``call_transferer``):
        the telephony bridge sets it when the provider's API credentials are
        in the environment. False on a web call.
        """
        return self.call_transferer is not None and not self._closed

    def transfer_call(self, to: str) -> asyncio.Future[CallTransferOutcome]:
        """Hand the call to another number once what the agent is saying has been heard.

        For an agent that passes the caller on to a person, from the tool it
        calls with its "I'll put you through". As with :meth:`end_call`, the
        turn that asked finishes and its audio plays out. Then the call's
        transport transfers it and the session closes. A new request from the
        caller before that ("wait, one more thing") keeps the call with the
        agent. A short acknowledgement or a goodbye does not, and neither does
        :meth:`end_call`: the caller was told they are being put through.

        ``to`` is what the provider dials: a phone number in E.164
        (``"+34931234567"``) or a ``sip:`` address.

        Returns at once. The future always settles, with how it went:
        ``"transferred"``; ``"failed"``, the provider refused or did not answer
        within :attr:`TRANSFER_TIMEOUT_SECS` (logged as ``call_transfer_failed``)
        and the call stays with the agent, who has said it would be put
        through, so say otherwise or hang up; ``"cancelled"``, the caller asked
        for something else first; ``"closed"``, the call ended first. Once the
        provider has been asked, its answer is the outcome: the carrier ending
        the media stream as it dials, and the session closing on that, do not
        cancel the request. From that close the request has
        :attr:`TRANSFER_CLOSE_GRACE_SECS` left to be answered; past it, it is
        cancelled and the outcome is ``"closed"``. Calling it again while one
        waits for playback changes the number and returns the same future.
        Once the request has been sent, a different destination raises
        ``RuntimeError``. The same destination still returns the original future.

        Raises ``RuntimeError`` on a call that cannot be transferred
        (:attr:`can_transfer`), and ``ValueError`` for an empty ``to``.
        """
        target = to.strip() if isinstance(to, str) else ""
        if not target:
            raise ValueError("transfer_call needs the number or SIP address to transfer to")
        if self._closed:
            done: asyncio.Future[CallTransferOutcome] = asyncio.get_running_loop().create_future()
            done.set_result("closed")
            return done
        if self.call_transferer is None:
            raise RuntimeError(
                "This call cannot be transferred: its transport set no call_transferer. The telephony bridge "
                "sets one when the provider's API credentials are in the environment (TELNYX_API_KEY; "
                "TWILIO_AUTH_TOKEN with the account SID)."
            )
        if self._transfer_outcome is not None and self._end_call_task is not None and not self._end_call_task.done():
            if self._transfer_request is not None and target != self._transfer_to:
                raise RuntimeError("The transfer has already been dispatched to a different destination.")
            self._transfer_to = target
            return self._transfer_outcome
        self._stop_end_call()
        self._turn_call_ending.set()
        outcome: asyncio.Future[CallTransferOutcome] = asyncio.get_running_loop().create_future()
        self._transfer_to, self._transfer_outcome = target, outcome
        self._end_call_commit_at = self._last_commit_at
        # No quiet window of its own: a hangup's is there to catch "wait" after a goodbye, and that retraction
        # is read from the caller's words here (``committed``), not from any sound in a window.
        self._end_call_grace_secs = 0.0
        baseline = max(self._last_commit_at, self._last_partial_at if self._turn_is_event else 0.0)
        logger.info("call_transfer_requested", to=target)
        self._end_call_task = self._spawn_session_task(
            self._end_call_when_heard(baseline, committed=True, ending=self._turn_call_ending),
            name="voice-transfer-call",
        )
        return outcome

    def _settle_transfer(self, outcome: CallTransferOutcome) -> None:
        """Answer the pending transfer's future, once, and forget the transfer."""
        future, self._transfer_to, self._transfer_outcome = self._transfer_outcome, None, None
        if future is not None and not future.done():
            future.set_result(outcome)

    def _settle_unsent_transfer(self) -> None:
        """The wait for the transfer ended: the caller asked for something else, or the call ended.

        A request already sent answers for itself, within ``TRANSFER_CLOSE_GRACE_SECS`` from now.
        """
        if self._transfer_request is None:
            self._settle_transfer("closed" if self._closed else "cancelled")
            return
        deadline = self._transfer_deadline
        if deadline is None:
            return  # not started yet: it sees ``_closed`` when it does
        when = asyncio.get_running_loop().time() + self.TRANSFER_CLOSE_GRACE_SECS
        current = deadline.when()
        if current is None or when < current:
            deadline.reschedule(when)

    async def _hang_up_or_transfer(self) -> None:
        """What ``end_call`` / ``transfer_call`` asked for, now that it has been heard."""
        to, transferer = self._transfer_to, self.call_transferer
        if to is None:
            await self.close()
            return
        # A task of its own: the provider dials, the carrier ends the media stream, and the transport closes the
        # session while the request is still out. That close cancels this wait, not the request.
        request = asyncio.get_running_loop().create_task(
            self._send_transfer(to, transferer), name="voice-transfer-request"
        )
        self._transfer_request = request
        await asyncio.shield(request)

    async def _send_transfer(self, to: str, transferer: Callable[[str], Awaitable[None]] | None) -> None:
        outcome: CallTransferOutcome
        try:
            if transferer is None:
                raise RuntimeError("the transport no longer has a call_transferer")
            bound = self.TRANSFER_CLOSE_GRACE_SECS if self._closed else self.TRANSFER_TIMEOUT_SECS
            # A provider that never answers (or a host's transferer that never returns) is a refusal at the bound.
            async with asyncio.timeout(bound) as deadline:
                self._transfer_deadline = deadline
                await transferer(to)
        except Exception as e:  # noqa: BLE001 - a refused transfer must not end the call
            logger.warning("call_transfer_failed", to=to, error=str(e), error_type=type(e).__name__)
            # A call that ended meanwhile ended first, whatever the provider said about it.
            outcome = "closed" if self._closed else "failed"
        except BaseException:
            outcome = "closed" if self._closed else "cancelled"
            raise
        else:
            logger.info("call_transferred", to=to)
            outcome = "transferred"
        finally:
            self._transfer_request = self._transfer_deadline = None
            self._settle_transfer(outcome)
        # The agent's part is over. A provider that keeps the stream open after the transfer would
        # otherwise have it listening to, and answering, the caller and the person who took the call.
        if outcome == "transferred":
            await self.close()

    async def wait_until_heard(self) -> bool:
        """Wait until what the agent is saying has been heard.

        The turn in flight finishes and its audio plays out; an opener or an
        idle prompt counts as well. True then. False when the caller spoke
        or cut it off first, when the call closed, or when the audio had not
        drained after ``END_CALL_MAX_WAIT_SECS``.

        Await it from a task of your own. A tool is part of the turn this
        waits for: awaited inside one it can only return False, at the cap.
        To hang up or transfer afterwards use :meth:`end_call` and
        :meth:`transfer_call`, which wait the same way.
        """
        # Commits the session takes. One it drops (a «vale» over the reply) is not the caller taking the floor.
        commit_at, interrupts = self._taken_commit_at, self._interrupt_serial
        give_up_at = time.monotonic() + self.END_CALL_MAX_WAIT_SECS

        def cut() -> bool:
            return self._closed or self._taken_commit_at > commit_at or self._interrupt_serial != interrupts

        while not cut():
            if self._end_call_output_busy():
                if time.monotonic() >= give_up_at:
                    return False
                await asyncio.sleep(0.05)
                continue
            # The tracker estimates playback; the last words may still be on the wire.
            await asyncio.sleep(self.END_CALL_TAIL_SECS)
            if not self._end_call_output_busy():
                return not cut()
        return False

    def _hangup_audio_pending(self) -> bool:
        """Goodbye audio still going out. Ignores the turn task.

        A tool awaiting :meth:`commit_hangup` *is* the turn task, and
        ``_is_speaking`` stays set for that whole turn: counting either would
        wait for the cap and call a silent turn's goodbye heard. Synthesis,
        audio held for a speculative turn, and playback are the goodbye.
        LiveKit's EndCallTool waits on the speech handle the same way, not on
        the tool task itself.
        """
        if self._tts_tasks or self.playback.is_playing:
            return True
        hold = self._audio_hold
        if hold is not None and hold.chunks and not hold.discarded:
            return True
        if self._greeting_speaking or self._idle_prompt_speaking or self._greeting_pending_bytes() > 0:
            return True
        return self._greeting_task is not None and not self._greeting_task.done()

    def _hangup_intrusion_text(self, baseline: float) -> str | None:
        """Caller text newer than ``baseline``, or None when nothing new arrived.

        ``""`` means a commit moved and we have no words for it. That still
        retracts: a timestamp with no transcript is the old "any commit" case.
        Echo of the goodbye does not count.
        """
        partial = (self._latest_partial_text or "").strip()
        partial_new = bool(
            partial
            and self._last_partial_at > baseline
            and not _likely_stt_echo(partial, self._hangup_echo_reference())
        )
        if partial_new and (self._last_commit_at <= baseline or self._last_partial_at >= self._last_commit_at):
            return partial
        if self._last_commit_at <= baseline:
            return None
        dropped = self._dropped_commit_text
        if dropped and self._taken_commit_at <= baseline:
            # Every commit since ``baseline`` is one the session dropped, so the last transcript row is from
            # before it: the caller's «vale» over "I'll put you through" read as the request that had asked
            # for the transfer, and took it back. The dropped words are what was said. A late twin of that
            # last row is not something new.
            last = next((e.text for e in reversed(self._transcript) if e.role == "user" and (e.text or "").strip()), "")
            if _likely_stt_echo(dropped, self._hangup_echo_reference()):
                return None
            if last and _is_same_user_utterance_refinement(last, dropped):
                return None
            return dropped
        held = (self._held_user_text or "").strip()
        if held and not _likely_stt_echo(held, self._hangup_echo_reference()):
            return held
        for entry in reversed(self._transcript):
            if entry.role == "user" and (entry.text or "").strip():
                text = entry.text.strip()
                if _likely_stt_echo(text, self._hangup_echo_reference()):
                    return None
                return text
        return ""

    def _caller_retracted_since(self, commit_at: float) -> bool:
        """New caller speech after ``commit_at`` that keeps the call up.

        A later commit, or a partial that is not an echo of the goodbye.
        A short acknowledgement ("Alright.") or another goodbye is not a
        retract: it is the caller answering the farewell, not taking it back.
        "Wait" and any other request still are.
        """
        text = self._hangup_intrusion_text(commit_at)
        if text is None:
            return False
        # "Al" / "All" / "Alri" are Flux partials of "Alright.", not a retract.
        # The next partial either finishes the ack or diverges ("wait", "what").
        if not _answers_farewell(text, self._hangup_line()):
            return True
        if text != self._hangup_ignored_text and _hangup_utterance_kind(text) != "pending":
            self._hangup_ignored_text = text
            logger.info("end_call_caller_ack", phase="commit_hangup", text_preview=text[:80])
        return False

    def _mark_hangup_retracted(self) -> None:
        self._hangup_open = False
        self._hangup_retracted = True

    def _turn_reply_spoken(self) -> bool:
        """The model already produced reply text this turn. Filler does not count."""
        return bool((self._turn_assistant_text or "").strip() or (self._turn_tts_scheduled_text or "").strip())

    async def _speak_hangup_farewell(self) -> None:
        """One short goodbye when the model called hangup without speaking.

        The two-phase wait is "play the goodbye, then the quiet window". A tool
        call with no preceding text has nothing to play, so the session says it.
        """
        if self._closed or self._hangup_farewell_text:
            return
        phrase = _hangup_farewell_phrase(self._own_line_language())
        self._hangup_farewell_text = phrase
        self._turn_assistant_text = f"{self._turn_assistant_text} {phrase}".strip()
        logger.info("hangup_farewell", phrase=phrase)
        await self._emit(AgentTextDelta(text=phrase))
        await self._speak(phrase)
        if not any(entry.role == "assistant" and entry.text == phrase for entry in self._transcript):
            self._transcript.append(TranscriptEntry(role="assistant", text=phrase))

    async def _ensure_hangup_farewell(self) -> None:
        if self._turn_reply_spoken() or self._hangup_farewell_text:
            return
        await self._speak_hangup_farewell()

    def _block_hangup_filler(self) -> None:
        """Stop a waiting or in-flight filler. A hangup is not a slow lookup."""
        self._hangup_filler_blocked = True
        task = self._turn_filler_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def commit_hangup(self) -> bool:
        """Perform the hangup only if the caller stays quiet through the grace window.

        LiveKit's EndCallTool waits until the goodbye speech handle has played,
        then shuts down; speech during that wait keeps the call up. Pipecat
        does not commit an irreversible tool on an early turn. With
        ``hangup_grace_secs`` unset or 0 this still speaks a missing farewell,
        then calls :meth:`end_call` and returns True. It is not the same as
        calling :meth:`end_call` alone. With a window, the goodbye plays out,
        then that many quiet seconds pass, and only then is teardown requested.
        A new request in that span ("wait", "one more thing") returns False
        and does not call :meth:`end_call`. A short acknowledgement, another
        goodbye, or a partial that is still growing into one does not.

        If this turn has not spoken yet, a short farewell is spoken first and
        the wait applies to that audio. Soft-timeout filler is cancelled so it
        cannot talk over the goodbye. When no goodbye had played by the end of
        the window (the farewell could not be spoken), teardown is requested
        with the same window, which opens after whatever the turn says next.

        Await this from the hangup tool *before* treating the hangup as done.
        The tool's own side effects belong after a True result.
        """
        if self._closed:
            return False
        # Even a refused attempt lets a later clear goodbye end the call.
        self._hangup_attempted = True
        # The model decides to call this. Thanks, "vamos", and a new question
        # are not a goodbye, even when the transcript is wrong. A clear goodbye
        # still proceeds. An empty turn (tests, no caller text yet) is unchanged.
        caller = (self._active_turn_user_text or "").strip()
        asked = self._line_before_caller()
        if caller and not _caller_ends_call(caller, asked):
            answered = _farewell_phrase_answers(caller, asked)
            reason = "answers_question" if answered else "not_a_goodbye"
            logger.info("end_call_refused", reason=reason, text_preview=caller[:80])
            return False
        self._hangup_open = True
        self._hangup_commits += 1
        self._block_hangup_filler()
        ending = self._turn_call_ending
        ending.set()
        committed = False
        try:
            committed = await self._commit_hangup_past_gate()
        except asyncio.CancelledError:
            # Cut before the hangup was committed: the caller barged in on the goodbye, a timeout, or the call closed.
            logger.info("end_call_cancelled", reason="cancelled")
            raise
        finally:
            self._hangup_commits -= 1
            if not committed and not self._call_ending_task_live():
                self._take_back_call_ending(ending)
            self._settle_hangup_open()
        return committed

    def _settle_hangup_open(self) -> None:
        """Close the hangup window once nothing is left to carry it out.

        Open only while a ``commit_hangup`` waits or the teardown it requested runs. Left open past both (a turn
        cancelled mid-wait, a teardown the caller took back), it would take the caller's next "bye" or "okay" for an
        answer to a goodbye no one is acting on: no turn, no hangup, a silent line.
        """
        if not self._hangup_commits and not self._call_ending_task_live():
            self._hangup_open = False

    def _call_ending_task_live(self) -> bool:
        """A teardown or transfer this turn started elsewhere (``end_call``, ``transfer_call``) is under way."""
        return self._end_call_task is not None and not self._end_call_task.done()

    def _take_back_call_ending(self, ending: asyncio.Event) -> None:
        """The turn no longer ends the call (``ending`` was its event): its tool beats wait again.

        A beat the ending cut short is owed while the turn that cut it runs: the rest of it is queued ahead of
        the step after the tool, as :meth:`_await_tool_beat` would have waited.
        """
        if self._turn_call_ending is not ending:
            return
        self._turn_call_ending = asyncio.Event()
        cut, self._turn_beat_cut = self._turn_beat_cut, None
        turn = self._current_turn_task
        if cut is None or cut != (ending, turn) or turn is None or turn.done() or self._cancel_turn.is_set():
            return
        prev = self._tts_tail

        async def owed() -> None:
            await self._await_tts_predecessor(prev)
            if not self._cancel_turn.is_set():
                await self._await_tool_beat()

        task = asyncio.create_task(owed())
        self._tts_tasks.add(task)
        task.add_done_callback(lambda done: self._tts_tasks.discard(done))
        self._tts_tail = task

    async def _commit_hangup_past_gate(self) -> bool:
        """``commit_hangup`` once the caller's words end the call: the farewell, the window, the teardown."""
        baseline = self._last_commit_at
        await self._ensure_hangup_farewell()
        if self._closed:
            return False
        grace = self.hangup_grace_secs
        if grace <= 0:
            if self._caller_retracted_since(baseline):
                self._mark_hangup_retracted()
                logger.info("end_call_cancelled", reason="caller_spoke", phase="before_commit")
                return False
            self._hangup_committed = True
            self.end_call()
            return True
        give_up = time.monotonic() + self.END_CALL_MAX_WAIT_SECS
        # Whether a goodbye has gone out before the window: audio this turn, or seen pending below.
        goodbye_heard = self._turn_first_audio_at is not None or self._hangup_audio_pending()
        while not self._closed and self._hangup_audio_pending():
            if self._caller_retracted_since(baseline):
                self._mark_hangup_retracted()
                logger.info("end_call_cancelled", reason="caller_spoke", phase="before_commit")
                return False
            if time.monotonic() > give_up:
                break
            await asyncio.sleep(0.05)
        deadline = time.monotonic() + grace
        while not self._closed and time.monotonic() < deadline:
            if self._caller_retracted_since(baseline):
                self._mark_hangup_retracted()
                logger.info("end_call_cancelled", reason="caller_spoke", phase="grace")
                return False
            if self._hangup_audio_pending():
                # The goodbye started after the window opened. Quiet time
                # counts from when it finishes, not from the tool call.
                goodbye_heard = True
                deadline = time.monotonic() + grace
                deadline = min(deadline, give_up)
            await asyncio.sleep(0.05)
        if self._closed or self._caller_retracted_since(baseline):
            if not self._closed:
                self._mark_hangup_retracted()
                logger.info("end_call_cancelled", reason="caller_spoke", phase="grace")
            return False
        self._hangup_committed = True
        if goodbye_heard:
            # The quiet window already elapsed after the goodbye. Do not open a second one.
            self.end_call(grace_secs=0)
        else:
            # Nothing was said before the tool (the model will say goodbye in its next step): the window
            # opens again once that goodbye has played, so the caller can still answer it.
            self.end_call(grace_secs=grace)
        return True

    async def _finish_hangup_rearm(self, user_text: str, assistant_text: str) -> None:
        """Hang up after a goodbye the tool did not commit.

        A retract in this turn ("wait, one more thing") leaves the call up.
        A later clear goodbye, or an acknowledgement of a hangup still open,
        drops the line even when the model only says farewell and does not
        call the tool again.
        """
        if self._closed or self._hangup_retracted or not self._hangup_attempted:
            return
        if self._end_call_task is not None and not self._end_call_task.done():
            return
        kind = _hangup_utterance_kind(user_text) if user_text.strip() else ""
        asked = self._line_before_caller()
        if not kind or kind == "retract" or _farewell_phrase_answers(user_text, asked):
            # A farewell phrase answering the agent's question ("Hasta el viernes.") is the answer.
            return
        if kind != "goodbye" and not self._hangup_open:
            # An ack, or a partial of one, answers only a hangup still open.
            return
        self._hangup_open = False
        if not _is_hangup_goodbye(_normalize_spoken(assistant_text)) and not self._turn_reply_spoken():
            await self._speak_hangup_farewell()
        logger.info("hangup_rearm", kind=kind)
        self.end_call()

    def _stop_end_call(self) -> None:
        if (
            self._end_call_task is not None
            and not self._end_call_task.done()
            and self._end_call_task is not asyncio.current_task()
        ):
            self._end_call_task.cancel()
            # Replaced or torn down before it ran its course. (Its own ``finally`` no longer owns the slot.)
            self._settle_unsent_transfer()
        self._end_call_task = None
        self._end_call_committed = False

    def _stamp_taken_commit(self, segment: str = "") -> None:
        """Stamp a commit the session takes as caller speech: a turn, a hold, a confirmed speculative turn."""
        self._last_commit_at = self._taken_commit_at = self._event_stamp()
        # Only a provider segment that actually made it into a user row can be replayed.
        # The latest detector input may already be an ignored commit. Taps have no segment.
        self._taken_commit_segment = segment

    def _event_stamp(self) -> float:
        """``time.monotonic()`` for a caller event (commit, partial), strictly after the previous stamp.

        The session orders caller events by these stamps: a commit after ``end_call`` keeps the call up,
        a partial newer than the last commit means the caller is speaking. Before Python 3.13,
        ``time.monotonic()`` on Windows ticks every 15.6 ms, so two events in one tick compared equal
        and the later one read as not newer (the call hung up on a caller who had just spoken). A stamp
        is never more than microseconds ahead of the clock, so durations measured from it hold.
        """
        stamp = max(time.monotonic(), self._last_event_stamp + 1e-6)
        self._last_event_stamp = stamp
        return stamp

    def _end_call_output_busy(self) -> bool:
        """The goodbye, or another turn, is still going out, or a caller commit is still being decided.

        Not fresh caller audio: :meth:`_end_call_busy` adds that.
        """
        # A commit in the turn detector, or held for more words, is what the
        # caller said: "Alright, wait" may still be on its way. Teardown waits
        # for its decision, committed hangup or not.
        if self._caller_commit_undecided():
            return True
        # commit_hangup already played the farewell and returned. The model
        # often says "Goodbye." again after "Ending the call." Waiting on this
        # turn would play that second line and hold the disconnect for it.
        if self._hangup_committed:
            # A parallel tool may still be saving data after the farewell.
            return self._turn_tool_batch_inflight > 0 or self._hangup_audio_pending()
        turn = self._current_turn_task
        if (turn is not None and not turn.done()) or self._is_speaking or self._tts_tasks or self.playback.is_playing:
            return True
        if self._greeting_speaking or self._idle_prompt_speaking or self._greeting_pending_bytes() > 0:
            return True
        return self._greeting_task is not None and not self._greeting_task.done()

    def _caller_commit_undecided(self) -> bool:
        """A caller commit the session has not decided on: in the turn detector, or held for more words."""
        return self._held_user_text is not None or self._commits_in_flight > 0

    def _end_call_busy(self, commit_at: float) -> bool:
        if self._end_call_output_busy():
            return True
        now = time.monotonic()
        partial = (self._latest_partial_text or "").strip()
        partial_fresh = (
            bool(partial)
            and self._last_partial_at > max(commit_at, self._commit_event_at)
            and now - self._last_partial_at < self.EVENT_TURN_STRANDED_PARTIAL_SECS
            and not _likely_stt_echo(partial, self._hangup_echo_reference())
        )
        if partial_fresh:
            # An ack still forming ("Al" → "Alright.") must not pin teardown
            # for the stranded-partial window. A real retract still does.
            if not (self._hangup_committed and _answers_farewell(partial, self._hangup_line())):
                return True
        dropped = (self._dropped_commit_text or "").strip()
        if (
            partial
            and dropped
            and self._taken_commit_at < self._commit_event_at
            # The partial is the dropped commit's utterance, not that of the turn taken before it (the caller's own
            # goodbye, whose last partial stays the latest one).
            and self._last_partial_at > self._taken_commit_at
            and now - self._commit_event_at < self.CALL_ENDING_LEFT_REPLY_SECS
            and _goes_on_past(partial, dropped)
            # Unless it answers the agent's goodbye or handoff, read as the wait reads the caller
            # (``_caller_retracted_since``): no request is coming. A goodbye all of it is ends the call however it goes
            # on («bye take care» past «Bye.»). One still pending is read by the words past the commit: «bye bye» in
            # «okay bye bye» past «Okay.» answers, «no» in «vale no» past «Vale.» takes the end back.
            and not (
                _answers_farewell(partial, self._hangup_line())
                and (
                    _hangup_utterance_kind(partial) != "pending"
                    or _answers_farewell(" ".join(_words_past(partial, dropped) or ()), self._hangup_line())
                )
            )
            and not _likely_stt_echo(partial, self._hangup_echo_reference())
        ):
            # The last commit, dropped (an answer to the goodbye, a backchannel), is the start of what the caller
            # was saying before it: «Okay.» after the partial «okay so». It may be another utterance, the request's
            # final still to come, so the call waits as for a left reply (:meth:`_release_left_reply`).
            return True
        if self._endpointer is not None:
            speech_secs = self._endpointer.speech_secs_in_window(self.HOLD_VAD_SPEECH_WINDOW_SECS)
            if speech_secs is not None and speech_secs >= self.MIN_HOLD_VAD_SPEECH_SECS:
                return True
        return False

    def _line_before_caller(self) -> str:
        """The assistant's line the caller's turn answers: its last one in the transcript. A filler is not a line.

        One the caller cut runs on to the end of the sentence they cut into, as it was generated (``_line_as_cut``).
        Read while the caller's turn runs, before its reply joins the transcript.
        """
        entry = next((e for e in reversed(self._transcript) if e.role == "assistant" and e.text and not e.filler), None)
        if entry is None:
            return ""
        cut = self._cut_line
        if cut is not None and cut[0] is entry:
            return _line_as_cut(entry.text, cut[1])
        return entry.text

    def _hangup_line(self) -> str:
        """The assistant's line a caller speaking while a hangup is open answers: the hanging-up turn's reply, said
        before its tool or by the session, or once that turn is over, the last line in the transcript."""
        return (self._turn_assistant_text or "").strip() or self._line_before_caller()

    def _hangup_echo_reference(self) -> str:
        """Assistant text a post-goodbye transcript might be echoing.

        The turn that said goodbye clears its live spoken buffer when it
        finishes, which is when the confirmation window opens. The last
        assistant transcript line is still the goodbye.
        """
        parts = [self._spoken_assistant_text()]
        for entry in reversed(self._transcript):
            if entry.role == "assistant" and entry.text:
                parts.append(entry.text)
                break
        return " ".join(part for part in parts if part)

    def _hangup_grace_transcript(self, commit_at: float, *, since: float) -> bool:
        """A commit or non-echo partial after ``since``. Not a phrase list."""
        if self._last_commit_at > commit_at:
            return True
        anchor = max(commit_at, self._commit_event_at, since)
        text = self._latest_partial_text.strip()
        return bool(
            text and self._last_partial_at > anchor and not _likely_stt_echo(text, self._hangup_echo_reference())
        )

    def _hangup_grace_speech(self, commit_at: float, *, since: float) -> bool:
        """Caller speech during the confirmation window.

        A commit newer than the request, a non-echo partial that arrived
        after ``since``, or local VAD energy after ``since``. Any of those
        retracts the hangup. There is no phrase list.
        """
        return self._hangup_grace_transcript(commit_at, since=since) or self._vad_hears_speech_now(since)

    async def _end_call_grace(self, commit_at: float) -> bool:
        """Wait out the opt-in confirmation window. True when the caller spoke.

        LiveKit's EndCallTool calls ``session.shutdown()`` only after the
        goodbye speech handle finishes — that wait is the loop above this.
        Deepgram Flux emits ``TurnResumed`` only after ``EagerEndOfTurn``;
        a confirmed ``EndOfTurn`` is final, so a follow-up is a new utterance
        that can arrive after the tool has already run. Pipecat treats an
        ``EndFrame`` as uninterruptible and cancels in-flight work with
        ``cancel_on_interruption``; the same idea here is to cancel a pending
        hangup when the caller speaks before teardown. The window is off
        unless ``hangup_grace_secs`` or ``end_call(grace_secs=)`` opts in.

        False means the window elapsed in silence, grace is off, or our own
        audio started again and the caller should re-check before closing.
        Caller VAD does not abort the window: the unanchored lookback still
        contains audio from before it opened, and treating that as "busy"
        drops a retraction that has not committed yet.
        """
        grace = self._end_call_grace_secs
        if grace <= 0 or self._closed:
            return False
        started = time.monotonic()
        deadline = started + grace
        logger.info("end_call_grace", grace_secs=grace)
        while not self._closed:
            if self._hangup_grace_speech(commit_at, since=started):
                logger.info("end_call_cancelled", reason="caller_spoke")
                return True
            if self._end_call_output_busy():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._hangup_grace_speech(commit_at, since=started):
                    logger.info("end_call_cancelled", reason="caller_spoke")
                    return True
                return False
            await asyncio.sleep(min(0.05, remaining))
        return False

    def _cancel_hangup_for_speech(self, commit_at: float, since: float | None) -> bool:
        """Retract an opted-in hangup once the goodbye has been heard.

        A transcript counts immediately: partials that are just the goodbye
        coming back are filtered. Local VAD does not count during
        ``END_CALL_TAIL_SECS``. That interval is leftover playback the tracker
        has already marked done, and residual speaker echo trips VAD with no
        transcript to reject. Energy that continues after the tail is a
        retraction, same as energy inside the confirmation window.
        """
        if since is None or self._end_call_grace_secs <= 0:
            return False
        tail_end = since + self.END_CALL_TAIL_SECS
        transcript = self._hangup_grace_transcript(commit_at, since=since)
        vad = time.monotonic() >= tail_end and self._vad_hears_speech_now(tail_end)
        if not transcript and not vad:
            return False
        logger.info("end_call_cancelled", reason="caller_spoke")
        return True

    def _left_reply_last_heard(self, since: float) -> float:
        """When the utterance a left reply waits on last showed itself: ``since`` (it was left then), a commit, a
        partial that is not the agent's goodbye coming back, or local VAD speech."""
        last = max(since, self._commit_event_at)
        partial = (self._latest_partial_text or "").strip()
        if partial and self._last_partial_at > last and not _likely_stt_echo(partial, self._hangup_echo_reference()):
            last = self._last_partial_at
        last_speech_at = getattr(self._endpointer, "last_speech_at", None)
        speech = last_speech_at() if callable(last_speech_at) else None
        return last if speech is None else max(last, speech)

    async def _release_left_reply(self) -> None:
        """Discard a reply left to its own utterance once that utterance has gone quiet for the bound.

        Held, the reply keeps a hangup or a transfer waiting (its audio, its turn) until
        ``END_CALL_MAX_WAIT_SECS``. Its utterance's own final, arriving within the bound, decides as usual: it
        confirms the reply, or is a turn that takes the call's end back. With nothing more, the commit the session
        dropped was that utterance, respelled past what ``_closes_utterance`` catches ("okay but" → "Okay, bye.",
        "thanks but" → "Thanks, bye.") or trimmed ("okay so" → "Okay."), and the reply goes as it would have with it.
        """
        # If a caller turn already has the lock, check again on the next poll.
        if self._left_attempt is None or self._user_turn_lock.locked():
            return
        async with self._user_turn_lock:
            # A fresh partial or commit can arrive while a different turn owns the lock.
            # Decide and discard together using the latest caller activity.
            left = self._left_attempt
            if left is None or self._caller_commit_undecided():
                return
            attempt, since = left
            if attempt is not self._speculative_attempt or attempt.settled:
                self._left_attempt = None
                return
            quiet = time.monotonic() - self._left_reply_last_heard(since)
            if quiet < self.CALL_ENDING_LEFT_REPLY_SECS:
                return
            logger.info(
                "speculative_left_reply_released",
                quiet_secs=round(quiet, 2),
                transfer=self._transfer_to is not None,
                text_preview=attempt.text[:80],
            )
            await self._discard_speculative_held(reason="no_utterance_of_its_own")

    async def _end_call_when_heard(
        self, commit_at: float, *, committed: bool = False, ending: asyncio.Event | None = None
    ) -> None:
        give_up_at = time.monotonic() + self.END_CALL_MAX_WAIT_SECS
        # When playback first reported done. The tail after this is still
        # goodbye audio. VAD anchored here would treat that echo as the caller.
        heard_since: float | None = None

        # ``committed``: commit_hangup already ran its quiet window. A late
        # "Alright." or another goodbye answers the farewell; only a real
        # follow-up keeps the call up. Bare end_call() cancels on any speech.
        def caller_spoke() -> bool:
            if committed or self._end_call_committed:
                return self._caller_retracted_since(commit_at)
            return self._last_commit_at > commit_at

        try:
            while not self._closed:
                await asyncio.sleep(0.1)
                if caller_spoke():
                    logger.info("end_call_cancelled", reason="caller_spoke")
                    return
                await self._release_left_reply()
                if self._end_call_output_busy():
                    heard_since = None
                elif heard_since is None:
                    heard_since = time.monotonic()
                if self._cancel_hangup_for_speech(commit_at, heard_since):
                    return
                busy = self._end_call_busy(commit_at)
                if busy and time.monotonic() < give_up_at:
                    continue
                # The tracker estimates playback; the last words may still be on the wire.
                await asyncio.sleep(self.END_CALL_TAIL_SECS)
                if caller_spoke():
                    logger.info("end_call_cancelled", reason="caller_spoke")
                    return
                if self._end_call_output_busy():
                    heard_since = None
                elif heard_since is None:
                    heard_since = time.monotonic()
                if self._cancel_hangup_for_speech(commit_at, heard_since):
                    return
                busy = self._end_call_busy(commit_at)
                if busy and time.monotonic() < give_up_at:
                    continue
                if busy:
                    # Goodbye never drained. Do not open a confirmation window over audio still going out.
                    logger.info("end_call_hangup", timed_out=True, transfer=self._transfer_to is not None)
                    await self._hang_up_or_transfer()
                    return
                if await self._end_call_grace(commit_at):
                    return
                if self._closed:
                    return
                if self._end_call_output_busy():
                    heard_since = None
                if self._cancel_hangup_for_speech(commit_at, heard_since):
                    return
                if self._end_call_busy(commit_at) and time.monotonic() < give_up_at:
                    continue
                if caller_spoke():
                    logger.info("end_call_cancelled", reason="caller_spoke")
                    return
                logger.info("end_call_hangup", timed_out=False, transfer=self._transfer_to is not None)
                await self._hang_up_or_transfer()
                return
        finally:
            if self._end_call_task is asyncio.current_task():
                self._end_call_task = None
                self._settle_unsent_transfer()
                if not self._closed:
                    self._release_left_for_ending()
                    # The call goes on: an open hangup has no teardown left to carry it out.
                    self._settle_hangup_open()
                if ending is not None and not self._closed:
                    # The call goes on: a turn still running waits its tool beats again.
                    self._take_back_call_ending(ending)

    async def prepare(self) -> None:
        """Open the STT and TTS connections ahead of :meth:`run`.

        Optional and idempotent: ``run()`` does this itself when it has not
        been done. A transport that signals "answered" to the far end only
        once the agent's media is published (SIP via LiveKit: the 200 OK
        follows our track) calls this first, so the moment the callee hears
        the line go live we are already listening — without it the first
        ~half second of the call is dead, and the first word is lost.
        """
        if self._prepared:
            return
        for provider in (self.stt, self.tts):
            if add_listener := getattr(provider, "add_usage_listener", None):
                add_listener(self._event_queue.put_nowait)
        try:
            await self.stt.connect(self.audio_input)
            await self.tts.connect(self.audio_output)
        except BaseException:
            # A half-open pair (STT up, TTS failed) has no ``run()`` finally
            # coming to close it.
            await self._close_prepared_adapters()
            raise
        self._prepared = True

    async def set_language(self, language: str | None) -> bool:
        """Set the speech-to-text hint, and the reply pin when ``reply_language`` is unset.

        The return value is whether the open speech-to-text socket took the
        hint. On Flux that means the ``Configure`` was sent or queued, not
        that Flux confirmed it: a rejection is only logged
        (``dg_flux_configure_failed``). When ``reply_language`` is unset, the next turn's reply
        instruction uses this tag too. When it is ``"follow"`` or its own
        tag, this call changes only the hint. Deepgram
        Flux ``flux-general-multi`` does, via ``Configure`` ``language_hints``
        (``[]`` when ``language`` is ``None`` or ``""``, which clears a sticky
        hint). Scribe, Nova, Munsit, and OpenAI transcription keep the new
        value for their next ``connect`` and do not retarget the open socket.

        ``None`` or blank clears the speech-to-text hint. When
        ``reply_language`` is unset, the model is then told to follow the
        user's latest substantive message, unless the agent's own prompt
        already names one reply language.

        On Flux multilingual, a tag outside ``en``, ``es``, ``fr``, ``de``,
        ``hi``, ``ru``, ``pt``, ``ja``, ``it``, and ``nl`` raises
        ``ValueError`` before the stored hint or the socket changes.
        ``reply_language`` is left as it was. A closed Flux socket is checked
        the same way, so the next connect cannot send the rejected hint.
        """
        raw = None if language is None else str(language)
        if raw is not None and raw.strip() and normalize_language_tag(raw) is None:
            raise ValueError(f"language must be a BCP-47 tag, got {language!r}")
        tag = normalize_language_tag(raw)
        hints = [tag] if tag else []
        if tag == normalize_language_tag(self.audio_input.language) and (
            not self.audio_input.languages or self.audio_input.languages == hints
        ):
            return False
        flux_multi = self._flux_multi_live()
        if flux_multi and tag:
            from .config import FLUX_MULTI_LANGUAGES, language_key

            if language_key(tag) not in FLUX_MULTI_LANGUAGES:
                raise ValueError(
                    f"{tag} is not a Deepgram Flux transcription language. "
                    "flux-general-multi accepts en, es, fr, de, hi, ru, pt, ja, it, and nl. "
                    "The call is unchanged. Set reply_language if only the reply should change."
                )
        # A configured hint list takes precedence over the single tag at connect,
        # including when the socket has not opened yet.
        self.audio_input = self.audio_input.model_copy(
            update={"language": tag, "languages": hints if flux_multi else []}
        )
        update = getattr(self.stt, "update_language", None)
        if update is None:
            logger.info("voice_language_set", language=tag, stt_live=False)
            return False
        try:
            result = update(tag)
            if not inspect.isawaitable(result):
                logger.info("voice_language_set", language=tag, stt_live=False)
                return False
            applied = bool(await result)
        except Exception as e:  # noqa: BLE001 — a language change must not drop the call
            logger.warning("voice_stt_language_update_failed", language=tag, error=str(e))
            return False
        logger.info("voice_language_set", language=tag, stt_live=applied, reply_language=self.reply_language)
        return applied

    async def set_keyterms(self, keyterms: list[str]) -> bool:
        """Replace this call's vocabulary. Does not edit the agent's config.

        Deepgram Flux replaces the whole list on the open socket. An empty
        list clears it. Already committed transcripts stay as they are.
        Providers that only accept terms at connect time raise ``ValueError``.
        On Flux, True means the ``Configure`` was sent or queued, not that
        Flux confirmed it. There is no voice-agent handoff: the next call builds a new session
        from that agent's own ``keyterms``.

        With ``keyterms_from_call`` the list replaces the agent's phrases
        only. The words taken from the call so far stay after it, as many as
        fit in the limit.
        """
        from .config import validate_keyterms

        terms = validate_keyterms(keyterms)
        async with self._keyterms_lock:
            sent = self._call_terms.merged(terms) if self._call_terms is not None else terms
            update = getattr(self.stt, "update_keyterms", None)
            if update is None:
                raise ValueError("This speech provider cannot replace vocabulary on an open connection.")
            result = update(sent)
            if not inspect.isawaitable(result):
                raise ValueError("This speech provider cannot replace vocabulary on an open connection.")
            applied = bool(await result)
            if not applied:
                raise ValueError(
                    "This speech connection cannot replace vocabulary. "
                    "Deepgram Flux can. Nova and Scribe take keyterms only when the socket connects."
                )
            self._keyterms_base = list(terms)
            self.audio_input = self.audio_input.model_copy(update={"keyterms": list(sent)})
        logger.info("voice_keyterms_set", count=len(terms), from_call=len(sent) - len(terms))
        return True

    def _learn_call_terms(self, text: str) -> None:
        """Add the caller's words to what the transcriber listens for (``keyterms_from_call``)."""
        terms = self._call_terms
        if terms is None:
            return
        if getattr(type(self.stt), "update_keyterms", None) in (None, SpeechToText.update_keyterms):
            # Nova, Scribe, OpenAI, Munsit: terms go in when the socket connects.
            logger.warning(
                "voice_call_keyterms_unavailable",
                reason="this speech provider cannot replace vocabulary on an open connection",
                **_trace_debug_fields(),
            )
            self._call_terms = None
            return
        terms.note(text)
        task = self._call_terms_task
        if task is None or task.done():
            # Not awaited: the reply does not wait for the transcriber's socket.
            self._call_terms_task = self._spawn_session_task(self._send_call_terms(), name="call-keyterms")

    async def _send_call_terms(self) -> None:
        """Send the agent's phrases plus the call's words, until what was sent is what there is."""
        try:
            while not self._closed and self._call_terms is not None:
                async with self._keyterms_lock:
                    if self._keyterms_base is None:
                        self._keyterms_base = list(self.audio_input.keyterms or [])
                    wanted = self._call_terms.merged(self._keyterms_base)
                    if wanted == list(self.audio_input.keyterms or []):
                        return
                    if not await self.stt.update_keyterms(wanted):
                        # No open socket right now. The next caller turn sends the list again.
                        logger.info("voice_call_keyterms_not_sent", count=len(wanted), **_trace_debug_fields())
                        return
                    self.audio_input = self.audio_input.model_copy(update={"keyterms": list(wanted)})
                    logger.info(
                        "voice_call_keyterms_set",
                        count=len(wanted),
                        from_call=len(wanted) - len(self._keyterms_base),
                        **_trace_debug_fields(),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — a vocabulary update must not drop the call
            logger.warning("voice_call_keyterms_failed", error=str(e), **_trace_debug_fields())

    def _flux_multi_live(self) -> bool:
        """True when this session's transcriber is Flux multilingual.

        An unopened socket still counts: the next ``connect`` would send the hint.
        """
        from .deepgram import DEFAULT_FLUX_MODEL, DeepgramFluxSTT, is_flux_model

        if not isinstance(self.stt, DeepgramFluxSTT):
            return False
        model = self.audio_input.model
        chosen = model if is_flux_model(model) else DEFAULT_FLUX_MODEL
        return str(chosen).endswith("-multi")

    async def _on_empty_commit(self) -> None:
        """An empty STT commit is not a new request.

        Speak the unplayed end only when the model had finished that reply.
        A fragment from a cancelled generation is dropped, so the next real
        turn cannot recite it.
        """
        tail = (self._unheard_tail or "").strip()
        resumable = bool(tail) and self._unheard_tail_resumable
        reply, self._unheard_tail_reply = self._unheard_tail_reply, None
        self._unheard_tail = ""
        self._unheard_tail_resumable = False
        self._continuation_note = ""
        if resumable:
            await self._resume_unheard_tail(tail, reply=reply)

    async def _resume_unheard_tail(self, tail: str, *, reply: _ReplyAsWritten | None = None) -> None:
        """Speak the cut-off remainder. Does not call the model and does not repeat the heard start.

        What the caller hears of it is theirs as much as the transcript's: ``reply`` (the interrupted
        turn's memory as written) gets it back, so the next turn's history holds the reply through the
        tail. A barge-in over the tail keeps only what was heard of it (:meth:`_truncate_resumed_tail`).
        """
        text = (tail or "").strip()
        self._unheard_tail = ""
        self._unheard_tail_resumable = False
        self._unheard_tail_reply = None
        self._continuation_note = ""
        if not text or self._closed:
            return
        logger.info("unheard_tail_resumed", chars=len(text))
        resumed = _ResumedTail(
            text=text,
            baseline=self.playback.played_bytes,
            entry=TranscriptEntry(role="assistant", text=text),
            reply=reply,
        )
        self._resumed_tail = resumed
        self._transcript.append(resumed.entry)
        # Written as said, before it plays: a barge-in over it cuts this back to what was heard.
        ctx = self._write_heard_reply(resumed, text)
        await self._emit(AgentTextDelta(text=text))
        await self._speak(text, resumed=True)
        if ctx is not None:
            # Shielded: the save finishes even when this task is cancelled meanwhile, and that cancellation goes on.
            try:
                await asyncio.shield(self._save_turn_trace(ctx, rewritten=True))
            except Exception as e:
                logger.debug("unheard_tail_trace_save_failed", error=str(e))
        await self._emit(AgentTextDone(text=text if resumed.heard is None else resumed.heard))

    def _write_heard_reply(self, resumed: _ResumedTail, heard_tail: str) -> RunContext | None:
        """Rebuild the interrupted reply's memory to everything heard: the start, then ``heard_tail``.

        Returns the context whose trace now needs saving, or None when there was nothing to rewrite.
        """
        reply = resumed.reply
        if reply is None:
            return None
        ctx = reply.ctx
        root = ctx.root_span()
        if ctx is not self._last_run_context or root is None or not isinstance(root.memory, list):
            return None
        written = root.memory[reply.start :]
        if len(written) != len(reply.written) or any(a is not b for a, b in zip(written, reply.written, strict=True)):
            logger.info("unheard_tail_memory_moved_on", chars=len(resumed.text))
            return None
        root.memory[reply.start :] = reply.originals
        root.output = reply.output
        heard_tail = heard_tail.strip()
        if heard_tail != resumed.text:
            # Cut again: the model's reply up to the last word heard, as a barge-in leaves any reply.
            _rewrite_reply_to_heard(
                root,
                f"{reply.heard_before}{heard_tail}".strip(),
                start=reply.start,
                completed_replies=reply.completed,
                iteration_prefix=reply.iteration_prefix,
                assistant_text=reply.assistant_text,
            )
        reply.written = list(root.memory[reply.start :])
        return ctx

    def _truncate_resumed_tail(self) -> RunContext | None:
        """Align the resumed tail's transcript entry and memory with what the caller heard of it.

        Called from ``interrupt()`` before the client's buffer is cleared, like
        :meth:`_truncate_idle_prompt`. Returns the context whose trace needs saving.
        """
        resumed = self._resumed_tail
        self._resumed_tail = None
        if resumed is None:
            return None
        # No record yet: cut before any of it was synthesized.
        total = int(resumed.record[1]) if resumed.record is not None else 0
        played = max(0, self.playback.played_bytes - resumed.baseline)
        if resumed.record is not None and played >= total:
            # Heard to its end: the barge-in is over whatever came after it.
            return None
        heard = map_played_bytes_to_text([(str(resumed.record[0]), total)], played) if total else ""
        resumed.heard = heard
        if self._recorder is not None:
            self._recorder.drop_agent_tail(total - played)
        # The tail is the newest thing said: SessionInterrupted describes it.
        self._last_interruption_heard_text = heard
        logger.info("unheard_tail_truncation", heard_chars=len(heard), tail_chars=len(resumed.text))
        index = next((i for i, e in enumerate(self._transcript) if e is resumed.entry), None)
        if index is not None:
            if heard:
                self._transcript[index] = TranscriptEntry(role="assistant", text=heard)
                self._cut_line = (self._transcript[index], resumed.text)
            else:
                self._transcript.pop(index)
        return self._write_heard_reply(resumed, heard)

    def _pure_ack_keeps_the_reply(self, text: str) -> bool:
        """A pure acknowledgement should not cut audio or start a model turn.

        A resumable tail is left for :meth:`_begin_user_turn`, which speaks it.
        While audio is playing, or within the backchannel window after it, the
        ack is dropped. Idle "okay" later is still a turn, and so is one that
        answers a question the caller has just heard: people say "sí" to "¿Es
        correcto?" well inside that window.
        """
        if not false_interrupt_followup(text):
            return False
        if (self._unheard_tail or "").strip() and self._unheard_tail_resumable:
            return False
        if self._assistant_heard_speaking():
            return True
        if not self._last_assistant_active_at:
            return False
        if self._assistant_asked():
            return False
        return time.monotonic() - self._last_assistant_active_at <= _BACKCHANNEL_GRACE_SECS

    def _assistant_asked(self) -> bool:
        """The assistant's last line is a question the caller has heard to its end.

        The reply is done and its audio has played out. While it is still
        generating or playing, its text runs ahead of what the caller heard.
        """
        if self._assistant_heard_speaking():
            return False
        return ends_with_question(self._last_assistant_line())

    def effective_reply_language(self) -> str | None:
        """Tag the reply instruction uses. ``set_language`` does not move this when ``reply_language`` is set."""
        return resolve_reply_language(self.reply_language, self.audio_input.language)

    #: Fewest words an utterance needs for the language its transcriber reported to count. Measured on one or two
    #: words: Nova-3 ``multi`` heard Telugu in «Okey.», Scribe Turkish in «Sí.» and English in «No, no.»; Nova-3,
    #: Flux and Scribe all named the language of a full Spanish or English sentence.
    SPOKEN_LANGUAGE_MIN_WORDS = 4

    @property
    def spoken_language(self) -> str | None:
        """The language the caller is speaking, or ``None`` when nothing says.

        What the application set with :meth:`set_spoken_language`. Without
        that, what the transcriber reported for the caller's latest utterance
        of ``SPOKEN_LANGUAGE_MIN_WORDS`` words or more (a shorter one keeps the
        language the call had), and only a language among ``stt_languages``
        when that list is set. A filler is said in it when the reply is not
        pinned to one language: it picks among ``FillerConfig.phrases`` and
        is the language a generated one is asked for.
        """
        return self._spoken_language_set or self._spoken_language_heard

    def set_spoken_language(self, language: str | None) -> None:
        """Say which language the caller is speaking.

        For an application that tells the language itself from what the
        caller says: its transcriber reports none (one set to a single
        language never does), or it knows better. It stays until it is set
        again. ``None`` goes back to what the transcriber reports. Neither the
        transcriber's hint (:meth:`set_language`) nor the reply instruction
        changes: with ``reply_language="follow"`` the model still answers in
        the language of the caller's latest message.
        """
        raw = None if language is None else str(language)
        if raw is not None and raw.strip() and normalize_language_tag(raw) is None:
            raise ValueError(f"language must be a BCP-47 tag, got {language!r}")
        tag = normalize_language_tag(raw)
        if tag != self._spoken_language_set:
            logger.info("spoken_language_set", language=tag)
        self._spoken_language_set = tag

    def _note_heard_language(self, language: str | None, text: str) -> None:
        """Take the language a transcriber reported for a caller utterance, when it can be believed."""
        tag = normalize_language_tag(language)
        if tag is None or len(text.split()) < self.SPOKEN_LANGUAGE_MIN_WORDS:
            return
        expected = {language_key(item) for item in self.audio_input.languages or ()}
        if expected and language_key(tag) not in expected:
            return
        if language_key(tag) != language_key(self._spoken_language_heard):
            logger.info("spoken_language_heard", language=tag, previous=self._spoken_language_heard)
        self._spoken_language_heard = tag

    def _own_line_language(self) -> str | None:
        """The language of a line the session says itself (a filler, the hangup farewell): the reply's
        when it is pinned, else the caller's, else the hint's. The caller hears it in the conversation's
        language, not the transcriber's hint."""
        return self.effective_reply_language() or self.spoken_language or self.audio_input.language

    def _pronunciation_language(self) -> str | None:
        """The language whose ``pronunciations`` a line gets: as for a line the session says itself.

        A reply that follows the caller (``reply_language="follow"``) is pinned to no language, and by the
        reply's language alone a map keyed by language never applied on such a call.
        """
        return self._own_line_language()

    def _arm_flux_eager_query(self) -> None:
        """Put ``eager_eot_threshold`` on a Flux socket when speculation or prediction needs it.

        The voice server already does this before constructing the session.
        A ``VoiceSession`` built directly was leaving speculation enabled and
        the query param unset, so Flux never emitted ``EagerEndOfTurn``.
        An explicit ``stt_extra`` value is left alone.
        """
        if not self.speculative_generation.enabled and not self._predict_during_speech:
            return
        from .deepgram import DeepgramFluxSTT

        if not isinstance(self.stt, DeepgramFluxSTT):
            return
        extra = dict(self.audio_input.extra or {})
        if extra.get("eager_eot_threshold") not in (None, ""):
            return
        from .predictive_eou import flux_eager_threshold

        threshold = flux_eager_threshold(extra)
        extra["eager_eot_threshold"] = str(threshold)
        self.audio_input = self.audio_input.model_copy(update={"extra": extra})
        self._flux_eager_eot_threshold = threshold
        if self.eager_eot_threshold is None:
            self.eager_eot_threshold = threshold

    @property
    def closed(self) -> bool:
        """``True`` once :meth:`close` ran — the caller hung up or the host
        tore the session down. A transport that answers the far end only after
        its own setup (SIP: the 200 OK follows our published track) checks this
        before answering; a closed session must never be put on the air."""
        return self._closed

    #: Longest one :meth:`on_close` callback may take. Past it the callback is cancelled and the close goes on.
    ON_CLOSE_TIMEOUT_SECS = 10.0

    def on_close(self, callback: Callable[[], Any]) -> None:
        """Call ``callback`` when the call is over, once.

        However it ends: the caller hung up, the agent did (:meth:`end_call`),
        the call was transferred, or the session failed or was torn down.
        ``callback`` takes no arguments and may be async. It runs after the
        session has stopped speaking, in the context it was registered in
        (from a tool, that tool's run context). :meth:`close` waits for it, up
        to ``ON_CLOSE_TIMEOUT_SECS``. An exception in one is logged
        (``voice_on_close_failed``) and the others still run. Registered on
        a call that is already over, it runs straight away.
        """
        if not callable(callback):
            raise TypeError("on_close needs a callable")
        self._close_callbacks.append((callback, contextvars.copy_context()))
        if self._close_callbacks_due:
            task = asyncio.get_running_loop().create_task(self._run_close_callbacks())
            self._close_callback_tasks.add(task)
            task.add_done_callback(self._close_callback_tasks.discard)

    async def _run_close_callbacks(self) -> None:
        """Run the ``on_close`` callbacks not run yet, and wait for the ones another caller is running.

        ``close()`` and ``run()``'s end both come here, often on two tasks at once: the agent hangs up from the
        ``end_call`` task while the transport is reading ``run()`` to its end. The callbacks run on a task of
        their own, so whichever asks second waits for the same ones (``run()`` does not end, and a host tear the
        call down, in the middle of one), and a caller that is cancelled while it waits does not take them with it.
        """
        self._close_callbacks_due = True
        while self._close_callbacks or self._close_callbacks_runner is not None:
            if self._close_callbacks_runner is None:
                self._close_callbacks_runner = asyncio.get_running_loop().create_task(self._call_close_callbacks())
            await asyncio.shield(self._close_callbacks_runner)

    async def _call_close_callbacks(self) -> None:
        try:
            await self._call_each_close_callback()
        finally:
            self._close_callbacks_runner = None

    async def _call_each_close_callback(self) -> None:
        while self._close_callbacks:
            callback, context = self._close_callbacks.pop(0)
            name = getattr(callback, "__qualname__", None) or type(callback).__name__
            try:
                result = context.run(callback)
                if inspect.iscoroutine(result):
                    # A task, so the coroutine's own awaits see the registration context too.
                    result = asyncio.get_running_loop().create_task(result, context=context)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=self.ON_CLOSE_TIMEOUT_SECS)
            except TimeoutError:
                logger.warning("voice_on_close_timeout", callback=name, timeout_secs=self.ON_CLOSE_TIMEOUT_SECS)
            except Exception as e:  # noqa: BLE001 - an observer must not break the teardown
                logger.warning("voice_on_close_failed", callback=name, error=str(e), exc_info=True)

    async def _close_prepared_adapters(self) -> None:
        for closer in (self.stt.close, self.tts.close):
            try:
                await closer()
            except Exception as e:  # noqa: BLE001 - teardown must finish
                logger.debug("voice_prepared_adapter_close_failed", error=str(e))
        self._remove_usage_listeners()

    def _remove_usage_listeners(self) -> None:
        for provider in (self.stt, self.tts):
            if remove_listener := getattr(provider, "remove_usage_listener", None):
                remove_listener(self._event_queue.put_nowait)

    async def run(self, audio_in: AsyncIterable[bytes]) -> AsyncIterator[VoiceSessionEvent]:
        """Main loop.  Yields events until the session is closed or errors out."""
        abandoned = False
        try:
            self.started_at = time.time()
            self._current_session_token = _current_voice_session.set(self)
            # Same key for every LLM call in this call, including fillers.
            # OpenAI uses it as prompt_cache_key; the proxy reads the header.
            self._prompt_cache_token = bind_prompt_cache_key(self.session_id)
            self._start_llm_warmup()
            await self.prepare()
            await self.turn_detector.start(self.audio_input)
            await self._maybe_start_endpointer()
            self._start_mic_activity()
            self._start_backchannel()
            await self._emit(SessionStarted())
            # Seed before the greeting task so turn 1 (and a callable
            # system_prompt resolved for the opener) sees identity and the
            # parent run this call continues. Empty ``_trace`` is what lets
            # runnable.py reuse this context.
            await self._seed_call_context()
            self._session_context = contextvars.copy_context()
            seed = self._seed_run_context()
            if seed is not None and seed.parent_id is not None and self._scheduler.head is None:
                # Where turn one chains: another channel's turn admitted before it re-chains onto it.
                self._scheduler.head = seed.parent_id
            # A conversation this call continues may have a store already: own it from now (its
            # other turns are the call's to admit) and speak up about what it holds or finishes.
            self._watch_for_event_turns()
            # A task, not an await: the opener's TTS (and, for the LLM-authored
            # variant, its completion) must overlap the reader tasks below —
            # otherwise nothing is consuming mic audio while we speak.
            self._maybe_start_greeting()

            audio_task = asyncio.create_task(self._forward_audio(audio_in))
            stt_task = asyncio.create_task(self._process_stt_events())
            sweep_task = asyncio.create_task(self._sweep_stale_partials())
            self._last_user_activity_at = time.monotonic()
            if self.user_idle is not None:
                self._idle_task = asyncio.create_task(self._user_idle_watch())
            background = [
                t for t in (audio_task, stt_task, sweep_task, self._idle_task, self._backchannel_task) if t is not None
            ]

            try:
                while True:
                    event = await self._event_queue.get()
                    if event is None:  # sentinel → stop
                        break
                    yield event
            finally:
                for task in background:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*background, return_exceptions=True)

        except GeneratorExit:
            # The consumer stopped reading (it left its loop, or failed in it). Clean up below, but there
            # is nobody to yield the last events to: a yield here is "async generator ignored GeneratorExit",
            # raised in the consumer over whatever made it stop.
            abandoned = True
            raise
        except Exception as e:
            logger.error("voice_session_error", error=str(e), exc_info=True)
            yield SessionError(message=str(e))
        finally:
            try:
                await self._cleanup()
            finally:
                # A run that ended without ``close()`` (it failed, or its consumer stopped reading) is over too.
                await self._run_close_callbacks()
                self._remove_usage_listeners()
                if self._current_session_token is not None:
                    # A generator finalized outside its consumer runs in another
                    # context, where the token cannot be reset.
                    with contextlib.suppress(ValueError):
                        _current_voice_session.reset(self._current_session_token)
                    self._current_session_token = None
                cache_token = getattr(self, "_prompt_cache_token", None)
                if cache_token is not None:
                    with contextlib.suppress(ValueError):
                        reset_prompt_cache_key(cache_token)
                    self._prompt_cache_token = None
            # Closing adapters can report incomplete operations after the stop
            # sentinel. Deliver their accounting before the terminal event.
            while not abandoned and not self._event_queue.empty():
                event = self._event_queue.get_nowait()
                if isinstance(event, VoiceUsageEvent):
                    yield event
            if not abandoned:
                yield SessionEnded()

    async def interrupt(self, *, truncate_completed: bool = True) -> None:
        """Cancel TTS playback and the current agent turn.

        ``truncate_completed`` controls the post-completion truncation path: on
        a real barge-in a finished-but-still-playing reply is rewritten to what
        was heard; on session close (``close()``) the committed transcript is
        left untouched.

        Always cancels an in-flight ``_current_turn_task`` even before
        ``_is_speaking`` flips true — HOLD expiry / commit races can leave an
        orphan task that must not double-run with the next turn.
        """
        self._interrupt_serial += 1
        # A speculative attempt cancelled from here (hold expiry on a different
        # transcript, submit_user_text) must drop its hold. Otherwise the next
        # turn still sees an unreleased buffer and never speaks.
        self._abandon_speculative_attempt(reason="interrupted")
        if self._greeting_holds_interrupt():
            # INFO on purpose: the caller *did* barge in and heard the agent
            # keep talking anyway — that only looks like a bug without this line.
            logger.info(
                "session_interrupt_skipped",
                reason="greeting_not_interruptible",
                audio_playing=self._assistant_audio_playing,
                **_trace_debug_fields(),
            )
            # The opener is spared, but a reply already running behind it is
            # not: leaving it alive would let the *next* commit start a second
            # turn on top of it.
            await self._interrupt_turn_behind_greeting()
            return
        has_turn = self._current_turn_task is not None and not self._current_turn_task.done()
        was_active = self._assistant_active
        if not was_active and not has_turn:
            logger.debug(
                "session_interrupt_skipped",
                reason="not_active",
                cancel_turn_set=self._cancel_turn.is_set(),
                audio_playing=self._assistant_audio_playing,
                **_trace_debug_fields(),
            )
            return
        logger.debug(
            "session_interrupt_begin",
            turn_task_done=(self._current_turn_task.done() if self._current_turn_task is not None else None),
            assistant_chars=len(self._turn_assistant_text),
            audio_playing=self._assistant_audio_playing,
            was_active=was_active,
            has_turn=has_turn,
            **_trace_debug_fields(),
        )
        # Snapshot how much of this turn's audio was heard *before* the playback
        # buffer is cleared — the truncation in _run_turn's finally needs it.
        if was_active and self._turn_heard_bytes is None:
            self._turn_heard_bytes = max(0, self.playback.played_bytes - self._turn_played_baseline)
            if self._recorder is not None:
                # The recording truncates exactly like the transcript does: the
                # unheard tail of this turn never reaches the file. The recorder
                # clamps to its queue, so an estimate that lags the drain only
                # over-keeps a fraction of a second.
                self._recorder.drop_agent_tail(max(0, self._turn_audio_bytes - self._turn_heard_bytes))
        # Same rule as the reply's post-completion rewrite below: a real barge-in
        # rewrites what was left unheard, ``close()`` leaves the transcript alone.
        if was_active and truncate_completed and self._greeting_record is not None:
            self._truncate_greeting()
        if was_active and truncate_completed and self._idle_record is not None:
            self._truncate_idle_prompt()
        resumed_ctx = None
        if was_active and truncate_completed and self._resumed_tail is not None:
            resumed_ctx = self._truncate_resumed_tail()
        self._is_speaking = False
        dropped_audio = 0
        if was_active:
            self.playback.on_interrupted()
            # With the clear, not after the awaits below: the transport keeps reading events meanwhile, and
            # audio still queued would go out after its clear and fade, at full volume.
            dropped_audio = self._drop_queued_audio_output()
            # The queued audio is dropped, so it does not play until its estimate.
            self._last_assistant_active_at = min(self._last_assistant_active_at, time.monotonic())
            self._audio_plays_until = min(self._audio_plays_until, time.monotonic())
        self._cancel_turn.set()
        for t in list(self._tts_tasks):
            if not t.done():
                t.cancel()
        if self._tts_tasks:
            await asyncio.gather(*self._tts_tasks, return_exceptions=True)
        self._tts_tasks.clear()
        self._tts_tail = None
        # Streaming TTS: closing the context stops generation server-side and
        # unblocks the pump (which the turn task may be draining right now).
        await self._abort_tts_stream()
        if has_turn:
            self._current_turn_task.cancel()
            with contextlib.suppress(Exception):
                await reap(self._current_turn_task)
            self._rewind_discarded_speculative_head()
        # Long replies synthesize faster than the WS can drain: dozens of
        # AudioOutput frames sit in ``_event_queue``. Drop them *before*
        # SessionInterrupted so the client is not still scheduling backlog PCM
        # for seconds after a barge-in.
        if was_active:
            dropped_audio += self._drop_queued_audio_output()
        if was_active and self._turn_finalized_ok and truncate_completed and self._last_interruption_heard_text is None:
            # The turn completed (AgentTextDone emitted, full reply committed to
            # transcript/memory) but buffered audio was still playing: rewrite the
            # committed entry in place to the heard prefix. Checked *after* the
            # cancel/await above because the barge-in can land while the finished
            # turn's ``finally`` is still persisting the trace — the task is not
            # ``done()`` yet, the cancel is swallowed there, and no truncation has
            # run (``_last_interruption_heard_text`` would be set otherwise).
            #
            # Re-save after truncation: the turn's finally already persisted the
            # *pre*-truncation snapshot for serializing providers (jsonl/platform).
            # Live session/memory are mutated in place; without this re-save the
            # stored trace still shows the full unheard reply.
            truncated = False
            try:
                truncated = self._apply_interruption_truncation(ctx=self._last_run_context, replace_last=True)
            except Exception as e:
                logger.warning("turn_truncation_failed", error=str(e), exc_info=True)
            ctx = self._last_run_context
            if ctx is not None:
                # Shielded: the save finishes even when this task is cancelled meanwhile, and that cancellation
                # goes on (the STT loop that interrupts is stopped that way).
                try:
                    await asyncio.shield(self._save_turn_trace(ctx, rewritten=truncated))
                except Exception as e:
                    logger.debug("interrupt_trace_resave_failed", error=str(e))
        if resumed_ctx is not None:
            try:
                await asyncio.shield(self._save_turn_trace(resumed_ctx, rewritten=True))
            except Exception as e:
                logger.debug("interrupt_trace_resave_failed", error=str(e))
        self._turn_finalized_ok = False
        # Defensive: if the cancelled turn's finally aborted mid-way, don't leave
        # a zombie active_user_text for the next detector snapshot.
        if not (self._current_turn_task and not self._current_turn_task.done()):
            self._active_turn_user_text = ""
        if was_active:
            # The cancelled turn's finally (or the in-place path above) computed
            # what the user actually heard.
            heard = self._last_interruption_heard_text
            await self._emit(SessionInterrupted(heard_text=heard))
            self._last_interruption_heard_text = None
            # INFO on purpose: this event makes the client rewrite (or remove,
            # when heard_text is empty) the displayed reply — essential context
            # when a reply "disappears" in the UI.
            logger.info(
                "session_interrupt_emitted",
                heard_text_preview=(heard[:120] if heard else heard),
                heard_bytes=self._turn_heard_bytes,
                dropped_queued_audio=dropped_audio,
                **_trace_debug_fields(),
            )

    async def close(self) -> None:
        """Gracefully shut down the session."""
        if self._closed:
            return
        # A HOLD during a protected window lives in ``_held_user_text``, not
        # the deferred buffer. Merge it the same way a later commit would
        # (refinement replaces, a new fragment is appended) before the hold
        # is cancelled. Only then: any other hold (likely echo or noise the
        # detector parked while the agent spoke, or a fragment no turn took)
        # was never caller speech a turn was going to carry.
        held = (self._held_user_text or "").strip()
        self._held_user_text = None
        if held and (self._deferred_user_text or self._interruptions_suppressed()):
            self._merge_deferred_user_text(held)
        self._closed = True
        self._cancel_hold()
        self._held_user_text = None
        # Words captured while barge-in was off must survive a hang-up. The
        # carried turn will not start; the transcript is the record of them.
        self._keep_deferred_transcript()
        if self._deferred_turn_task is not None and not self._deferred_turn_task.done():
            self._deferred_turn_task.cancel()
        if self._call_terms_task is not None and not self._call_terms_task.done():
            self._call_terms_task.cancel()
        self._stop_event_watch()
        self._stop_end_call()
        # A non-interruptible opener is deliberately outside ``_tts_tasks``, so
        # ``interrupt()`` cannot reach it. The caller has hung up — cut it here
        # (cancelling the flow propagates to its speak task).
        if self._greeting_task is not None and not self._greeting_task.done():
            self._greeting_task.cancel()
        try:
            try:
                await self.interrupt(truncate_completed=False)
            finally:
                # The sentinel stops the run() iterator, also after a close cancelled in the interrupt: nothing else
                # would. The queue is unbounded, so this does not wait.
                self._event_queue.put_nowait(None)
                if self._prepared and self.started_at is None:
                    # A prepared session that never ran has no run() cleanup to close its sockets.
                    await self._close_prepared_adapters()
        finally:
            await self._run_close_callbacks()

    # -- Internal: first-reply warmup -----------------------------------------

    def _start_llm_warmup(self) -> None:
        """Prepare local turn dependencies and start the provider connection in the background.

        The first turn of a session otherwise pays the provider's TCP+TLS
        handshake inside its TTFT (measured: 1.84s cold vs 0.54s warm against
        OpenAI). Only applies to string model specs — a ``TestModel`` (or any
        custom model object) has no provider connection to warm.
        """
        # Prime the process-wide router schema and collectors before the first caller finishes
        # speaking. No model request, run context or credentials are needed to prepare them.
        if isinstance(self.agent, Agent):
            from ..collectors import get_collector_registry
            from ..core.llm.router import _llm_params_model
            from ..state import config_loader  # noqa: F401 — imported by the first RunContext

            get_collector_registry()
            _llm_params_model()

        # Prefer the per-session override (playground model picker) — turns use
        # ``self.model`` the same way. Warming ``agent.model`` alone misses the
        # provider the first reply will actually hit.
        model = self.model or getattr(self.agent, "model", None)
        if not (isinstance(model, str) and "/" in model):
            return

        from ..core.llm import warmup_llm_connection

        self._llm_warmup_task = asyncio.create_task(warmup_llm_connection(model))

    # -- Internal: VAD endpointing fast path ---------------------------------

    async def _maybe_start_endpointer(self) -> None:
        """Arm the local VAD endpointing loop when the pieces exist.

        Needs the ``timbal[voice]`` extra for Silero, plus *some* EOU signal to
        size the delay with: an audio EOU (``score_recent_audio`` with a
        non-None ``audio_eou``), or failing that a text EOU. Silently stays off
        otherwise (warning when explicitly requested). See
        :mod:`timbal.voice.endpointing`.

        Arming without an audio EOU exists because the fast path's job — telling
        the STT to finalize — has nothing to do with *how* the turn end was
        decided, while the coupling meant the configuration that needs it most
        could never have it. A text-only detector on an STT that does not
        endpoint aggressively waits on the provider: measured on
        deepgram-nova/lexical, a spoken account number sat 7.5s from speech end
        to commit, against 750ms for the same audio under ``local``.

        The VAD *evidence* behaviours stay off in that mode — see
        :attr:`_vad_evidence`. Silero being loaded is not a reason to start
        vetoing barge-ins on a detector that has never done so.
        """
        spec = self._vad_endpointing
        if self._predict_during_speech and self._eou_predictor is None:
            self._eou_predictor = self._build_eou_predictor()
            # Flux has no audio detector. Load Smart Turn off the STT reader so
            # the first EagerEndOfTurn does not stall TurnResumed / EndOfTurn
            # behind the checkpoint load.
            if getattr(self.turn_detector, "audio_eou", None) is None and self._predict_audio_load_task is None:
                self._predict_audio_load_task = asyncio.create_task(self._preload_predict_audio())
        if spec is False:
            return
        explicit = spec is not None
        score_fn = getattr(self.turn_detector, "score_recent_audio", None)
        audio_eou = getattr(self.turn_detector, "audio_eou", None)
        has_audio_eou = score_fn is not None and audio_eou is not None
        if not has_audio_eou and not self._has_text_eou():
            if explicit:
                logger.warning(
                    "vad_endpointing_unavailable",
                    reason="turn detector exposes neither an audio nor a text EOU",
                    detector=type(self.turn_detector).__name__,
                )
            return
        if spec is None or spec is True:
            from .endpointing import VadEndpointer

            endpointer = VadEndpointer(
                min_delay_secs=self._endpoint_min_delay_secs,
                stop_silence_secs=self._endpoint_stop_silence_secs,
            )
        else:
            endpointer = spec
        speculative = self.speculative_generation.enabled
        endpointer.bind(
            # No audio EOU: the endpointer falls back to text_score to size the
            # delay rather than skipping the commit entirely.
            score=score_fn if has_audio_eou else _no_audio_score,
            commit=self._endpoint_commit,
            should_commit=self._endpoint_should_commit,
            text_score=self._endpoint_text_score,
            # Only when speculation is on, so a disabled session's endpoint
            # path does not gain an extra await.
            on_score=self._on_likely_eou if speculative else None,
            on_speech_resume=self._on_vad_speech_resume if speculative else None,
        )
        try:
            await endpointer.start(sample_rate=self.audio_input.sample_rate)
        except ImportError as e:
            log = logger.warning if explicit else logger.debug
            log(
                "vad_endpointing_unavailable",
                reason="timbal[voice] extra not installed",
                error=str(e),
            )
            return
        except Exception as e:
            logger.warning("vad_endpointer_start_failed", error=str(e))
            return
        self._endpointer = endpointer
        if self._eou_predictor is not None:
            endpointer.attach_predictor(self._eou_predictor)
        if getattr(self.turn_detector, "streams_audio_eou", False):
            endpointer.attach_anytime(self.turn_detector)
        self._vad_evidence = has_audio_eou
        logger.info(
            "vad_endpointing_active",
            stop_silence_secs=endpointer.stop_silence_secs,
            min_delay_secs=endpointer.min_delay_secs,
            max_delay_secs=endpointer.max_delay_secs,
            driver="audio_eou" if has_audio_eou else "text_eou",
            predict_during_speech=self._eou_predictor is not None,
            anytime=bool(getattr(self.turn_detector, "streams_audio_eou", False)),
        )

    def _build_eou_predictor(self) -> SpeechEouPredictor:
        """Text on each partial, Smart Turn on the detector's audio window."""
        from .predictive_eou import SpeechEouPredictor

        score_fn = getattr(self.turn_detector, "score_recent_audio", None)
        audio_eou = getattr(self.turn_detector, "audio_eou", None)

        async def score_audio() -> float | None:
            if score_fn is None or audio_eou is None:
                return None
            return await score_fn()

        async def score_text(text: str) -> float | None:
            effective = getattr(self.turn_detector, "effective_text_eou", None)
            if callable(effective):
                return await effective(text)
            text_eou = getattr(self.turn_detector, "fallback_text_eou", None)
            if text_eou is None:
                text_eou = getattr(self.turn_detector, "text_eou", None)
            if text_eou is None:
                from .eou import PunctuationEouPredictor

                text_eou = PunctuationEouPredictor()
            return await text_eou.predict_eou(text)

        return SpeechEouPredictor(score_audio=score_audio, score_text=score_text)

    def _has_text_eou(self) -> bool:
        """Whether the detector can score a partial's completeness."""
        return any(
            getattr(self.turn_detector, name, None) is not None
            for name in ("effective_text_eou", "fallback_text_eou", "text_eou")
        )

    def _endpoint_should_commit(self) -> bool:
        """Gate for the endpointer: only force-commit real transcribed speech.

        VAD alone can trigger on echo/noise the STT never heard; requiring a
        partial newer than the last commit means ElevenLabs actually has words
        in its buffer.
        """
        if self._closed:
            return False
        return self._last_partial_at > self._last_commit_at

    async def _endpoint_text_score(self) -> float | None:
        """``P(complete)`` for the latest STT partial, for VAD delay bumping.

        Prefers :meth:`~timbal.voice.LocalAudioTurnDetector.effective_text_eou`
        (Namo blended with lexical) so finished questions don't inflate the
        incomplete-text delay when the model under-scores. Falls back to raw
        ``fallback_text_eou`` / punctuation baseline. Returns ``None`` when
        there is no fresh partial — endpointer keeps the audio-only delay.
        """
        if self._last_partial_at <= self._last_commit_at or not self._latest_partial_text:
            return None
        effective = getattr(self.turn_detector, "effective_text_eou", None)
        if callable(effective):
            return await effective(self._latest_partial_text)
        text_eou = getattr(self.turn_detector, "fallback_text_eou", None)
        if text_eou is None:
            from .eou import PunctuationEouPredictor

            text_eou = PunctuationEouPredictor()
        return await text_eou.predict_eou(self._latest_partial_text)

    async def _endpoint_commit(self) -> None:
        if getattr(self.turn_detector, "streams_audio_eou", False):
            self._endpoint_commit_sent_ns = perf_counter_ns()
        self._endpoint_commit_sent_at = self._endpoint_commit_asked_at = time.monotonic()
        await self.stt.commit()

    # Corroboration window for partial barge-ins: a real >=3-word interruption
    # means >=~1s of actual speech shortly before the partial arrives, so the
    # local VAD must have seen at least this much energy recently. STT can
    # hallucinate plausible multi-word phrases from silence/room noise (Whisper
    # -family behaviour) and those pass every *text* gate — but they carry no
    # mic energy. Same idea as LiveKit's min_interruption_duration / Pipecat's
    # volume-based interruption strategy.
    MIN_BARGE_IN_VAD_SPEECH_SECS = 0.25
    BARGE_IN_VAD_WINDOW_SECS = 2.0

    def _vad_vetoes_barge_in(self, text: str) -> bool:
        """True when the local VAD saw no real speech energy recently.

        Only active when the endpointer (Silero on the mic feed) is armed and
        healthy; otherwise returns False — never make the assistant
        uninterruptible on missing evidence. Speaker echo DOES carry energy, so
        this gate never vetoes echo; the text-similarity check handles that.
        """
        if self._endpointer is None or not self._vad_evidence:
            return False
        speech_secs = self._endpointer.speech_secs_in_window(self.BARGE_IN_VAD_WINDOW_SECS)
        if speech_secs is None or speech_secs >= self.MIN_BARGE_IN_VAD_SPEECH_SECS:
            return False
        # INFO on purpose: a vetoed barge-in is invisible otherwise, and "why
        # didn't it interrupt" / "why did it interrupt" are the two sides of
        # the same debugging session.
        logger.info(
            "stt_partial_barge_in_vetoed",
            reason="no_recent_vad_speech",
            vad_speech_secs=round(speech_secs, 3),
            text_preview=text[:80],
            audio_playing=self._assistant_audio_playing,
        )
        return True

    def _vad_contradicts_recent_partial(self) -> bool:
        """True when the local VAD is healthy and saw no real speech energy
        recently — a fresh STT partial is then a hallucination, not the user
        mid-utterance. Conservative on missing evidence (no endpointer /
        starved VAD → ``False``), mirroring :meth:`_vad_vetoes_barge_in`.
        """
        if self._endpointer is None or not self._vad_evidence:
            return False
        speech_secs = self._endpointer.speech_secs_in_window(self.BARGE_IN_VAD_WINDOW_SECS)
        return speech_secs is not None and speech_secs < self.MIN_BARGE_IN_VAD_SPEECH_SECS

    def _vad_confirms_speech_since(self, since_monotonic: float) -> bool:
        """True when Silero saw real speech *after* ``since_monotonic``.

        HOLD expiry used to call :meth:`_vad_contradicts_recent_partial`, whose
        2s lookback still contains the utterance that armed the hold — so any
        late STT refinement after commit "confirmed" speech and floored every
        short text-complete HOLD at the 2s grace window (live: armed 0.35s,
        expired ~2.0s). Missing VAD → ``False`` (don't stretch; a real resume
        still supersedes via COMMIT). No endpointer → ``True`` so unit tests
        without Silero keep the partial-extends-hold behavior.
        """
        if self._endpointer is None or not self._vad_evidence:
            return True
        window = time.monotonic() - since_monotonic
        if window <= 0:
            return False
        window = min(window, self.BARGE_IN_VAD_WINDOW_SECS)
        speech_secs = self._endpointer.speech_secs_in_window(window)
        return speech_secs is not None and speech_secs >= self.MIN_BARGE_IN_VAD_SPEECH_SECS

    # Trailing window for "the user is still talking right now". Long enough to
    # bridge Silero's between-phoneme dips, short enough that a HOLD fires
    # promptly once they really stop.
    HOLD_VAD_SPEECH_WINDOW_SECS = 0.5
    MIN_HOLD_VAD_SPEECH_SECS = 0.1
    # Ceiling on how long mic energy alone may defer one HOLD. Echo surviving an
    # imperfect canceller carries energy, so without a cap the assistant's own
    # playback could hold a turn open for as long as it speaks.
    HOLD_VAD_MAX_EXTENSION_SECS = 3.0
    HOLD_VAD_RECHECK_SECS = 0.1

    def _hold_vad_extension(self, anchor: float) -> float:
        """Wait for a caption when the caller resumed after the held commit."""
        budget = self.HOLD_VAD_MAX_EXTENSION_SECS - self._hold_vad_extended_secs
        if budget <= 0 or self._endpointer is None:
            return 0.0
        if self._vad_hears_speech_now(anchor):
            return min(self.HOLD_VAD_SPEECH_WINDOW_SECS, budget)
        # A pause between words can age the first syllable out of the
        # window just before its caption arrives. On the first VAD check,
        # give that borderline evidence one short retry, never a full poll.
        if self._hold_vad_extended_secs == 0 and self._vad_hears_speech_now(
            anchor, extra_lookback_secs=self.HOLD_VAD_RECHECK_SECS
        ):
            return min(self.HOLD_VAD_RECHECK_SECS, budget)
        return 0.0

    def _vad_hears_speech_now(self, since_monotonic: float, *, extra_lookback_secs: float = 0.0) -> bool:
        """Silero saw speech in the trailing window plus any extra lookback,
        counting only after ``since_monotonic``.

        Two departures from the neighbouring VAD gates, both because this one
        *triggers* a hold extension instead of corroborating an STT partial:

        Missing evidence returns ``False``, not ``True`` — a permissive default
        would defer every hold to its cap on any session without Silero.

        It does not require :attr:`_vad_evidence` (an audio EOU model). That
        flag guards behaviours that can *suppress* something the user did, like
        vetoing a barge-in, where being wrong makes the assistant
        uninterruptible. Declining to end a turn while the mic is live only
        delays it, by at most :attr:`HOLD_VAD_MAX_EXTENSION_SECS`, and the
        user's own commit supersedes the hold either way — and the text-only
        detectors that lack an audio EOU are exactly the ones whose STT splits
        utterances soonest.

        The anchor matters only for holds shorter than the window: no shipped
        tier is (1.2s is the shortest, and the provider's own silence threshold
        precedes it), but without it a 0.2s hold would count the held
        utterance's own tail as the user resuming and extend on itself.
        """
        if self._endpointer is None:
            return False
        window = min(self.HOLD_VAD_SPEECH_WINDOW_SECS + extra_lookback_secs, time.monotonic() - since_monotonic)
        if window <= 0:
            return False
        speech_secs = self._endpointer.speech_secs_in_window(window)
        return speech_secs is not None and speech_secs >= self.MIN_HOLD_VAD_SPEECH_SECS

    # Silero speech inside a window that still counts as quiet. A stray frame or
    # two is a blip on breath or a click rather than the user resuming, and
    # demanding exactly zero would let one of them keep a stranded transcript
    # hostage for as long as the session lives.
    MAX_QUIET_SPEECH_SECS = 0.1

    # Never look further back than the endpointer keeps speech history for, or a
    # window longer than the buffer would read as silence and convict a real turn.
    MAX_HALLUCINATION_LOOKBACK_SECS = 3.0

    def _mic_speech_since_last_commit(self) -> bool | None:
        """Whether Silero heard the user speak since the previous commit.

        ``None`` means no opinion, and the caller must not suppress on it: no
        endpointer, no reliable startup evidence, or a gap longer than the speech
        history, where "no speech in the buffer" says nothing about the utterance
        that produced this commit.

        Anchored on the last commit rather than a trailing window because a fixed
        window cannot work here. ElevenLabs commits roughly 1.6s after the audio, so
        any window wide enough not to convict a real late commit is also wide enough
        to still contain the *previous* utterance and acquit an invented one. The gap
        since the last commit is the interval the new text must account for.
        """
        if self._endpointer is None:
            return None
        if not self._last_commit_at:
            return False if getattr(self._endpointer, "only_initial_silence", False) is True else None
        window = time.monotonic() - self._last_commit_at
        if window <= 0 or window > self.MAX_HALLUCINATION_LOOKBACK_SECS:
            return None
        speech_secs = self._endpointer.speech_secs_in_window(window)
        if speech_secs is None:
            return None
        return speech_secs >= self.MIN_BARGE_IN_VAD_SPEECH_SECS

    # Trailing window Silero must find quiet before a partial can be called invented.
    # Shorter than the barge-in window because this fires between utterances, where
    # the pause is the signal, not during one.
    HALLUCINATION_QUIET_WINDOW_SECS = 0.5

    def _entity_partial_is_silent(self, anchor: float) -> bool:
        """Only veto an extension when the entire hold has reliable, silent mic history.

        A dropped STT final can re-arm an expired hold at zero while its partial
        still looks fresh. Count from the original hold, so even one frame of
        resumed speech before that drop protects a short digit group. Without
        VAD (e.g. Flux), or with incomplete history, trust the partial as before.
        """
        if self._endpointer is None or not self._vad_evidence:
            return False
        window = time.monotonic() - anchor
        if not 0 < window <= self.MAX_HALLUCINATION_LOOKBACK_SECS:
            return False
        return self._endpointer.speech_secs_in_window(window) == 0

    def _partial_clobbers_stranded(self, text: str) -> bool:
        """A partial that is neither the stranded utterance refined nor backed by mic energy.

        ElevenLabs invents stock phrases on trailing silence — ``"Yeah."``, ``"Yes."``,
        ``"I don't know."`` — and each one costs twice over. It overwrites the real
        utterance the watchdog would have rescued, and it refreshes the staleness anchor
        so the watchdog stays disarmed by the very churn it exists to catch. The
        provider's own VAD silence timer restarts too, so the real words never commit by
        either route: measured on `medical_barge_in`, the interrupting turn was never
        committed by anyone.

        Deliberately narrow, because silence alone does not make a partial invented. The
        watchdog exists for the user who speaks quietly under playback, where an
        over-eager AEC ducks the mic and *neither* the provider VAD nor Silero registers
        an utterance — refusing every uncorroborated partial would break the case the
        thing was built for. So all three must hold: a stranded partial is already
        waiting, the new text is not that one refined, and Silero heard nothing recent.

        The detector still sees the text. Protect both the rescue payload
        and the caption. Deciding whether to interrupt on it is
        :meth:`_vad_vetoes_barge_in`'s job, and it applies a stricter standard.
        """
        if not self._latest_partial_text or self._last_partial_at <= self._last_commit_at:
            return False
        if _is_same_user_utterance_refinement(self._latest_partial_text, text):
            return False
        return self._mic_quiet_for(self.HALLUCINATION_QUIET_WINDOW_SECS)

    def _mic_quiet_for(self, secs: float) -> bool:
        """Silero heard essentially nothing in the trailing ``secs``.

        Missing evidence returns ``False`` — no Silero means no opinion, and the
        caller falls back to transcript staleness.

        Not gated on :attr:`_vad_evidence`, for the reason
        :meth:`_vad_hears_speech_now` is not: that flag guards inferences which
        can *suppress* something the user did. This one only rescues speech that
        would otherwise be lost outright.
        """
        if self._endpointer is None:
            return False
        speech_secs = self._endpointer.speech_secs_in_window(secs)
        return speech_secs is not None and speech_secs <= self.MAX_QUIET_SPEECH_SECS

    # -- Internal: audio → STT ---------------------------------------------

    async def _forward_audio(self, audio_in: AsyncIterable[bytes]) -> None:
        try:
            async for chunk in audio_in:
                if self._record_audio:
                    self._input_audio_chunks.append(chunk)
                if self._recorder is not None:
                    self._recorder.add_mic(chunk)
                self.turn_detector.push_audio(chunk)
                if self._mic_activity is not None:
                    # Mic audio under the agent's own voice is not timed: without
                    # echo cancellation it is the agent, not the caller.
                    self._mic_activity.push(chunk, count=not self.playback.is_playing)
                self._push_predict_pcm(chunk)
                if self._endpointer is not None:
                    self._endpointer.push(chunk)
                await self.stt.push_audio(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("audio_forward_error", error=str(e), exc_info=True)
            await self._emit(SessionError(message=f"Audio input error: {e}"))

    def _settle_consumed_commit(self, text: str) -> None:
        """This commit was handled. Do not synthesize it again later.

        The stranded-partial watchdog treats a caption newer than the last
        commit as speech the provider forgot. An ignored acknowledgement is
        such a caption: Flux already committed it, and a few seconds later the
        watchdog would commit it again, after the backchannel window closed.

        The words are not remembered past the stale window. A later partial
        that is not this utterance, or a later provider commit of the same
        words, is a new turn.
        """
        now = time.monotonic()
        self._consumed_utterance = (text or "").strip()
        self._consumed_utterance_at = now
        self._stale_commit_sent_at = max(self._stale_commit_sent_at, now)
        # A caller event: after the partial before it also in that partial's tick of a coarse clock, where ``now``
        # would read as older, the caller still speaking (and a hangup taken back on the words just dropped).
        self._last_commit_at = max(self._last_commit_at, self._event_stamp())
        self._dropped_commit_text = self._consumed_utterance

    def _is_replay_of_consumed(self, text: str) -> bool:
        """Same utterance as a commit we already handled, still inside its window.

        A provider commit of those words after the window, or after a different
        partial, is a new turn. So is one that carries words past them
        ("Okay." then "Okay. What about 1002?"). The match is not permanent.
        """
        consumed = self._consumed_utterance
        if not consumed or not (text or "").strip():
            return False
        if time.monotonic() - self._consumed_utterance_at > 3.0:
            return False
        return _repeats_consumed(consumed, text)

    def _is_clipped_replay(self, text: str) -> bool:
        """A late caption rolled back the last word of the turn we just took.

        Scribe repeated "Obriu els diumeng" after "Obriu els diumenges." on
        a silent mic. The watchdog turned that fragment into a second request.
        Keep real repeats, new words, numbers and even a single frame of voice.
        """
        if (
            not self._vad_evidence
            or self._endpointer is None
            or not self._taken_commit_at
            or self._last_commit_at != self._taken_commit_at
            or self._last_partial_at > self._last_commit_at
            or self._held_user_text is not None
        ):
            return False
        window = time.monotonic() - self._taken_commit_at
        if not 0 < window <= self.MAX_HALLUCINATION_LOOKBACK_SECS:
            return False
        words = _spoken_words(text)
        if len(words) < 3 or not words[-1].isalpha():
            return False
        last = next((row.text for row in reversed(self._transcript[-2:]) if row.role == "user"), "")
        original = _spoken_words(last)
        return (
            len(original) == len(words)
            and original[:-1] == words[:-1]
            and original[-1].isalpha()
            and original[-1] != words[-1]
            and original[-1].startswith(words[-1])
            and original == _spoken_words(self._latest_partial_text)
            and self._endpointer.speech_secs_in_window(window) == 0
        )

    def _is_replayed_commit_tail(self, text: str) -> bool:
        """A stranded caption repeats the final segment of a merged turn on a silent mic.

        Scribe replayed "Enviaments a Girona" after the answer started. A shorter replay
        ("Enviaments") was dropped in between, so measure silence from the taken turn,
        not from that drop. Only the watchdog skips recovery. Provider finals still count.
        """
        if not self._vad_evidence or self._endpointer is None or self._held_user_text is not None:
            return False
        window = time.monotonic() - self._taken_commit_at
        if not self._taken_commit_at or not 0 < window <= self.MAX_HALLUCINATION_LOOKBACK_SECS:
            return False
        words = _spoken_words(text)
        if len(words) < 3 or words != _spoken_words(self._taken_commit_segment):
            return False
        if not all(word.isalpha() for word in words) or ends_in_number(text) or entity_capture(text) is not None:
            return False
        last = next((row.text for row in reversed(self._transcript) if row.role == "user"), "")
        original = _spoken_words(last)
        return (
            len(original) > len(words)
            and original[-len(words) :] == words
            and self._endpointer.speech_secs_in_window(window) == 0
        )

    def _partial_extends_consumed(self, text: str) -> bool:
        """A trailing caption of a commit we already handled, not new speech."""
        consumed = self._consumed_utterance
        if not consumed or not text.strip():
            return False
        if time.monotonic() - self._consumed_utterance_at > self._stale_partial_commit_secs:
            return False
        return _repeats_consumed(consumed, text)

    async def _sweep_stale_partials(self) -> None:
        """Watchdog: force-commit transcripts the provider never commits.

        Failure mode (seen live): the user speaks quietly while the assistant
        is playing — AEC ducks the near-end audio, the STT still transcribes a
        partial, but neither the provider VAD nor Silero registers an
        utterance. No commit ever fires and the words hang as a "…" caption
        until the session dies. When a partial has gone
        ``_stale_partial_commit_secs`` with no commit and no newer partial,
        force ``stt.commit()`` so the transcript flows through the normal
        ``_handle_committed`` path.

        A *newer partial* is the wrong thing to wait on by itself. ElevenLabs
        hallucinates on trailing silence, and each invented partial both restarts
        its own VAD silence timer — so it never commits — and refreshes this
        watchdog's anchor, so the safety net stays disarmed by the very churn it
        exists to catch. Measured on `medical_barge_in`: partials 1.0-1.2s apart
        (``"Sorry, one more thing."``, ``"Yeah."``, ``"Yeah."``) against a 2.5s
        threshold, and the interrupting turn was never committed at all. So mic
        silence counts too: if the user demonstrably stopped speaking that long
        ago, the provider clearly will not commit, whatever it is still emitting.

        Providers whose ``commit()`` is a no-op (Deepgram Flux) never answer
        that nudge. After a short grace for Finalize-capable providers, we
        synthesize a committed event from the stranded partial text so the
        caption cannot hang forever.
        """
        try:
            while not self._closed:
                await asyncio.sleep(self._stale_partial_poll_secs)
                if self._closed:
                    return
                if self._last_partial_at <= self._last_commit_at:
                    continue
                # One forced commit per stranded partial: an IGNOREd commit
                # does not bump _last_commit_at, so without this guard a noise
                # partial would retrigger a commit every poll.
                if self._last_partial_at <= self._stale_commit_sent_at:
                    continue
                stale_secs = time.monotonic() - self._last_partial_at
                mic_quiet = self._mic_quiet_for(self._stale_partial_commit_secs)
                if stale_secs < self._stale_partial_commit_secs and not mic_quiet:
                    continue
                # Never rescue the assistant's own voice. An IGNOREd commit does
                # not bump _last_commit_at, so suppressed echo still looks like a
                # stranded partial — and this path is where it comes back to life:
                # traced under --aec-leak, "memory access." was refused as echo
                # while the reply played, then synthesized into a turn of its own
                # three seconds later. Nothing downstream catches it, because by
                # then the detector's echo grace window has closed.
                #
                # This rescue exists for user speech an over-eager AEC ducked
                # below the provider's commit threshold, which is the one thing
                # echo is not.
                # Verbatim only, deliberately: this runs outside the detector and so
                # outside its leak latch, and rescuing is the last chance a stranded
                # utterance gets. The traced case was an exact substring anyway.
                if _likely_stt_echo(self._latest_partial_text, self._spoken_assistant_text()):
                    logger.debug("stt_stale_partial_echo_skipped", text_preview=self._latest_partial_text[:80])
                    continue
                self._stale_commit_sent_at = self._event_stamp()
                stranded = self._latest_partial_text
                if self._is_replayed_commit_tail(stranded):
                    logger.debug("stt_stale_partial_tail_skipped")
                    continue
                # INFO on purpose: this is the only trace that a transcript was
                # rescued from a provider that silently refused to commit.
                logger.info("stt_stale_partial_commit", stale_secs=round(stale_secs, 1), mic_quiet=mic_quiet)
                try:
                    await self.stt.commit()
                except Exception as e:
                    logger.warning("stt_stale_partial_commit_failed", error=str(e))
                # Give Finalize-capable providers a beat to emit committed.
                await asyncio.sleep(0.4)
                if self._closed or not stranded:
                    continue
                # The text holding still across the grace is load-bearing, and not
                # merely a guard against racing a mid-flight commit: it is the
                # only thing separating real speech from provider churn. Dropping
                # it (so a partial that mutated inside the 400ms still synthesized)
                # was measured at 4/12 on the ElevenLabs barge-ins versus 7/12
                # with it, and synthesized a hallucinated ``"Yeah."`` as a turn of
                # its own. A stranded turn is better than an invented one.
                if self._latest_partial_text == stranded and self._last_partial_at > self._last_commit_at:
                    logger.info(
                        "stt_stale_partial_synthesized",
                        text_preview=stranded[:80],
                    )
                    await self._handle_committed(stranded)
        except asyncio.CancelledError:
            return

    # -- Internal: during-speech prediction (Flux eager + local audio) ------

    def _push_predict_pcm(self, chunk: bytes) -> None:
        """Keep a mic window for the Flux Smart Turn vote.

        A local audio detector already buffers. Provider mode (Flux) does not,
        and its ``commit()`` cannot be forced, so the vote is scored here when
        an ``EagerEndOfTurn`` arrives.
        """
        if not self._predict_during_speech or not chunk:
            return
        if getattr(self.turn_detector, "audio_eou", None) is not None:
            return
        rate = int(self.audio_input.sample_rate or 16_000)
        limit = int(rate * 2 * 12)
        self._predict_pcm.append(chunk)
        self._predict_pcm_bytes += len(chunk)
        self._predict_pcm_end += len(chunk)
        while self._predict_pcm_bytes > limit and self._predict_pcm:
            dropped = self._predict_pcm.popleft()
            self._predict_pcm_bytes -= len(dropped)

    def _predict_window(self) -> bytes:
        """The Flux vote's mic audio of the caller's current turn (see :meth:`_move_caller_audio_window`)."""
        pcm = b"".join(self._predict_pcm)
        skip = self._predict_turn_start - (self._predict_pcm_end - len(pcm))
        skip += skip & 1  # whole PCM16 samples, counted from the buffer's start
        return pcm[skip:] if skip > 0 else pcm

    def _move_caller_audio_window(self) -> None:
        """A caller turn was taken: Smart Turn scores the next one on its own audio.

        Both windows Smart Turn reads start again here: the local detector's and the
        one kept for the Flux vote. See :meth:`LocalAudioTurnDetector.caller_turn_taken`.
        A turn on Flux's eager words waits for ``EndOfTurn`` (:meth:`_settle_eager_gate`).

        Speech used up without a turn (a backchannel, an answered goodbye, an
        acknowledgement that resumes the reply) does not move them: the caller may
        already be going on past those words, and only a take says they stopped.
        """
        self._predict_turn_start = self._predict_pcm_end
        if self._endpoint_commit_sent_ns:
            # A newer streaming request is already in flight. Its score belongs to the next transcript.
            return
        taken = getattr(self.turn_detector, "caller_turn_taken", None)
        if not callable(taken):
            return
        try:
            taken()
        except Exception as exc:
            # A detector's bookkeeping must not cost the caller the turn being started.
            logger.warning("turn_detector_turn_taken_failed", error=str(exc))

    async def _preload_predict_audio(self) -> None:
        """Load Smart Turn before the first Flux eager event. Never raises."""
        try:
            from .turn_detection import _default_audio_eou

            model = _default_audio_eou()
            if model is not None:
                await model.start(sample_rate=int(self.audio_input.sample_rate or 16_000))
            self._predict_audio_model = model
        except Exception as exc:
            logger.warning("predictive_audio_preload_failed", error=str(exc))
            self._predict_audio_model = None
        finally:
            self._predict_audio_model_loaded = True

    async def _audio_vote(self) -> float | None:
        """Smart Turn ``P(complete)`` if a model and enough audio exist.

        ``None`` means no vote (missing model, still loading, or too little
        audio), not "incomplete". A float below 0.5 holds an early Flux commit.
        A cold load is never awaited here: that would stall the STT reader.
        """
        detector = self.turn_detector
        score = getattr(detector, "score_recent_audio", None)
        if callable(score) and getattr(detector, "audio_eou", None) is not None:
            try:
                return await asyncio.wait_for(score(), 0.25)
            except TimeoutError:
                return None
            except Exception as exc:
                logger.warning("predictive_audio_vote_failed", error=str(exc))
                return None
        if not self._predict_audio_model_loaded:
            return None
        model = self._predict_audio_model
        if model is None or not self._predict_pcm:
            return None
        pcm = self._predict_window()
        rate = int(self.audio_input.sample_rate or 16_000)
        if len(pcm) < rate:
            return None
        try:
            return await asyncio.wait_for(model.predict_complete(pcm, sample_rate=rate), 0.25)
        except TimeoutError:
            return None
        except Exception as exc:
            logger.warning("predictive_audio_vote_failed", error=str(exc))
            return None

    def _eager_confidence_ok(self, confidence: float | None) -> bool:
        if confidence is None:
            return False
        from .predictive_eou import FLUX_COMPLETE

        threshold = self.eager_eot_threshold if self.eager_eot_threshold is not None else FLUX_COMPLETE
        return confidence >= threshold

    async def _cancel_unconfirmed_eager(self) -> None:
        """``TurnResumed`` (or a different final, or the STT ending): the eager words were not the turn.

        Takes them back wherever they are, and only there:

        * a turn started on them (alone, or merged with a held fragment or a deferred prefix), still the
          latest: it is interrupted if it still runs. While none of its reply reached the caller, its row and
          memory entry are retracted and the words it carried before the eager ones go back on hold, so the
          caller's final transcript joins them again; a reply they heard keeps the row, as said;
        * a hold keeps them: they leave the held text (the hold and its timer go if nothing else is left);
        * they wait behind a protected tool (deferred): they leave the deferred text, and the turn that owns
          the tool is not touched.
        """
        text = self._eager_unconfirmed
        if not text:
            return
        self._eager_unconfirmed = None
        self._settle_eager_gate(confirm=False)
        turn, self._eager_turn_task = self._eager_turn_task, None
        row, self._eager_row = self._eager_row, None
        prefix, self._eager_prefix = self._eager_prefix, ""
        appended, self._eager_appended = self._eager_appended, {}
        logger.info("flux_eager_cancelled")
        if "deferred" in appended:
            rest = _without_addition(self._deferred_user_text, appended["deferred"])
            if rest != self._deferred_user_text:
                self._deferred_user_segment = ""
                self._deferred_user_text = rest
        if "held" in appended and self._held_user_text:
            rest = _without_addition(self._held_user_text, appended["held"])
            if rest != self._held_user_text:
                self._held_user_segment = ""
            if rest:
                self._held_user_text = rest  # the timer reads it when it fires
            else:
                self._cancel_hold()
                self._held_user_text = None
                self._hold_armed_timeout_secs = None
        if turn is None or turn is not self._current_turn_task:
            return  # the words started no turn, or a later turn has taken over: nothing of theirs to retract
        timeout = self._hold_armed_timeout_secs or self.hold_timeout_secs
        # Generation may be over while its audio still waits to play: that reply is cut too, and the
        # transcript and memory keep only what the caller heard (nothing, when no byte was played).
        if not turn.done() or self._assistant_active:
            await self.interrupt()
        # Retracted only while nothing of its reply reached the caller: the row is still the last line. A reply
        # they heard (in full, or what the interrupt's truncation kept) stays on screen and in memory with the
        # request it answered, so the history says what the call said.
        if row is None or not self._transcript or self._transcript[-1] is not row:
            if row is not None:
                logger.info("flux_eager_cancel_kept", reason="reply_heard", text_preview=row.text[:80])
            return
        self._transcript.pop()
        await self._emit(TranscriptCommitted(text="", replace=True))
        await self._align_continue_memory(fragment_user_text=row.text)
        if prefix and not self._closed:
            # What the caller said before the eager words is still theirs: held again, so the final transcript
            # (or the hold's own timeout) makes the turn. Only with the row gone: a kept row already says it.
            await self._arm_hold(prefix, timeout)

    async def _handle_provider_prediction(self, event: TranscriptEvent) -> None:
        """Flux ``EagerEndOfTurn`` / ``TurnResumed``.

        Eager, at or above ``eager_eot_threshold`` and not contradicted by
        Smart Turn, starts the turn. Resumed cancels that turn. ``EndOfTurn``
        still arrives as a normal commit and confirms or replaces it.
        """
        kind = "eager" if event.type == "eager" else "resumed"
        if self._eou_predictor is not None:
            self._eou_predictor.note_flux(kind, event.text, event.confidence)
        if kind == "resumed":
            await self._cancel_unconfirmed_eager()
            return
        text = event.text.strip()
        if not text or not self._eager_confidence_ok(event.confidence):
            logger.info(
                "flux_eager_held",
                reason="confidence",
                confidence=event.confidence,
                threshold=self.eager_eot_threshold,
                text_preview=text[:80],
            )
            return
        from .predictive_eou import AUDIO_COMPLETE

        p_audio = await self._audio_vote()
        if p_audio is not None and p_audio < AUDIO_COMPLETE:
            logger.info(
                "flux_eager_held",
                reason="audio_incomplete",
                p_audio=round(p_audio, 3),
                text_preview=text[:80],
            )
            return
        self._settle_eager_gate(confirm=False)  # an earlier eager turn that never confirmed
        self._eager_gate = SpeculativeGate()
        self._eager_gate_text = text
        self._eager_gate_taken = False
        self._eager_commit = True
        buffers_before = {"held": self._held_user_text or "", "deferred": self._deferred_user_text or ""}
        if self._eager_unconfirmed:
            # An earlier eager event is still unconfirmed: its words are no more the caller's than these, so what
            # a retraction gives back is the buffer from before that one.
            for name, addition in self._eager_appended.items():
                buffers_before[name] = addition.before
        active_before = self._active_turn_user_text or ""
        try:
            logger.info(
                "flux_eager_commit",
                confidence=event.confidence,
                p_audio=None if p_audio is None else round(p_audio, 3),
                text_preview=text[:80],
            )
            await self._handle_committed(text)
        finally:
            self._eager_commit = False
        # Only an accepted turn (not IGNORE / echo / hesitation) may suppress
        # the later EndOfTurn. Set this after the detector decides, from what the
        # words changed: a buffer or turn that already said them (a repeat of a
        # confirmed request, deduplicated) gained nothing that TurnResumed may take.
        buffers_after = {"held": self._held_user_text or "", "deferred": self._deferred_user_text or ""}
        held_moved = buffers_before["held"]
        if (
            held_moved
            and not buffers_after["held"]
            and _contains_spoken_words(buffers_after["deferred"], held_moved)
            and _contains_spoken_words(buffers_after["deferred"], text)
        ):
            # The eager words took a held fragment with them into the deferred buffer (a protected tool runs):
            # it was the caller's before them, so it counts as the deferred buffer's "before".
            buffers_before["deferred"] = _merged_deferred(buffers_before["deferred"], held_moved)
        appended: dict[str, _EagerAddition] = {}
        for name, after in buffers_after.items():
            if after != buffers_before[name] and _contains_spoken_words(after, text):
                addition = _eager_addition(buffers_before[name], after, text)
                if addition is not None:
                    appended[name] = addition
        active_after = self._active_turn_user_text or ""
        if (
            self._eager_gate_taken
            or appended
            or (active_after != active_before and _contains_spoken_words(active_after, text))
        ):
            # A turn started on these words (merged with a held fragment or a deferred prefix, too), a hold keeps
            # them, or they wait for a protected tool to finish (deferred): EndOfTurn with the same words releases
            # the tools of the turn they start, anything else cancels them.
            self._eager_unconfirmed = text
            self._eager_appended = appended
        else:
            self._eager_gate = None  # not accepted: no turn waits on it

    def _eager_turn_prefix(self, final_text: str) -> str:
        """What a turn starting on the eager words keeps if they are retracted: its text without what the
        eager event added to the buffer it came from ("Check the booking today. Send a receipt." → "Check
        the booking. Send a receipt."), else the text in front of the eager words."""
        if self._eager_commit:
            # Started by the eager event being handled now: what precedes its words, less what an earlier
            # eager event still unconfirmed added to the buffer it came from (its record is the only one yet).
            prefix = _text_before_spoken_words(final_text, self._eager_gate_text)
            for addition in self._eager_appended.values():
                prefix = _without_addition(prefix, addition)
            return prefix
        for addition in self._eager_appended.values():
            kept = _without_addition(final_text, addition)
            if kept != final_text:
                return kept
        return _text_before_spoken_words(final_text, self._eager_gate_text)

    def _settle_eager_gate(self, *, confirm: bool) -> None:
        """Release (EndOfTurn) or cancel (TurnResumed, a different final) the tools of an eager-started turn."""
        if confirm:
            # Confirmed: the turn is the caller's, nothing of it is taken back later.
            self._eager_turn_task = None
            self._eager_row = None
            self._eager_prefix = ""
            self._eager_appended = {}
        gate, self._eager_gate = self._eager_gate, None
        if gate is None:
            return
        if gate is self._audio_window_gate:
            # A turn was taken on these words (see ``_begin_user_turn``): it is over now, or it was not the turn.
            self._audio_window_gate = None
            if confirm:
                self._move_caller_audio_window()
        if confirm:
            gate.confirm()
        else:
            gate.discard()

    def _eager_gate_for(self, final_text: str) -> SpeculativeGate | None:
        """The gate a turn starting now waits on: the eager commit itself, or the hold it armed expiring."""
        gate = self._eager_gate
        if gate is None or not _contains_spoken_words(final_text, self._eager_gate_text):
            # Not a turn on the eager words (a typed message, a deferred turn): never parked on this gate.
            return None
        if self._eager_commit or self._eager_unconfirmed:
            self._eager_gate_taken = True
            return gate
        return None

    async def _handle_provider_commit(self, text: str, *, created_ns: int | None = None) -> None:
        """``EndOfTurn`` / any committed transcript, confirming an eager turn.

        Confirmation is the same words, ignoring punctuation, of a turn that
        was actually accepted. A longer final transcript cancels the short
        eager turn and starts again, so an ignored or unfinished eager pass
        cannot swallow it.
        """
        pending = self._eager_unconfirmed
        if pending and _same_spoken_words(pending, text):
            self._eager_unconfirmed = None
            self._settle_eager_gate(confirm=True)
            logger.info("flux_eager_confirmed", text_preview=text[:80])
            return
        if pending:
            await self._cancel_unconfirmed_eager()
        await self._handle_committed(text, created_ns=created_ns)

    # -- Internal: STT → turns ---------------------------------------------

    async def _process_stt_events(self) -> None:
        try:
            async for event in self.stt.events():
                if event.type == "partial" and self._is_clipped_replay(event.text):
                    logger.debug("stt_partial_clipped_replay")
                    continue
                if event.type == "partial":
                    text = event.text.strip()
                    # Never arm the stale-partial rescue with a short invention
                    # on a mic that has been silent for the entire call.
                    short = bool(text) and len(text.split()) <= MAX_UNVOICED_COMMIT_WORDS
                    if short and not self._last_commit_at and self._mic_speech_since_last_commit() is False:
                        logger.info("stt_partial_initial_silence")
                        continue
                    self._partials_since_last_commit += 1
                    clobbers = bool(text) and self._partial_clobbers_stranded(text)
                    if clobbers:
                        # INFO on purpose: this is the only trace that a real
                        # utterance was kept alive against provider churn.
                        logger.info(
                            "stt_partial_hallucination_ignored",
                            text_preview=text[:80],
                            stranded_preview=self._latest_partial_text[:80],
                        )
                    elif text:
                        if self._partial_extends_consumed(text):
                            # Keep the caption, but do not re-arm the watchdog.
                            # That is how an ignored "Yeah. Okay." came back
                            # as its own turn two seconds later.
                            self._latest_partial_text = text
                        else:
                            self._consumed_utterance = ""
                            stamp = self._event_stamp()
                            if self._last_partial_at <= self._last_commit_at or _spoken_words(text) != _spoken_words(
                                self._latest_partial_text
                            ):
                                self._partial_words_at = stamp
                            self._last_partial_at = stamp
                            self._latest_partial_text = text
                            self._note_hold_words(text)
                        if self._eou_predictor is not None:
                            self._eou_predictor.note_partial(text)
                        if self._partials_since_last_commit == 1:
                            self._caller_speech_started_at = self._last_partial_at
                        if self._speculative_attempt is not None and not transcripts_equivalent(
                            self._speculative_attempt.text, text
                        ):
                            # The caller kept going. Flux sends TurnResumed for
                            # the same fact; this covers Smart Turn, where the
                            # next partial is the only signal.
                            await self._discard_speculative(reason="speech_resumed")
                        await self._sync_entity_patience(text, partial=True)
                    state = self._turn_state()
                    decision = await self.turn_detector.on_partial(text, state)
                    # A caption can arrive before a real short answer has built
                    # up enough speech for the commit gate. Keep even one frame.
                    silent_caption = (
                        short
                        and state.mic_speech_since_last_commit is False
                        and self._endpointer is not None
                        and self._endpointer.speech_secs_in_window(state.seconds_since_last_commit) == 0
                    )
                    if decision is PartialDecision.BARGE_IN and self._vad_vetoes_barge_in(text):
                        # Hallucinated multi-word partials during TTS (no mic
                        # energy) — do not flash them in the playground caption.
                        # (_vad_vetoes_barge_in already logs stt_partial_barge_in_vetoed.)
                        decision = PartialDecision.IGNORE
                    elif not clobbers and not silent_caption:
                        await self._emit(TranscriptPartial(text=text))
                    if decision is PartialDecision.BARGE_IN:
                        if self._interruptions_suppressed():
                            # Keep the caption. The commit, not this partial, is what
                            # opens the next turn — same as LiveKit keeping the
                            # transcript while allow_interruptions is false.
                            logger.info(
                                "stt_partial_barge_in_suppressed",
                                text_preview=text[:80],
                                interruption_mode=self._active_interruption_mode(),
                                **_trace_debug_fields(),
                            )
                        else:
                            # INFO on purpose: a barge-in cancels TTS and truncates the
                            # committed reply — when debugging "the agent went silent /
                            # the reply vanished", this is the first thing to look for.
                            logger.info(
                                "stt_partial_barge_in",
                                text_preview=text[:80],
                                assistant_chars=len(self._turn_assistant_text),
                                audio_playing=self._assistant_audio_playing,
                            )
                            await self.interrupt()
                elif event.type in ("eager", "resumed"):
                    # One Flux eager stream. Speculative generation holds the
                    # reply until EndOfTurn, so it owns these events when it is
                    # on. During-speech prediction commits from the same events
                    # only when speculation is off. Both still share
                    # flux_eager_threshold for the query param.
                    if self.speculative_generation.enabled:
                        if event.type == "eager" and event.text.strip():
                            await self._maybe_start_speculative(event.text.strip(), source="eager_eot")
                        elif event.type == "resumed":
                            await self._discard_speculative(reason="turn_resumed")
                    elif self._predict_during_speech:
                        await self._handle_provider_prediction(event)
                elif event.type == "committed" and event.text.strip():
                    self._note_heard_language(event.language, event.text)
                    text = event.text.strip()
                    if getattr(self.turn_detector, "streams_audio_eou", False):
                        await self._handle_provider_commit(text, created_ns=getattr(event, "_created_ns", None))
                    else:
                        await self._handle_provider_commit(text)
                elif event.type == "committed":
                    # The STT loop can be busy while the endpointer sends another request. A reply already
                    # queued then neither answers that request nor clears the score that triggered it.
                    if getattr(event, "_created_ns", self._endpoint_commit_sent_ns) < self._endpoint_commit_sent_ns:
                        await self._on_empty_commit()
                        continue
                    stamp = self._event_stamp()
                    if self._commit_asked_at(max(self._commit_event_at, self._empty_commit_at), stamp) is not None:
                        # A request that got nothing back: the score that ended its pause decides no later commit.
                        clear = getattr(self.turn_detector, "anytime_clear", None)
                        if callable(clear):
                            clear()
                        if self._endpoint_commit_sent_ns:
                            self._endpoint_commit_sent_ns = 0
                            self._endpoint_commit_sent_at = None
                    self._empty_commit_at = stamp
                    await self._on_empty_commit()
                elif event.type == "language":
                    self._note_heard_language(event.language, event.text)
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error("stt_event_error", error=str(e), exc_info=True)
            await self._emit(SessionError(message=f"STT error: {e}"))
        # STT stream ended (exhausted, error, or connection lost).
        # An unconfirmed speculative turn is blocked on the tool gate or on
        # held audio. Nothing else will confirm it, so drop it first or this
        # wait sits until the turn timeout.
        if self._speculative_attempt is not None and not self._speculative_attempt.settled:
            await self._discard_speculative(reason="stt_ended")
        # No EndOfTurn will come: an eager turn is cancelled like on TurnResumed, tools and all (discarding
        # only its gate would let the model go on and answer as if the call had been made).
        if self._eager_unconfirmed:
            await self._cancel_unconfirmed_eager()
        self._settle_eager_gate(confirm=False)
        # Wait for the last turn to finish before closing so AgentTextDone is emitted.
        if self._current_turn_task is not None and not self._current_turn_task.done():
            with contextlib.suppress(Exception):
                await reap(self._current_turn_task)
        await self.close()

    def _turn_state(self) -> TurnState:
        """Snapshot of session state for :class:`TurnDetector` decisions."""
        now = time.monotonic()
        holding = self._held_user_text is not None
        # While HOLDing an incomplete commit, expose it as the active user text
        # so the next commit can refine/merge against it — but do NOT fold HOLD
        # into assistant_active (that breaks hallucination filters + refinements).
        active = self._held_user_text if holding else self._active_turn_user_text
        # As the caller hears it: an unconfirmed speculative reply is silence (its audio is held), so the
        # caller's "Okay." to the question they heard is an answer, not a backchannel over the agent, and an
        # unfinished phrase is held as it would be without speculation.
        assistant_active = self._assistant_heard_speaking()
        if assistant_active:
            self._last_assistant_active_at = max(self._last_assistant_active_at, now)
        # The last moment the caller could hear the assistant: a snapshot taken while it was active, or when
        # the audio sent so far finished playing (gapless real time), whichever is later.
        last_audible = max(self._last_assistant_active_at, min(now, self._audio_plays_until))
        return TurnState(
            assistant_active=assistant_active,
            audio_playing=self._assistant_audio_playing,
            assistant_text=self._spoken_assistant_text(),
            active_user_text=active,
            seconds_since_turn_start=now - self._turn_started_at,
            seconds_since_last_commit=now - self._last_commit_at,
            seconds_since_assistant_active=(
                None if assistant_active or not last_audible else max(0.0, now - last_audible)
            ),
            mic_speech_since_last_commit=self._mic_speech_since_last_commit(),
            partials_since_last_commit=self._partials_since_last_commit,
            holding=holding,
            assistant_asked=self._assistant_asked(),
        )

    def _last_assistant_line(self) -> str:
        """The assistant's last transcript line (a finished reply; an interrupted one keeps only what was heard)."""
        for entry in reversed(self._transcript):
            if entry.role == "assistant":
                return entry.text or ""
            if entry.role == "user":
                return ""
        return ""

    async def configure_endpointing(
        self,
        *,
        eot_threshold: float | None = None,
        eot_timeout_ms: int | None = None,
        eager_eot_threshold: float | None = None,
    ) -> None:
        """Raise or restore Flux end-of-turn knobs on the live socket.

        Sends Deepgram's ``Configure`` message when the STT adapter implements
        ``configure_turn`` (Flux). Other adapters ignore it. Use this for a
        hesitation-heavy stretch (higher ``eot_threshold``, longer
        ``eot_timeout_ms``). The same keys in ``stt_extra`` set them at
        connect time.

        While an entity capture is open, the values are remembered and applied
        when the capture ends. The capture itself keeps Flux at
        ``eot_threshold`` 1.0 (natural end-of-turn suppressed) and a silence
        backstop of at least ``entity_patience_secs``, and eager events stay
        dropped until then. Deepgram cannot unset eager mid-call; patience
        ignores ``EagerEndOfTurn`` locally instead.

        https://developers.deepgram.com/docs/flux/configure
        """
        if eot_threshold is not None:
            self._flux_eot_threshold = float(eot_threshold)
        if eot_timeout_ms is not None:
            self._flux_eot_timeout_ms = int(eot_timeout_ms)
        if eager_eot_threshold is not None:
            self._flux_eager_eot_threshold = float(eager_eot_threshold)
            self._flux_eager_dirty = True
        if self._entity_kind is not None:
            await self._push_flux_patience(active=True, force=True)
            return
        # Eager must stay ≤ eot_threshold. Sending the current threshold with
        # it lets the adapter clamp instead of letting Flux reject the message.
        send_eot = eot_threshold is not None or eager_eot_threshold is not None
        await self._send_flux_thresholds(
            eot_threshold=self._flux_eot_threshold if send_eot else None,
            eot_timeout_ms=self._flux_eot_timeout_ms if eot_timeout_ms is not None else None,
            eager_eot_threshold=self._flux_eager_eot_threshold if eager_eot_threshold is not None else None,
            patient=False,
        )
        if eager_eot_threshold is not None:
            self._flux_eager_dirty = False

    async def _sync_entity_patience(self, text: str, *, partial: bool = False) -> None:
        """Track an open entity and match Flux / the VAD floor to it.

        No-op when ``entity_patience`` is off, so partials and commits are
        untouched. ``text`` empty means the capture is over (turn started).
        """
        if not self.entity_patience:
            return
        # During a hold, a new group ("seis", "Z") is read after the parked fragment: alone it is too short
        # to count, and patience would flap off and on in the middle of the number. A caption that is
        # still growing ignores the trailing letter of an unfinished word.
        kind = entity_capture_with_held(self._held_user_text, text, partial=partial) if text else None
        self._entity_kind = kind
        if self._endpointer is not None:
            self._endpointer.patience_floor_secs = self.entity_patience_secs if kind else None
        try:
            self.stt.eager_suppressed = kind is not None
        except Exception:
            logger.debug("entity_patience_eager_flag_failed")
        await self._push_flux_patience(active=kind is not None)

    async def _push_flux_patience(self, *, active: bool, force: bool = False) -> None:
        if not force and active == self._flux_patience_sent:
            return
        if active:
            timeout_ms = max(int(round(self.entity_patience_secs * 1000)), int(self._flux_eot_timeout_ms))
            ok = await self._send_flux_thresholds(
                eot_threshold=max(self._flux_eot_threshold, FLUX_PATIENCE_EOT_THRESHOLD),
                eot_timeout_ms=timeout_ms,
                patient=True,
            )
        else:
            ok = await self._send_flux_thresholds(
                eot_threshold=self._flux_eot_threshold,
                eot_timeout_ms=int(self._flux_eot_timeout_ms),
                eager_eot_threshold=self._flux_eager_eot_threshold if self._flux_eager_dirty else None,
                patient=False,
            )
            if ok:
                self._flux_eager_dirty = False
        if not ok:
            return
        self._flux_patience_sent = active
        if not callable(getattr(self.stt, "configure_turn", None)):
            logger.info("entity_patience", active=active, kind=self._entity_kind)
            return
        logger.info(
            "entity_patience",
            active=active,
            kind=self._entity_kind,
            eot_threshold=FLUX_PATIENCE_EOT_THRESHOLD if active else self._flux_eot_threshold,
            eot_timeout_ms=(
                max(int(round(self.entity_patience_secs * 1000)), int(self._flux_eot_timeout_ms))
                if active
                else int(self._flux_eot_timeout_ms)
            ),
        )

    async def _send_flux_thresholds(
        self,
        *,
        eot_threshold: float | None,
        eot_timeout_ms: int | None,
        eager_eot_threshold: float | None = None,
        patient: bool,
    ) -> bool:
        configure = getattr(self.stt, "configure_turn", None)
        if not callable(configure):
            return True
        if eot_threshold is None and eot_timeout_ms is None and eager_eot_threshold is None:
            return True
        try:
            sent = await configure(
                eot_threshold=eot_threshold,
                eot_timeout_ms=eot_timeout_ms,
                eager_eot_threshold=eager_eot_threshold,
                patient=patient,
            )
        except Exception as e:
            logger.warning("entity_patience_configure_failed", error=str(e))
            return False
        # False: never reached the socket, so the next sync tries again.
        return sent is not False

    def _cancel_hold(self) -> None:
        if self._hold_task is not None and not self._hold_task.done():
            self._hold_task.cancel()
        self._hold_task = None

    def _drop_hold(self) -> None:
        """Forget a held fragment: a decision on the commit that superseded it consumed it."""
        self._cancel_hold()
        self._held_user_text = None
        self._hold_armed_timeout_secs = None

    def _silence_since_speech(self) -> float:
        """Seconds since the local VAD last heard the caller; 0 without VAD evidence."""
        last_speech_at = getattr(self._endpointer, "last_speech_at", None)
        last_speech = last_speech_at() if callable(last_speech_at) else None
        return 0.0 if last_speech is None else max(0.0, time.monotonic() - last_speech)

    def _caller_quiet_since(self, t: float) -> bool:
        """The local VAD heard no speech after monotonic time ``t``.

        False whenever it cannot tell: no VAD, a starved one, or ``t`` before it started.
        """
        heard_since = getattr(self._endpointer, "heard_speech_since", None)
        # Two frames, as the endpointer's resumed speech: one is a breath or a click.
        return callable(heard_since) and heard_since(t, frames=2) is False

    def _note_hold_words(self, text: str) -> None:
        """Remember new words even when another caption or commit replaces them before the next audio poll."""
        held = self._hold_release_for
        if held and self._held_user_text == held and not self._hold_more_words and not _only_held_words(held, text):
            self._hold_more_words = True

    @staticmethod
    def _commit_quiet_anchor(arrived: float, asked_at: float | None) -> float:
        """Since when the caller must be quiet for a commit's hold to end early.

        A commit that was asked for (the endpointer after a pause it watched, or the STT adapter's own rule) holds
        the audio sent until it was asked: speech after that is not in it. One the provider made by itself, from
        its arrival: the provider decided when its audio ended, which only it knows. Words said and finished
        between that decision and the arrival are caught by their transcript (see :meth:`_hold_wait`); words
        still being said are speech after it.
        """
        return asked_at if asked_at is not None else arrived

    def _hold_release_anchors(self, text: str, quiet_since: float, commit_at: float) -> tuple[float, float]:
        """Since when a hold of ``text`` must have been quiet, and without new words, to end early.

        From this commit, unless it holds the words already held (a refinement that kept them while the caller
        restarts, a twin): then from when they were first held, as an ignored commit keeps them. Words said since
        are still since then.
        """
        if (
            self._held_user_text is not None
            and self._hold_partial_since > 0
            and _normalize_spoken(text) == _normalize_spoken(self._held_user_text)  # "my order" / "My order."
        ):
            return self._hold_quiet_since, self._hold_partial_since
        return quiet_since, commit_at

    # A requested commit's answer comes within this: live, Scribe and Nova answered 373 requests in at most 0.4 s.
    COMMIT_ANSWER_SECS = 1.0

    def _commit_asked_at(self, after: float, arrived: float) -> float | None:
        """When the commit that arrived at ``arrived`` was asked for, if it answers a request.

        The STT adapter's record of its last request when it keeps one (``last_commit_requested_at``: it knows a
        request it skipped), else the endpointer's. A request answers the first commit after it, empty or not
        (``after``), and only one that comes within :attr:`COMMIT_ANSWER_SECS`: one that got nothing back is not
        when a later commit the provider made by itself was asked for.
        """
        sent = getattr(self.stt, "last_commit_requested_at", _NO_RECORD)
        if sent is not None and not isinstance(sent, float):
            sent = self._endpoint_commit_sent_at  # the adapter keeps no record
        if not isinstance(sent, float) or not 0 <= arrived - sent <= self.COMMIT_ANSWER_SECS:
            return None
        # An older queued reply can have been processed after this request went out. Scribe stamps its
        # own send just after the endpointer requested it, sometimes in the same clock tick.
        pending = self._endpoint_commit_sent_at
        if sent <= after and not (self._endpoint_commit_sent_ns and pending is not None and sent >= pending):
            return None
        return sent

    def _reply_in_the_way(self) -> bool:
        """A reply the caller hears or will hear, the greeting or an idle prompt: no early release over it.

        Not an unconfirmed speculative reply: it is on the held words, its audio waits for the hold to end, and
        ending the hold early is what confirms it.
        """
        hold = self._audio_hold
        return (
            self._assistant_heard_speaking()
            or self._greeting_speaking
            or self._idle_prompt_speaking
            or self._greeting_pending_bytes() > 0
            or (self._greeting_task is not None and not self._greeting_task.done())
            # Speech still being synthesized, before its first byte plays: the caller will hear it, unless it is
            # the speculative reply whose audio the hold keeps.
            or (bool(self._tts_tasks) and (hold is None or hold.released))
        )

    async def _hold_wait(self, secs: float, release: bool, quiet_since: float, partial_since: float = 0.0) -> bool:
        """Sleep ``secs``; with ``release``, wake early once the streaming audio model reads the pause as done (True).

        Only while the caller has said nothing since ``quiet_since`` (the held fragment's end) and no transcript
        arrived after ``partial_since`` (the commit): speech after it is more of the turn, which its own commit
        settles (merge or supersede), and its transcript may still be on the way. Never while a reply is in flight
        or audible, which the full hold would not cut that soon either, and never once the held text is not the one
        the release was granted on.
        """
        check = getattr(self.turn_detector, "audio_says_done", None) if release else None
        if not callable(check):
            await asyncio.sleep(secs)
            return False
        poll = float(getattr(self.turn_detector, "anytime_poll_secs", 0.08))
        deadline = time.monotonic() + secs

        def may_release() -> bool:
            held = self._hold_release_for or ""
            if (
                self._held_user_text != self._hold_release_for
                # New words since the commit, captioned or committed. A commit may come with no caption before it,
                # and an ignored one ("um") still says the caller went on.
                or self._hold_more_words
                or (self._last_partial_at > partial_since and not _only_held_words(held, self._latest_partial_text))
                or (self._caller_commit_at > partial_since and not _only_held_words(held, self._caller_commit_text))
                # Extensions and re-arms keep the original anchor, even after the VAD's rolling window passes.
                or not self._caller_quiet_since(quiet_since)
            ):
                return False
            return True

        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            await asyncio.sleep(min(poll, left))
            if time.monotonic() >= deadline:
                return False
            if not may_release():
                # Spoke again, or the held text changed: no early release for this hold; the timer and the
                # resumed-speech checks decide.
                await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                return False
            if self._reply_in_the_way():
                continue
            silence = max(self._silence_since_speech(), time.monotonic() - quiet_since)
            # The read is a model step on an executor: bounded by the deadline, which a plain timer would keep. One
            # left running finishes on its own; its answer is not needed.
            read = asyncio.ensure_future(check(silence))
            try:
                done = await asyncio.wait_for(asyncio.shield(read), max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                read.add_done_callback(_drop_result)
                return False
            except asyncio.CancelledError:
                read.add_done_callback(_drop_result)
                raise
            except Exception as e:
                logger.warning("hold_audio_release_failed", error=str(e))
                await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                return False
            # The read took a model step: what it checked may have changed meanwhile.
            if done and time.monotonic() < deadline and not self._reply_in_the_way():
                if not may_release():
                    await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                    return False
                return True

    async def _arm_hold(
        self,
        text: str,
        timeout_secs: float,
        *,
        segment: str = "",
        release_on_audio: bool = False,
        quiet_since: float | None = None,
        partial_since: float | None = None,
        continues: bool = False,
        deadline: float | None = None,
    ) -> None:
        """Defer starting a turn until more speech arrives or ``timeout_secs`` elapses.

        ``release_on_audio``: the audio model called the fragment unfinished, so a streaming model reading the pause
        as done later ends the wait early (:attr:`CommitDecision.release_on_audio_eou`, :meth:`_hold_wait`). The
        checks for resumed speech below still run before the turn starts. Never for a dictated number or code,
        whatever ``entity_patience`` says. ``quiet_since``: when the held fragment ended
        (:meth:`_commit_quiet_anchor`; re-arming the same fragment, the time it was first measured from).
        ``partial_since``: re-arming the same fragment, the commit it was first held on: words captioned after that
        commit stop the release even when a commit of theirs was ignored meanwhile.
        ``continues``: the hold armed last goes on (a commit dropped while it ran): speech since its own commit
        still extends it, and its VAD extension budget is not given back. ``deadline``: the ``_hold_deadline`` the
        caller computed ``timeout_secs`` from, kept as it is (a second clock read would move it by a tick).
        """
        self._cancel_hold()
        self._held_user_text = text
        self._held_user_segment = segment
        self._hold_armed_timeout_secs = timeout_secs
        self._hold_release_for = text if release_on_audio else None
        self._hold_deadline = time.monotonic() + timeout_secs if deadline is None else deadline
        self._stamp_taken_commit()
        if quiet_since is None:
            quiet_since = self._commit_quiet_anchor(
                self._commit_event_at if self._commit_event_at > 0 else time.monotonic(), None
            )
        self._hold_quiet_since = quiet_since

        # Anchor for "user resumed speaking": partials older than the commit
        # event are the held fragment's own trailing refinements and must not
        # stretch the hold (they otherwise floor every expiry at the grace
        # window instead of ``timeout_secs``).
        if continues and self._hold_anchor > 0:
            anchor = self._hold_anchor
        else:
            anchor = self._commit_event_at if self._commit_event_at > 0 else time.monotonic()
            self._hold_vad_extended_secs = 0.0
        self._hold_anchor = anchor
        release_partial_since = anchor if partial_since is None else partial_since
        if release_partial_since != self._hold_partial_since:
            self._hold_more_words = False
        self._hold_partial_since = release_partial_since
        # Flux has no local VAD, so the grace below would never see "the caller
        # resumed" and a dictation hold would expire between digit groups.
        # A partial that is not the held fragment captioned again is new speech
        # (after a Flux EndOfTurn the next group is a new, shorter transcript);
        # a repeated caption of the same fragment is not, and must not pin the hold open.
        entity_hold = self.entity_patience and entity_capture(text) is not None
        held_text = text
        release = release_on_audio and entity_capture(text) is None

        async def _expire() -> None:
            me = asyncio.current_task()
            try:
                remaining = timeout_secs
                released = False
                while True:
                    if await self._hold_wait(remaining, release and not released, quiet_since, release_partial_since):
                        # Once per hold: if the checks below extend it, the wait after that is a plain timer.
                        released = True
                        logger.info(
                            "stt_hold_released_audio_eou",
                            text_preview=held_text[:120],
                            timeout_secs=timeout_secs,
                            silence_secs=round(self._silence_since_speech(), 3),
                        )
                    if entity_hold:
                        since_entity_partial = time.monotonic() - self._last_partial_at
                        partial = self._latest_partial_text
                        if (
                            self._last_partial_at > anchor
                            and since_entity_partial < self.entity_patience_secs
                            and not repeats_held(held_text, partial)
                            and not self._entity_partial_is_silent(anchor)
                            # The agent's own reply leaking back during playback is not the caller.
                            and not _likely_stt_echo(partial, self._spoken_assistant_text())
                        ):
                            remaining = self.entity_patience_secs - since_entity_partial
                            logger.debug(
                                "stt_hold_extended_entity",
                                remaining=round(remaining, 3),
                                timeout_secs=timeout_secs,
                            )
                            continue
                    # Never fire mid-utterance: a *new* STT partial since the
                    # commit means the user resumed speaking, and their commit
                    # is about to merge with / supersede this hold. Require
                    # post-commit mic energy — not "any speech in the last 2s",
                    # which still includes the held utterance itself and used
                    # to stretch every short HOLD out to the grace window.
                    since_partial = time.monotonic() - self._last_partial_at
                    if (
                        self._last_partial_at > anchor
                        and since_partial < self._hold_partial_grace_secs
                        and self._vad_confirms_speech_since(anchor)
                    ):
                        remaining = self._hold_partial_grace_secs - since_partial
                        logger.debug(
                            "stt_hold_extended",
                            remaining=round(remaining, 3),
                            timeout_secs=timeout_secs,
                        )
                        continue
                    # Mic says the user is still going but the STT has not caught
                    # up. Waiting for a partial loses this race whenever the
                    # provider commits on a short silence: measured on
                    # ElevenLabs at a 0.3s VAD threshold, an interior pause
                    # committed the fragment and the next one's audio was in
                    # flight ~1.3s before any partial existed to extend on, so
                    # a 1.2s hold fired mid-sentence and split the utterance.
                    remaining = self._hold_vad_extension(anchor)
                    if remaining > 0:
                        self._hold_vad_extended_secs += remaining
                        logger.debug(
                            "stt_hold_extended_vad",
                            remaining=round(remaining, 3),
                            extended_secs=round(self._hold_vad_extended_secs, 3),
                            timeout_secs=timeout_secs,
                        )
                        continue
                    break
            except asyncio.CancelledError:
                return
            # A refine/re-arm may have replaced us — do not wipe the new hold.
            if self._hold_task is not me:
                return
            async with self._user_turn_lock:
                # Re-check under the lock: a tap/commit can cancel us after we
                # woke and before we claim the turn.
                if self._hold_task is not me or self._closed:
                    return
                held, held_segment = self._held_user_text, self._held_user_segment
                self._held_user_text = None
                self._held_user_segment = ""
                self._hold_armed_timeout_secs = None
                self._hold_task = None
                if not held:
                    return
                # A HOLD exists because the fragment looked incomplete. If it is
                # still just a dangling token ("I", "the", "and") when the timer
                # fires, promoting it to a user turn invents ghost replies
                # (live: force-committed "I" → "The capital of France is Paris.").
                from .eou import _DANGLING_TOKENS, _WORD_RE

                words = _WORD_RE.findall(held)
                if len(words) == 1 and words[0].lower() in _DANGLING_TOKENS:
                    logger.info(
                        "stt_hold_expired_dropped",
                        text_preview=held[:120],
                        timeout_secs=timeout_secs,
                        reason="dangling_token",
                        **_trace_debug_fields(),
                    )
                    return
                logger.info(
                    "stt_hold_expired",
                    text_preview=held[:120],
                    timeout_secs=timeout_secs,
                    **_trace_debug_fields(),
                )
                if self._interruptions_suppressed():
                    # The fragment is real speech. Do not cut the protected tool
                    # or the uninterruptible reply to deliver it.
                    self._defer_held_user_speech(held, segment=held_segment)
                    return
                if self._hangup_open and _answers_farewell(held, self._hangup_line()):
                    # As on the commit path: an answer to the goodbye, not a turn.
                    logger.info("end_call_caller_ack", action="hold_expired", text_preview=held[:160])
                    self._settle_consumed_commit(held)
                    return
                with self._scheduler.holding():
                    if self._speculative_matches(held):
                        await self._confirm_speculative(held, vad_endpointed=False, segment=held_segment)
                        return
                    await self.interrupt()
                    if self._closed:
                        return
                    self._cancel_turn.clear()
                    await self._begin_user_turn(
                        self._take_deferred_prefix(held), replace_user_entry=False, segment=held_segment
                    )

        self._hold_task = asyncio.create_task(_expire())
        logger.info(
            "stt_hold_armed",
            text_preview=text[:120],
            timeout_secs=timeout_secs,
            **_trace_debug_fields(),
        )

    async def _begin_user_turn(
        self,
        final_text: str,
        *,
        replace_user_entry: bool,
        segment: str = "",
        vad_endpointed: bool = False,
        predictive_endpoint: bool = False,
    ) -> None:
        """Record ``final_text`` and start an agent turn.

        The patience window has closed (the entity finished, or the hold
        timed out), so Flux eager and the conversational end-of-turn knobs
        come back before this reply — the next utterance is not still "in" the
        number that just committed.

        Caller is responsible for ``interrupt()`` / clearing ``_cancel_turn``
        when an in-flight reply must be stopped first (HOLD expiry is usually
        idle; CONTINUE/NEW_TURN paths interrupt before calling this).
        """
        if self._closed:
            # Final gate: callers await (detector, interrupt) between their own
            # _closed checks and here; never start an agent turn after close().
            logger.debug("stt_turn_dropped_session_closed", text_preview=final_text[:80])
            return
        if self._handover_status is not None:
            # A bridge handed the caller over, or may have: what is said now is for the person, not the agent.
            logger.info("stt_turn_dropped_handed_over", status=self._handover_status, text_preview=final_text[:80])
            return
        self._continuation_note = ""
        tail = (self._unheard_tail or "").strip()
        resumable = bool(tail) and self._unheard_tail_resumable
        reply, self._unheard_tail_reply = self._unheard_tail_reply, None
        self._unheard_tail = ""
        self._unheard_tail_resumable = False
        # A pure acknowledgement did not ask for anything new, so the unplayed
        # end of a finished reply is spoken as audio. Any other commit is the
        # request: the heard prefix is already the history entry, and the
        # leftover text is not put in the prompt.
        if resumable and false_interrupt_followup(final_text):
            await self._resume_unheard_tail(tail, reply=reply)
            return
        # A turn of its own: a barge-in over this one is not over the tail.
        self._resumed_tail = None
        await self._sync_entity_patience("")
        self._turn_vad_endpointed = vad_endpointed
        self._turn_predictive_endpoint = predictive_endpoint
        self._turn_stt_latency = self._pending_stt_latency
        self._pending_stt_latency = None
        self._stamp_taken_commit(segment)
        # A confirmed real turn closes the speculative budget for this utterance.
        self._speculative_attempts = 0
        self._caller_speech_started_at = None
        if replace_user_entry and self._transcript and self._transcript[-1].role == "user":
            self._transcript[-1] = TranscriptEntry(role="user", text=final_text)
        else:
            self._transcript.append(TranscriptEntry(role="user", text=final_text))
            replace_user_entry = False
        self._note_caller_utterance(final_text, grown=replace_user_entry)
        await self._emit(TranscriptCommitted(text=final_text, replace=replace_user_entry))
        self._active_turn_user_text = final_text
        self._turn_eou_at = time.monotonic()
        # Busy from here, not from the task's first step: a turn queued behind a cut one would slip in between.
        self._scheduler.turn_started()
        gate = self._eager_gate_for(final_text)
        if gate is None:
            self._move_caller_audio_window()
        else:
            # On Flux's eager words: ``TurnResumed`` may take this turn back while the caller goes on with the
            # same utterance, whose next vote needs all of it. The windows move when EndOfTurn confirms the gate.
            self._audio_window_gate = gate
        # Only an eager turn passes the gate, so an override of ``_run_turn(user_text)`` keeps working.
        task = self._spawn_session_task(
            self._run_turn(final_text, tool_gate=gate) if gate is not None else self._run_turn(final_text)
        )
        if gate is not None:
            self._eager_turn_task = task
            self._eager_row = self._transcript[-1] if self._transcript else None
            self._eager_prefix = self._eager_turn_prefix(final_text)
            # The words now live in this turn's row: a retraction takes them back from there.
            self._eager_appended = {}
        task.add_done_callback(self._turn_task_done)
        self._current_turn_task = task
        logger.debug(
            "stt_turn_task_created",
            text_preview=final_text[:120],
            **_trace_debug_fields(),
        )

    def _reset_tool_interruption(self) -> None:
        """Clear this turn's barge-in latch. Carried caller speech stays.

        A paused ``disable_during_tool_and_turn`` tool owes nothing here: the
        turn that resumes it latches its own reply when the tool finishes.
        """
        self._release_unfinished_tool_batch()
        self._turn_uninterruptible_reply = False

    def _release_unfinished_tool_batch(self) -> None:
        """Drop an in-flight tool batch that will never see its OutputEvent.

        Timeout, ``announce="interrupt"``, and cancel end the turn without one.
        Leaving the counter raised would keep barge-in off for the rest of the call.
        """
        if self._turn_tool_batch_inflight > 0:
            self._close_tool_busy_span()
        self._turn_tool_call_ids = set()
        self._turn_open_tools = {}
        self._turn_unmatched_arms = {}
        self._turn_tool_batch_inflight = 0
        self._turn_tool_batch_mode = "allow"

    def _tool_interruption_mode(self, name: str) -> str:
        """``allow`` unless this iteration's resolved tools say otherwise."""
        modes = self._tool_interruption_modes
        mode = modes.get(name) if isinstance(modes, dict) else None
        if mode not in _INTERRUPTION_RANK:
            mode = None
            for tool in getattr(self.agent, "tools", None) or []:
                if getattr(tool, "name", None) == name:
                    candidate = getattr(tool, "interruption_mode", "allow")
                    if candidate in _INTERRUPTION_RANK:
                        mode = candidate
                    break
        mode = mode or "allow"
        # A bridge is never cut by the caller talking over its ring: the dial would go on, and the agent would
        # never learn how it ended. By name, as the session may not have the tool object.
        if _is_bridge_tool_name(name) and _INTERRUPTION_RANK[mode] < _INTERRUPTION_RANK["disable_during_tool"]:
            mode = "disable_during_tool"
        return mode

    def _tracked_tool_path(self, path: str) -> str | None:
        """The tool path relative to the session agent, for direct tools and nested bridges.

        Only direct tools can match the top-level model's announcements. Keeping
        the parent path on nested bridges gives each its own count even when
        a direct bridge is waiting to start. Other nested tools follow their parent.
        """
        if not isinstance(path, str):
            return None
        agent_path = getattr(self.agent, "_path", None)
        if isinstance(agent_path, str):
            prefix = agent_path + "."
            if not path.startswith(prefix):
                return None
            rest = path[len(prefix) :]
        else:
            # An agent seen only through its events (one that runs elsewhere has no path of its own here): its
            # direct tools are ``<root>.<name>``.
            _, dot, rest = path.partition(".")
            if not dot:
                return None
        if "." in rest and not _is_bridge_tool_name(rest.rpartition(".")[2]):
            return None
        return rest if rest and rest != "llm" else None

    def _note_tool_call(
        self, name: str, call_id: str, arguments: Any = None, *, step_tools: list | None = None
    ) -> None:
        """Count one LLM tool call toward this turn's parallel batch.

        Called when the call is announced, before the tool starts, so a barge-in
        in that gap cannot cancel a tool that opted out. ``call_id`` dedupes a
        streaming ``ToolUse`` delta and the same call on the output message.

        A ``call_tool`` dispatch (``tool_search="dispatch"``) runs, starts and
        finishes as its target: it is counted under the target's name, once its
        arguments name it. Until they do (a delta still streaming) it is not
        counted: the call on the output message, or the target's start, does it.
        A dispatch is a call of the step's dispatcher (``step_tools``, the tools
        that model call was given): an agent tool of its own named ``call_tool``
        takes the name, the dispatcher another, and a call of that tool runs it.
        A dispatch the agent would not rewrite (no such tool, arguments that are
        not an object) is not counted either: the dispatcher answers it itself,
        and its own start and output count it then.
        """
        if not name or not call_id or call_id in self._turn_tool_call_ids:
            return
        if (
            getattr(self.agent, "tool_search", None) == "dispatch"
            and is_call_tool_name(name)
            and (step_tools is None or is_dispatcher(step_tools, name))
        ):
            target = self._dispatch_target(arguments)
            if target is None:
                return
            name = target
        self._turn_tool_call_ids.add(call_id)
        self._turn_unmatched_arms[name] = self._turn_unmatched_arms.get(name, 0) + 1
        self._arm_tool_batch(name)

    def _dispatch_target(self, arguments: Any) -> str | None:
        """The tool a ``call_tool`` dispatch runs, checked as ``Agent._dispatched`` checks it, or None.

        None while the arguments are still streaming, and for a call the agent leaves to the dispatcher: a
        name that is not one of the run's tools (``_resolved_tool_names``, set where the agent resolves
        them), or ``arguments`` that are not an object (left out or null is an empty one).
        """
        if isinstance(arguments, str):
            with contextlib.suppress(ValueError):
                arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            return None
        target, inner = arguments.get("name"), arguments.get("arguments")
        if not isinstance(target, str) or not target:
            return None
        if isinstance(inner, str):
            with contextlib.suppress(ValueError):
                inner = json.loads(inner)
        if inner is not None and not isinstance(inner, dict):
            return None
        known = self._resolved_tool_names
        if known is not None and target not in known:
            return None
        return target

    def _model_call_tools(self, llm_call_id: str | None) -> list | None:
        """The tools the model call ``llm_call_id`` was given (its span's input), or None when not known."""
        ctx = self._turn_run_context
        if ctx is None or not llm_call_id:
            return None
        span = ctx._trace.get(llm_call_id)
        inputs = getattr(span, "input", None)
        if not isinstance(inputs, dict):
            return None
        tools = inputs.get("tools")
        return list(tools) if isinstance(tools, list | tuple) else []

    def _note_tool_start(self, path: str, call_id: str) -> None:
        """Count a tool execution that had no preceding tool-call announcement.

        Resumed approvals and ``/command`` runs start here. A start that belongs
        to a call already armed via :meth:`_note_tool_call` is not counted twice.
        """
        tool_path = self._tracked_tool_path(path)
        if tool_path is None or not call_id:
            return
        key = f"start:{tool_path}:{call_id}"
        if key in self._turn_tool_call_ids:
            return
        self._turn_tool_call_ids.add(key)
        pending = self._turn_unmatched_arms.get(tool_path, 0)
        if pending > 0:
            if pending == 1:
                self._turn_unmatched_arms.pop(tool_path, None)
            else:
                self._turn_unmatched_arms[tool_path] = pending - 1
            return
        self._arm_tool_batch(tool_path)

    def _arm_tool_batch(self, tool_path: str) -> None:
        name = tool_path.rpartition(".")[2]
        if self._turn_tool_batch_inflight == 0:
            self._tools_busy_since = time.monotonic()
        if _is_bridge_tool_name(name) and self._turn_deadline is not None:
            # The ring and the platform's settling, then the reply: the turn's deadline must not end the turn
            # (and apologize) while the phone still rings.
            self._turn_deadline = max(self._turn_deadline, time.monotonic() + MAX_BRIDGE_SECS + _BRIDGE_REPLY_SECS)
        mode = self._tool_interruption_mode(name)
        self._turn_open_tools[tool_path] = self._turn_open_tools.get(tool_path, 0) + 1
        self._turn_tool_batch_inflight += 1
        if _INTERRUPTION_RANK[mode] > _INTERRUPTION_RANK[self._turn_tool_batch_mode]:
            self._turn_tool_batch_mode = mode

    def _note_tool_output(self, path: str, *, paused: bool) -> str | None:
        """Finish a tracked tool. Even without a matching start, its result can hand off the call."""
        tool_path = self._tracked_tool_path(path)
        if tool_path is None:
            return None
        name = tool_path.rpartition(".")[2]
        open_count = self._turn_open_tools.get(tool_path, 0)
        if open_count <= 0:
            return name
        if open_count == 1:
            self._turn_open_tools.pop(tool_path, None)
        else:
            self._turn_open_tools[tool_path] = open_count - 1
        self._turn_tool_batch_inflight = max(0, self._turn_tool_batch_inflight - 1)
        if self._turn_tool_batch_inflight == 0:
            self._close_tool_busy_span()
        # Paused: the caller has to be able to answer. The turn that resumes the
        # tool runs it again and latches its reply when it finishes.
        if not paused and self._tool_interruption_mode(name) == "disable_during_tool_and_turn":
            self._turn_uninterruptible_reply = True
        if self._turn_tool_batch_inflight == 0:
            self._turn_tool_batch_mode = "allow"
        return name

    def _close_tool_busy_span(self) -> None:
        """The agent's tools stopped running: keep the span for the idle clock, and drop the ones it no longer
        needs (ended before the caller last spoke)."""
        started, self._tools_busy_since = self._tools_busy_since, None
        if started is None:
            return
        heard = self._user_last_active_at()
        self._tool_busy_spans = [span for span in self._tool_busy_spans if span[1] > heard]
        self._tool_busy_spans.append((started, time.monotonic()))

    def _tool_secs_since(self, since: float, now: float) -> float:
        """How long the agent's tools ran between ``since`` and ``now``."""
        spans = list(self._tool_busy_spans)
        if self._tools_busy_since is not None:
            spans.append((self._tools_busy_since, now))
        return sum(max(0.0, min(end, now) - max(start, since)) for start, end in spans)

    def _hand_over(self, status: str) -> None:
        """A ``bridge_call`` said the agent is out of the call, or may be: it says nothing more, and no turn starts.

        ``bridged``: the caller talks to the person, and the agent has left. ``call_ended``: the caller hung up.
        Both end the session once this turn is over. ``unresolved``: the platform has not settled the handover;
        the agent stays silent, its idle prompts and idle hang-up stop, and the platform ends the session if it
        took the agent out.
        """
        if self._handover_status is not None:
            return
        self._handover_status = status
        # The store may still have work for a later chat. A voice turn can never consume it now.
        self._stop_event_watch()
        attempt = self._speculative_attempt
        if attempt is not None:
            self._abandon_speculative_attempt(reason="handed_over")
            if attempt.task is not None and attempt.task is not asyncio.current_task():
                attempt.task.cancel()
        if self._backchannel_task is not None:
            self._backchannel_task.cancel()
        # Clear both the session queue and the transport's playback buffer. The turn's finally
        # cancels synthesis and aborts its stream without interrupting the bridge turn itself.
        if self._drop_queued_audio_output() or self.playback.is_playing:
            self.playback.on_interrupted()
            self._audio_plays_until = time.monotonic()
            self._event_queue.put_nowait(SessionInterrupted())
        logger.info("bridge_handover", status=status, **_trace_debug_fields())
        if status in ("bridged", "call_ended") and not self._closed:
            turn = self._current_turn_task
            self._spawn_session_task(self._close_after_turn(turn))

    async def _close_after_turn(self, turn: asyncio.Task | None) -> None:
        if turn is not None and turn is not asyncio.current_task():
            await asyncio.wait({turn})
        await self.close()

    def _active_interruption_mode(self) -> str:
        if self._turn_tool_batch_inflight > 0 and self._turn_tool_batch_mode != "allow":
            return self._turn_tool_batch_mode
        if self._turn_uninterruptible_reply:
            return "disable_during_tool_and_turn"
        return "allow"

    def _interruptions_suppressed(self) -> bool:
        """Caller barge-in must not cut the current tool or its protected reply.

        System interrupts (``close``, ``announce="interrupt"``) do not consult this.
        """
        if self._turn_tool_batch_inflight > 0 and self._turn_tool_batch_mode != "allow":
            return True
        # The reply after disable_during_tool_and_turn, including audio still
        # queued after the turn task has finished generating it.
        return self._turn_uninterruptible_reply and (self._is_speaking or self.playback.is_playing)

    def _carried_commit_text(self, raw: str, decided: str) -> str:
        """Words to keep from a commit the detector may have merged into the live prompt."""
        carried = (decided or raw).strip()
        active = (self._active_turn_user_text or "").strip()
        if active and carried.startswith(active):
            carried = carried[len(active) :].strip(" ,")
        return carried or raw.strip()

    def _defer_user_speech(self, text: str, *, segment: str = "") -> None:
        """Remember ``text`` and open a turn with it once barge-in is allowed again."""
        text = text.strip()
        if not text or self._closed:
            return
        self._merge_deferred_user_text(text, segment=segment)
        logger.info(
            "stt_commit_deferred",
            text_preview=self._deferred_user_text[:160],
            interruption_mode=self._active_interruption_mode(),
            **_trace_debug_fields(),
        )
        self._schedule_deferred_turn()

    def _merge_deferred_user_text(self, text: str, *, segment: str = "") -> None:
        """Add ``text`` to the deferred buffer: a refinement replaces, a new fragment is appended.

        Text other than the eager event's own (a typed answer, a confirmed commit) that the buffer becomes
        (it replaced it: "Record 5 * 3" over the eager "Record 5 - 3", "Record 5 - 3 please"; or it says the
        same: "Record 150" over the eager "Record 150") is the caller's answer, and the eager words in it are
        theirs: ``TurnResumed`` has nothing left to take back there, and a turn started on it does not wait
        on the eager gate. A fragment appended after them leaves them the eager event's.
        """
        prev = self._deferred_user_text
        merged = _merged_deferred(prev, text)
        if "deferred" in self._eager_appended and not self._eager_commit and prev and merged == text.strip():
            self._eager_appended.pop("deferred", None)
            logger.info("flux_eager_superseded", buffer="deferred", text_preview=text[:80])
            if not self._eager_appended and self._eager_turn_task is None:
                # Nothing of the eager event is left anywhere: no turn may wait on its gate (EndOfTurn with the
                # same words still settles it as confirmed, TurnResumed finds nothing to retract).
                self._settle_eager_gate(confirm=False)
        # A shorter refinement can leave the previous text intact, including its last segment.
        if merged != prev or merged == text.strip():
            self._deferred_user_segment = segment
        self._deferred_user_text = merged

    def _defer_held_user_speech(self, held: str, *, segment: str) -> None:
        """A hold expired while barge-in is off: its words wait in the deferred buffer, and so does what an
        unconfirmed eager event added to them, so a ``TurnResumed`` still takes exactly those words back."""
        addition = self._eager_appended.pop("held", None) if self._eager_unconfirmed else None
        deferred_before = self._deferred_user_text
        self._defer_user_speech(held, segment=segment)
        if addition is not None:
            # The same words, now in the deferred buffer after what it held.
            before = _merged_deferred(deferred_before, addition.before) if addition.before else deferred_before
            self._eager_appended["deferred"] = _EagerAddition(
                before,
                _merged_deferred(deferred_before, addition.after),
                addition.anchor,
                addition.words,
                addition.tail,
            )

    def _take_deferred_prefix(self, text: str) -> str:
        """Prepend speech captured during a protected window, then clear it."""
        extra = self._deferred_user_text.strip()
        if not extra:
            return text
        self._deferred_user_text = ""
        self._deferred_user_segment = ""
        if text.startswith(extra):
            return text
        return f"{extra.rstrip()} {text.lstrip()}"

    def _keep_deferred_transcript(self) -> None:
        """Hang-up: the carried turn will not run, so record the words anyway."""
        text = self._deferred_user_text.strip()
        if not text:
            return
        self._deferred_user_text = ""
        self._deferred_user_segment = ""
        if self._transcript and self._transcript[-1].role == "user" and self._transcript[-1].text == text:
            return
        self._transcript.append(TranscriptEntry(role="user", text=text))

    def _carried_turn_blocked(self) -> bool:
        """The protected turn, its playback, or a hold still owns the line."""
        task = self._current_turn_task
        if task is not None and not task.done():
            return True
        if self._is_speaking or self.playback.is_playing or self._tts_tasks:
            return True
        if self._interruptions_suppressed() or self._held_user_text is not None:
            return True
        return False

    def _schedule_deferred_turn(self) -> None:
        if not self._deferred_user_text or self._closed:
            return
        task = self._deferred_turn_task
        if task is not None and not task.done():
            return
        self._deferred_turn_task = self._spawn_session_task(self._deferred_turn_loop())

    async def _deferred_turn_loop(self) -> None:
        """Start one turn from speech that arrived while barge-in was off.

        Waits until the protected tool, the uninterruptible reply, and its
        playback have finished, so the words follow that reply instead of
        cutting it. LiveKit appends the user message and skips the reply while
        ``allow_interruptions`` is false; the next generation is this turn.
        """
        try:
            while not self._closed and self._deferred_user_text:
                if self._carried_turn_blocked():
                    await asyncio.sleep(0.02)
                    continue
                async with self._user_turn_lock:
                    if self._closed or not self._deferred_user_text or self._carried_turn_blocked():
                        if self._closed or not self._deferred_user_text:
                            return
                        continue
                    text, segment = self._deferred_user_text, self._deferred_user_segment
                    self._deferred_user_text = ""
                    self._deferred_user_segment = ""
                    self._cancel_hold()
                    self._held_user_text = None
                    self._hold_armed_timeout_secs = None
                    self._cancel_turn.clear()
                    await self._begin_user_turn(text, replace_user_entry=False, segment=segment)
                return
        except asyncio.CancelledError:
            return

    def _measure_stt_latency(self, transcript_at: float) -> tuple[float, str] | None:
        """The user's ASR wait: last speech → this committed transcript, in ms.

        End of speech comes from the local Silero VAD when it is running (its
        last speech frame); without one, the STT's last interim transcript that
        changed the words is the coarser stand-in — it already includes some
        provider latency, so the number reads low. Not the last interim
        transcript received: Deepgram Flux repeats an unchanged one while it
        waits out the end of turn, which hid that whole wait (about a second)
        from the number. ``None`` when there is nothing to measure from, or the
        gap is not a plausible latency (a stale stamp from a previous
        utterance).
        """
        speech_end: float | None = None
        source = ""
        last_speech_at = getattr(self._endpointer, "last_speech_at", None)
        if callable(last_speech_at):
            speech_end = last_speech_at()
            source = "vad"
        if speech_end is None and self._last_partial_at > self._last_commit_at:
            speech_end, source = self._partial_words_at, "partial"
        if speech_end is None:
            return None
        gap = transcript_at - speech_end
        if gap < 0 or gap > 10.0:
            return None
        return round(gap * 1000, 1), source

    # -- Speculative generation ----------------------------------------------

    def _speculative_unconfirmed(self) -> bool:
        hold = self._audio_hold
        return hold is not None and not hold.released and not hold.discarded

    def _speculative_matches(self, text: str) -> bool:
        attempt = self._speculative_attempt
        return attempt is not None and not attempt.settled and transcripts_equivalent(attempt.text, text)

    def _speech_too_long_to_speculate(self) -> bool:
        started = self._caller_speech_started_at
        if started is None:
            return False
        return time.monotonic() - started > self.speculative_generation.max_speech_duration

    async def _on_likely_eou(self, probability: float, text_incomplete: bool) -> None:
        """Smart Turn scored a pause. Start a reply when it looks complete."""
        if (
            not self.speculative_generation.enabled
            or text_incomplete
            or probability < self.speculative_generation.eou_threshold
        ):
            return
        text = self._latest_partial_text.strip()
        if not text:
            return
        await self._maybe_start_speculative(text, source="smart_turn")

    def _on_vad_speech_resume(self) -> None:
        """VAD speech cancelled a pending endpoint: the pause was not the end."""
        if self._speculative_attempt is None:
            return
        self._spawn_session_task(
            self._discard_speculative(reason="speech_resumed"),
            name="speculative-discard",
        )

    async def _maybe_start_speculative(self, text: str, *, source: str) -> None:
        if not self.speculative_generation.enabled or self._closed:
            return
        text = text.strip()
        if not text:
            return
        async with self._user_turn_lock:
            await self._maybe_start_speculative_held(text, source=source)

    async def _maybe_start_speculative_held(self, text: str, *, source: str) -> None:
        if self._closed or self._handover_status is not None or self._assistant_audio_playing:
            return
        if not _spoken_tokens(text, strict=True) or is_contentless_utterance(text):
            # Nothing a detector would make a turn of ("...", "uh", "the"): nothing to answer, and its final
            # is dropped too, so nothing would confirm it.
            logger.info("speculative_skipped", reason="contentless", text_preview=text[:80])
            return
        # A real reply is in flight. A new eager event here is a barge-in the
        # commit path handles, not another speculative start.
        if self._is_speaking and self._speculative_attempt is None:
            return
        if self._speculative_attempt is not None and transcripts_equivalent(self._speculative_attempt.text, text):
            return
        if self._speculative_attempts >= self.speculative_generation.max_retries:
            logger.info(
                "speculative_skipped",
                reason="max_retries",
                attempts=self._speculative_attempts,
                text_preview=text[:80],
            )
            return
        if self._speech_too_long_to_speculate():
            logger.info("speculative_skipped", reason="max_speech_duration", text_preview=text[:80])
            return
        if self._hangup_open and _answers_farewell(text, self._hangup_line()):
            # The commit path drops this as an answer to the farewell. A confirmed
            # attempt would skip that check and start a turn on it.
            logger.info("speculative_skipped", reason="hangup_ack", text_preview=text[:80])
            return
        if self._caller_speech_started_at is None:
            self._caller_speech_started_at = time.monotonic()
        if self._speculative_attempt is not None:
            await self._discard_speculative_held(reason="superseded")
            if self._closed or self._handover_status is not None:
                return
        await self._start_speculative_held(text, source=source)

    async def _start_speculative_held(self, text: str, *, source: str) -> None:
        gate = SpeculativeGate()
        hold = AudioHold()
        attempt = SpeculativeAttempt(
            text=text,
            source=source,
            gate=gate,
            hold=hold,
            prior_context=self._last_run_context,
            prior_head=self._scheduler.head,
        )
        if (self._turn_first_audio_at is not None or self._turn_index == 0) and not self._latest_turn_unheard:
            # The latest turn was heard (before the first one, the greeting was): its echo may still land
            # while this attempt's audio is held. Taken now, before the hold is in place and before the
            # attempt's task (which may first wait for another channel's turn) resets the turn's text and
            # index. A discarded, unheard attempt keeps the older one.
            self._last_heard_text = self._audible_turn_text()
        self._speculative_attempt = attempt
        self._speculative_gate = gate
        self._audio_hold = hold
        self._latest_turn_unheard = True
        self._speculative_tts_stash = []
        self._speculative_text_deltas = []
        self._speculative_final_text = None
        self._speculative_attempts += 1
        self.speculative_generations_started += 1
        self._active_turn_user_text = text
        self._cancel_turn.clear()
        # Confirmation stamps this, sometimes before the turn task's first step.
        # Until then the eou clocks stay unset so a discarded attempt does not
        # inherit the previous turn's.
        self._turn_eou_at = 0.0
        logger.info(
            "speculative_started",
            source=source,
            attempt=self._speculative_attempts,
            text_preview=text[:120],
            **_trace_debug_fields(),
        )
        self._scheduler.turn_started()
        task = self._spawn_session_task(self._run_turn(text, speculative=True), name="speculative-turn")
        task.add_done_callback(self._turn_task_done)
        # Also for a task cancelled before its first step, whose finally (which settles the hold) never runs.
        task.add_done_callback(lambda _task, hold=hold: self._drop_discarded_hold(hold))
        self._current_turn_task = task
        attempt.task = task

    def _abandon_own_unconfirmed_attempt(self, *, reason: str) -> bool:
        """From a speculative turn's own task: drop its attempt if it ends (timeout, error) before confirmation.

        It was never the caller's turn, so it reports nothing and speaks nothing: an apology would only wait in
        its hold, unheard. Left live, the confirming commit would release a hold with no reply in it, and the
        caller would get silence; dropped, that commit starts a normal turn. True when it was dropped.
        """
        attempt = self._speculative_attempt
        if attempt is None or attempt.settled or attempt.task is not asyncio.current_task():
            return False
        self._abandon_speculative_attempt(reason=reason)
        return True

    def _drop_discarded_hold(self, hold: AudioHold) -> None:
        """Forget ``hold`` once it is discarded and its turn can no longer emit through it.

        Left in place, the next turn's audio would be offered to it and dropped (``_deliver_pcm``): a discarded
        hold takes nothing. It queues nothing either, so forgetting it loses no audio.
        """
        if self._audio_hold is hold and hold.discarded:
            self._audio_hold = None

    async def _discard_speculative(self, *, reason: str) -> None:
        async with self._user_turn_lock:
            await self._discard_speculative_held(reason=reason)

    async def _discard_speculative_on(self, text: str, *, reason: str) -> None:
        """``text`` starts no turn: an unconfirmed reply started on its utterance goes with it.

        Nothing else would confirm or discard it, and held it keeps the line busy (a hangup or a transfer
        waits on it). Whether an utterance is a turn does not depend on whether a reply was started on it.
        The utterance is :func:`_closes_utterance`'s: a Smart Turn reply started on the partial «vale» is
        the one the final «Vale, vale.» closes. Any other commit leaves the attempt to its own final.

        While a hangup or a transfer waits to go through, a reply whose words go on past ``text``'s
        (:func:`_goes_on_past`: «okay so» after the caller's «Okay.» to the goodbye) is left to its utterance too:
        discarded, the call would end on the request it was started on. The left reply's bound
        (:meth:`_release_left_reply`) ends the call should ``text`` have been that utterance's final, trimmed, and
        should the call go on instead, the reply goes then (:meth:`_release_left_for_ending`).
        """
        async with self._user_turn_lock:
            attempt = self._speculative_attempt
            if attempt is None or attempt.settled:
                return
            if not _closes_utterance(text, attempt.text, attempt.source):
                # Another utterance's, or this one respelled past what the match catches ("okay but" → "Okay,
                # bye.").
                self._note_left_attempt(text)
                return
            if self._call_ending_task_live() and _goes_on_past(attempt.text, text):
                self._left_for_ending = attempt
                self._note_left_attempt(text)
                return
            await self._discard_speculative_held(reason=reason)

    def _release_left_for_ending(self) -> None:
        """The call's end was taken back: a reply left only because the call was ending goes, as it would have
        then. Left, nothing would settle it should its utterance have been the commit that left it (no bound runs
        once the call goes on), and the turn would keep the line busy for good."""
        attempt, self._left_for_ending = self._left_for_ending, None
        if attempt is None or attempt is not self._speculative_attempt or attempt.settled:
            return

        async def release() -> None:
            async with self._user_turn_lock:
                if attempt is self._speculative_attempt and not attempt.settled:
                    await self._discard_speculative_held(reason="call_goes_on")

        self._spawn_session_task(release(), name="voice-release-left-reply")

    def _note_left_attempt(self, commit: str) -> None:
        """A dropped ``commit`` left the live attempt, if any, to its own utterance.

        When the two start alike (:func:`_first_spoken_word`), the commit may be that utterance respelled past what
        the match catches ("okay but" → "Okay, bye.", "o k by" → "Okay, bye."): a call ending meanwhile waits for it
        only while it goes on (:meth:`_release_left_reply`), counted from now. Otherwise it is another utterance's,
        and the attempt waits for its own final, up to ``END_CALL_MAX_WAIT_SECS``: hanging up on a request whose
        final is late ("okay so" after a late «Vale, adiós.») is worse than dead air.
        """
        attempt = self._speculative_attempt
        if attempt is None or attempt.settled:
            return
        first = _first_spoken_word(commit)
        if first and first == _first_spoken_word(attempt.text):
            self._left_attempt = (attempt, time.monotonic())

    def _abandon_speculative_attempt(self, *, reason: str) -> None:
        """Drop an unconfirmed attempt without waiting for its task.

        ``interrupt`` cancels that task itself. Waiting here deadlocks when the
        caller already holds ``_user_turn_lock`` (``submit_user_text``).
        """
        attempt = self._speculative_attempt
        if attempt is None or attempt.settled:
            return
        attempt.settled = True
        self._speculative_attempt = None
        self._left_attempt = None
        self._left_for_ending = None
        # Its words are no longer the caller's turn, from now and not once its task has unwound: a commit decided
        # meanwhile (the rest of that utterance) would be dropped as a refinement of them.
        self._active_turn_user_text = ""
        self.speculative_generations_discarded += 1
        attempt.gate.discard()
        attempt.hold.discard()
        if attempt.task is None or attempt.task.done():
            # Its turn already ended (an LLM error before confirmation): no finally will settle the hold now.
            self._drop_discarded_hold(attempt.hold)
        if self._hesitator is not None and self._hesitation_rewind is not None:
            self._hesitator.restore(self._hesitation_rewind)
            self._hesitation_rewind = None
        if self._audio_tag_policy is not None and self._audio_tags_rewind is not None:
            self._audio_tag_policy.restore(self._audio_tags_rewind)
            self._audio_tags_rewind = None
        self._speculative_tts_stash.clear()
        self._speculative_text_deltas.clear()
        self._speculative_final_text = None
        self._drop_speculative_context = True
        self._speculative_prior_context = attempt.prior_context
        self._speculative_prior_head = attempt.prior_head
        self._last_run_context = attempt.prior_context
        # Immediate rewind. The turn may note_run afterwards and take the head
        # back; ``_rewind_discarded_speculative_head`` runs once that task ends.
        self._scheduler.head = attempt.prior_head
        if self._turn_run_context is not None:
            self._speculative_discarded_run_id = self._turn_run_context.id
        logger.info(
            "speculative_discarded",
            reason=reason,
            started=self.speculative_generations_started,
            discarded=self.speculative_generations_discarded,
            text_preview=attempt.text[:120],
            **_trace_debug_fields(),
        )
        ctx = self._turn_run_context or attempt.prior_context
        if ctx is not None:
            ctx.update_usage("speculative_generations:discarded", 1)

    async def _discard_speculative_held(self, *, reason: str) -> None:
        attempt = self._speculative_attempt
        if attempt is None or attempt.settled:
            # Nothing speculative is live (a TurnResumed after an eager event that started no attempt, or one
            # already confirmed): the turn running now is a confirmed one, and a discard must not touch it.
            return
        self._abandon_speculative_attempt(reason=reason)
        task = attempt.task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            # The attempt's cancellation ends here, not this task's: the STT loop stopped while it waits ends.
            with contextlib.suppress(Exception):
                await reap(task)
            # The task's done callback drops the hold too, a loop step later: here it is gone before the
            # next turn can start, whatever order the loop runs them in.
            self._drop_discarded_hold(attempt.hold)
        self._cancel_turn.clear()
        self._active_turn_user_text = ""
        # note_run can land after the rewind above, including inside the
        # cancelled task's finally. Put the head back once that task is done.
        self._rewind_discarded_speculative_head()

    def _rewind_discarded_speculative_head(self) -> None:
        """Drop a discarded speculative run that reclaimed ``scheduler.head``.

        Also clears the discard flag. A task cancelled before its first step
        never runs ``_run_turn``'s finally, and the next turn must not inherit
        that flag or be recorded as the discarded run.
        """
        run_id = self._speculative_discarded_run_id
        if run_id is not None and self._scheduler.head == run_id:
            self._scheduler.head = self._speculative_prior_head
        self._drop_speculative_context = False

    async def _confirm_speculative(self, final_text: str, *, vad_endpointed: bool, segment: str = "") -> None:
        """The committed transcript matches the attempt. Release its audio."""
        attempt = self._speculative_attempt
        if self._handover_status is not None or attempt is None or attempt.settled:
            return
        attempt.settled = True
        self._move_caller_audio_window()
        self._speculative_attempt = None
        self._left_attempt = None
        self._left_for_ending = None
        self._speculative_attempts = 0
        self._caller_speech_started_at = None
        self._speculative_final_text = final_text
        self._turn_vad_endpointed = vad_endpointed
        self._turn_stt_latency = self._pending_stt_latency
        self._pending_stt_latency = None
        self._stamp_taken_commit(segment)
        # The headline clocks start at confirmation, not at the eager start.
        self._turn_eou_at = time.monotonic()
        self._active_turn_user_text = final_text
        # The attempt does not write a user row. Always append, so a caller who
        # repeats the previous turn's words does not overwrite that row.
        self._cancel_hold()
        self._held_user_text = None
        self._hold_armed_timeout_secs = None
        self._transcript.append(TranscriptEntry(role="user", text=final_text))
        self._note_caller_utterance(final_text)
        await self._emit(TranscriptCommitted(text=final_text, replace=False))
        attempt.gate.confirm()
        attempt.hold.release()
        # Out now, not when the turn loop next gets an event: a tool released by this confirmation (a hangup
        # awaiting ``commit_hangup``) runs before that, and its goodbye must play while it waits.
        self._spawn_session_task(self._flush_speculative_outputs(attempt.hold), name="speculative-flush")
        logger.info(
            "speculative_confirmed",
            source=attempt.source,
            reused=transcripts_equivalent(attempt.text, final_text),
            text_preview=final_text[:120],
            **_trace_debug_fields(),
        )

    async def _wait_speculative_release(self) -> None:
        """Block the turn until confirmation, then speak what the model already wrote."""
        hold = self._audio_hold
        if hold is not None and not hold.released and not hold.discarded:
            await hold.ready.wait()
            if hold.discarded:
                raise asyncio.CancelledError
        await self._flush_speculative_outputs()

    async def _flush_speculative_outputs(self, hold: AudioHold | None = None) -> None:
        """Out with what a confirmed attempt held back. ``hold``: that attempt's audio (default: the current
        hold). When a newer attempt has replaced it since, only its audio goes: the text and stash are the
        newer attempt's, which is not confirmed."""
        if hold is not None and hold is not self._audio_hold:
            await self._flush_audio_hold(hold)
            return
        if self._speculative_unconfirmed():
            return
        self._reconcile_speculative_user_text()
        deltas = self._speculative_text_deltas
        self._speculative_text_deltas = []
        for chunk in deltas:
            await self._emit(AgentTextDelta(text=chunk))
        stash = self._speculative_tts_stash
        self._speculative_tts_stash = []
        for text, previous_text in stash:
            self._schedule_tts_now(text, advance_cursor=False, previous_text=previous_text)
        await self._flush_audio_hold(hold)

    def _reconcile_speculative_user_text(self) -> None:
        """Write the confirmed transcript onto the message the attempt sent.

        LiveKit copies the finalized user message onto the preemptive one so
        history keeps the confirmed wording when only punctuation or case
        differed. The next provider call re-dumps memory, so the cache must
        drop with the reassignment. The span's stored dump does not: the turn's
        last save re-serializes it (``_turn_memory_reconciled``), or serializing
        providers would keep the attempt's wording.
        """
        final = self._speculative_final_text
        if not final:
            return
        ctx = self._turn_run_context
        if ctx is None:
            return
        root = ctx.root_span()
        if root is None or not isinstance(root.memory, list):
            return
        for message in reversed(root.memory):
            if getattr(message, "role", None) != "user":
                continue
            current = message.collect_text() or ""
            if not transcripts_equivalent(current, final):
                continue
            if current != final:
                message.content = [TextContent(text=final)]
                self._turn_memory_reconciled = True
            self._speculative_final_text = None
            return

    async def _emit_reply_delta(self, chunk: str) -> None:
        if self._speculative_unconfirmed():
            self._speculative_text_deltas.append(chunk)
            return
        await self._emit(AgentTextDelta(text=chunk))

    async def _deliver_pcm(self, chunk: bytes, record: list, *, turnless: bool) -> None:
        """Emit ``chunk``, or buffer it while a speculative turn is unconfirmed."""
        hold = self._audio_hold
        if not turnless and hold is not None and not hold.hold(chunk, record):
            return
        await self._emit_pcm(chunk, record, turnless=turnless)

    async def _emit_pcm(self, chunk: bytes, record: list, *, turnless: bool) -> None:
        if self._handover_status is not None:
            return
        self._backchannel_only = False
        if not turnless:
            self._latest_turn_unheard = False
            if self._turn_first_audio_at is None:
                self._turn_first_audio_at = time.monotonic()
            self._note_turn_audio(len(chunk))
        if self._record_audio:
            self._output_audio_chunks.append(chunk)
        if self._recorder is not None:
            self._recorder.add_agent(chunk)
        record[1] += len(chunk)
        now = time.monotonic()
        self._audio_plays_until = max(now, self._audio_plays_until) + len(chunk) / self._output_bytes_per_second
        await self._emit(AudioOutput(data=chunk))
        self.playback.on_audio_emitted(len(chunk))

    async def _settle_audio_hold_at_turn_end(self) -> None:
        """At a turn's end: confirmed audio still queued plays (after a flush in progress, the one confirmation
        started), a cut turn's is dropped, and the hold goes only once it is drained or discarded. Dropping it
        earlier would let later chunks emit directly, ahead of the queued ones."""
        hold = self._audio_hold
        if hold is None:
            return
        if hold.released and not hold.discarded and not hold.drained:
            if self._cancel_turn.is_set():
                hold.discard()  # a cut turn: its queued audio never plays
            else:
                while hold.flushing:
                    await asyncio.sleep(0.01)
                await self._flush_audio_hold(hold)  # this turn's hold, even if a newer attempt replaced it meanwhile
        if self._audio_hold is hold and (hold.discarded or hold.drained):
            self._audio_hold = None

    async def _flush_audio_hold(self, hold: AudioHold | None = None) -> None:
        """Emit ``hold``'s queued audio, in order, and mark it drained. Always the hold a caller means (its
        attempt's, or its turn's): the current one may already belong to a newer, unconfirmed attempt."""
        if hold is None:
            hold = self._audio_hold
        if hold is None or hold.discarded:
            return
        hold.released = True
        if hold.flushing:
            return  # the flush in progress empties the queue, chunks added meanwhile included
        hold.flushing = True
        try:
            # Emitting awaits, and synthesis may add chunks meanwhile: they queue behind, so drain until empty.
            while hold.chunks and not hold.discarded:
                for chunk, record in hold.take():
                    await self._emit_pcm(chunk, record, turnless=False)
            if not hold.discarded:
                hold.drained = True
        finally:
            hold.flushing = False

    async def _handle_committed(self, text: str, *, created_ns: int | None = None) -> None:
        if self._closed:
            return
        self._commits_in_flight += 1
        try:
            await self._handle_committed_inner(text, created_ns=created_ns)
        finally:
            self._commits_in_flight -= 1

    async def _handle_committed_inner(self, text: str, *, created_ns: int | None = None) -> None:
        previous_commit_at = self._commit_event_at
        self._commit_event_at = commit_at = self._event_stamp()
        # Measured now (the VAD / partial stamps are freshest here) but only
        # published once the commit is *accepted* below: a noise commit the
        # detector ignores mid-HOLD, or a late duplicate, must not overwrite the
        # measurement of the utterance that actually opens the turn.
        stt_latency = self._measure_stt_latency(self._commit_event_at)
        # Only cancel an endpoint for the segment that just closed. A queued commit can predate the next send.
        newer_endpoint = created_ns is not None and created_ns < self._endpoint_commit_sent_ns
        if self._endpointer is not None and not newer_endpoint:
            self._endpointer.notify_committed()
        vad_endpointed = (
            not newer_endpoint
            and self._endpoint_commit_sent_at is not None
            and time.monotonic() - self._endpoint_commit_sent_at < 2.0
        )
        predictive_endpoint = self._eager_commit or bool(
            vad_endpointed and self._endpointer is not None and self._endpointer.last_predictive
        )
        if vad_endpointed:
            # INFO: the observable payoff of the fast path — how much sooner
            # this commit landed than the provider's own debounce would have.
            logger.info(
                "vad_endpointed_commit",
                commit_latency_ms=round((time.monotonic() - self._endpoint_commit_sent_at) * 1000, 1),
                text_preview=text[:80],
            )
        # Taken now, for this commit's own hold: another commit handled meanwhile has its own.
        asked_at = (
            None if newer_endpoint else self._commit_asked_at(max(previous_commit_at, self._empty_commit_at), commit_at)
        )
        commit_quiet_since = self._commit_quiet_anchor(commit_at, asked_at)
        # Words captioned after a request may be new, not this commit's: from the request on, when one went out
        # since the previous commit, even one an empty commit seemed to answer (the provider's own commit can come
        # in between: which of the two answered it is not known).
        commit_words_since = commit_quiet_since
        endpoint_asked = self._endpoint_commit_asked_at
        if not newer_endpoint:
            # Keep the words anchor through empty answers. Only the next nonempty response consumes it.
            if endpoint_asked and 0 <= commit_at - endpoint_asked <= self.COMMIT_ANSWER_SECS:
                commit_words_since = min(commit_words_since, endpoint_asked)
            self._endpoint_commit_asked_at = 0.0
            self._endpoint_commit_sent_at = None
            self._endpoint_commit_sent_ns = 0
        # Late twin of a commit we already accepted (Flux EndOfTurn after a
        # session-synthesized stale rescue, or provider double-final). The
        # active-turn refinement gate misses this once the reply has finished
        # and ``_active_turn_user_text`` is cleared — only then should this
        # fire. Mid-turn / HOLD commits that look like refinements
        # ("hello can" → "hello can you help…") must reach the detector so
        # CONTINUE_TURN / merge can run.
        if (
            not self._active_turn_user_text
            and self._held_user_text is None
            and self._transcript
            and self._transcript[-1].role == "user"
            and time.monotonic() - self._last_commit_at < 3.0
            and _is_same_user_utterance_refinement(self._transcript[-1].text, text)
        ):
            logger.info(
                "stt_commit_ignored",
                reason="late_duplicate",
                text_preview=text[:160],
            )
            self._partials_since_last_commit = 0
            self._settle_consumed_commit(text)
            return
        if self._is_replay_of_consumed(text):
            logger.info("stt_commit_ignored", reason="consumed_replay", text_preview=text[:160])
            self._partials_since_last_commit = 0
            return
        self._caller_commit_at, self._caller_commit_text = commit_at, text
        self._note_hold_words(text)
        state = self._turn_state()
        state.answers_commit_request = asked_at is not None
        empty_at = getattr(self.stt, "last_empty_answer_at", None)
        state.empty_answer_at = empty_at if isinstance(empty_at, float) else None
        # Captured before the detector await. A resume can discard the attempt
        # while ``on_committed`` yields, and the decision was scored against
        # this utterance.
        pending_speculative = None
        pending_attempt = None
        pending_turn = self._current_turn_task
        if self._speculative_attempt is not None and not self._speculative_attempt.settled:
            pending_attempt = self._speculative_attempt
            pending_speculative = pending_attempt.text
        self._partials_since_last_commit = 0
        # Cancel the hold *timer* before awaiting the detector. Local audio EOU
        # yields to the event loop (executor), and a racing hold-expiry task can
        # otherwise start a turn on the old fragment while we are mid-decision
        # — then this path starts a second turn for the merge/continuation.
        # Keep ``_held_user_text`` so ``state.holding`` / active text stay correct;
        # HOLD re-arms below, NEW_TURN/CONTINUE clear it.
        self._cancel_hold()
        logger.debug(
            "stt_committed_received",
            text_preview=text[:160],
            text_len=len(text),
            partials_before=state.partials_since_last_commit,
            is_speaking=self._is_speaking,
            audio_playing=state.audio_playing,
            active_user_preview=(state.active_user_text[:100] if state.active_user_text else ""),
            assistant_so_far_chars=len(state.assistant_text),
            holding=self._held_user_text is not None,
            **_trace_debug_fields(),
        )
        decision = await self.turn_detector.on_committed(text, state)
        decision = apply_entity_patience(
            decision,
            text,
            state,
            enabled=self.entity_patience,
            hold_secs=self.entity_patience_secs,
            provider_patience_live=bool(getattr(self.stt, "patient_thresholds_live", False)),
            waited_secs=self._silence_since_speech(),
            phone_fragment_grace_secs=self.phone_fragment_grace_secs,
        )
        # The detector await yields to the event loop (local audio EOU runs on
        # the executor; a cold model load can take seconds) and close() may land
        # in that window — the server calls it the moment the client
        # disconnects. Starting a turn now would fire an LLM call against
        # closing providers and emit events nobody consumes; the hold-expiry
        # task makes the same check before beginning a turn.
        if self._closed:
            logger.debug("stt_commit_dropped_session_closed", text_preview=text[:80])
            return
        # A speculative turn is already the "active" utterance, so the detector
        # reports the confirming commit as a refinement IGNORE and a longer
        # final transcript as one too. Equivalent words confirm the attempt.
        # A real extension is a new turn on the final text.
        if pending_speculative is not None:
            candidate = decision.text or text
            same_words = transcripts_equivalent(pending_speculative, candidate)
            if same_words and decision.action is not CommitAction.HOLD:
                noise = decision.action is CommitAction.IGNORE and decision.reason not in (
                    "refinement",
                    "early_duplicate",
                )
                if not noise and self._pure_ack_keeps_the_reply(candidate):
                    # Without the attempt the session drops this «okay» as a backchannel (below), and the attempt
                    # does not make it a turn: dropped here the same way, its reply goes with it.
                    decision = CommitDecision(action=CommitAction.IGNORE, text=candidate, reason="backchannel")
                elif not noise:
                    # Measured above the detector await; a successful confirm
                    # returns here and skips the later assignment.
                    self._pending_stt_latency = stt_latency
                    confirmed = False
                    async with self._user_turn_lock:
                        if self._speculative_matches(candidate):
                            await self._confirm_speculative(candidate, vad_endpointed=vad_endpointed, segment=text)
                            confirmed = True
                    if confirmed:
                        return
                    # Discarded while the detector ran, or while this waited
                    # for the lock. Start a turn only when nothing else has
                    # already taken it: a typed message, or a hold expiry that
                    # confirmed this same utterance.
                    live = self._current_turn_task
                    replaced = live is not None and live is not pending_turn and not live.done()
                    already_confirmed = (
                        live is pending_turn
                        and live is not None
                        and not live.done()
                        and (
                            (
                                self._speculative_final_text is not None
                                and transcripts_equivalent(self._speculative_final_text, candidate)
                            )
                            or (
                                bool(self._transcript)
                                and self._transcript[-1].role == "user"
                                and transcripts_equivalent(self._transcript[-1].text, candidate)
                            )
                        )
                    )
                    if replaced or already_confirmed:
                        decision = CommitDecision(
                            action=CommitAction.IGNORE,
                            text=candidate,
                            reason="speculative_confirm_superseded",
                        )
                    else:
                        decision = CommitDecision(
                            action=CommitAction.NEW_TURN,
                            text=candidate,
                            reason="speculative_confirm_lost",
                        )
            elif (
                not same_words
                and decision.action is CommitAction.IGNORE
                and decision.reason in ("refinement", "early_duplicate")
            ):
                decision = CommitDecision(
                    action=CommitAction.NEW_TURN,
                    text=candidate,
                    reason="speculative_transcript_changed",
                )
        # INFO: one line per user utterance describing what the detector did —
        # the minimum needed to debug turn-taking without DEBUG-level firehose.
        if decision.action is CommitAction.IGNORE:
            logger.info(
                "stt_commit_ignored",
                reason=decision.reason,
                text_preview=text[:160],
            )
            if decision.reason not in (
                "refinement",
                "early_duplicate",
                "speculative_confirm_superseded",
            ) and not (self._held_user_text is not None and self._speculative_matches(self._held_user_text)):
                # The final of the attempt's utterance was dropped (backchannel, echo, noise, hesitation): it is
                # not a turn, and nothing else would confirm or discard the attempt, which keeps the line busy.
                # So for an attempt started while the detector decided too (Smart Turn on this same pause). Any
                # other commit (an echo of the last reply arriving late, a separate "okay") leaves the attempt to
                # its own. A hold on the same words still settles it when it expires.
                await self._discard_speculative_on(decision.text or text, reason=decision.reason or "ignored")
            else:
                # A twin of the caller's last commit, or one a hold on the attempt's words takes, settles nothing
                # of the attempt here: it is left to its own utterance.
                self._note_left_attempt(decision.text or text)
            # Timer was cancelled at the top of this method; re-arm so a noise/
            # hesitation commit mid-hold does not freeze the fragment forever.
            if self._held_user_text is not None and (self._hold_task is None or self._hold_task.done()):
                full = (
                    self._hold_armed_timeout_secs
                    if self._hold_armed_timeout_secs is not None
                    else self.hold_timeout_secs
                )
                # Caller speech dropped as a turn ("um", a lone "the", "mm-hmm") is the caller still going: the wait
                # starts again. Anything else dropped (noise, an echo, a hallucination with no voice behind it) is
                # not: the hold goes on as it was, with its deadline and what it measures resumed speech from, so a
                # run of them neither keeps the turn from starting nor ends a hold the caller's speech extended.
                timeout, deadline = full, None
                continues = decision.reason not in _HOLD_RESTARTING_DROPS and self._hold_deadline > 0
                if continues:
                    now = time.monotonic()
                    deadline = max(now, min(self._hold_deadline, now + full))
                    timeout = deadline - now
                await self._arm_hold(
                    self._held_user_text,
                    timeout,
                    segment=self._held_user_segment,
                    # Only for the very text the release was granted on, and still needing quiet since it was held.
                    release_on_audio=self._hold_release_for is not None
                    and self._hold_release_for == self._held_user_text,
                    quiet_since=self._hold_quiet_since,
                    partial_since=self._hold_partial_since,
                    continues=continues,
                    deadline=deadline,
                )
                self._hold_armed_timeout_secs = full
            else:
                self._settle_consumed_commit(text)
            return

        final_text = decision.text or text
        # Accepted (HOLD / NEW_TURN / CONTINUE): this is the commit whose ASR
        # wait the turn should report. A HOLD keeps it until expiry; a later
        # accepted commit that merges or continues replaces it with its own.
        self._pending_stt_latency = stt_latency
        logger.info(
            "stt_committed_accepted",
            action=decision.action.value,
            reason=decision.reason,
            had_active_speech=self._is_speaking,
            text_preview=final_text[:160],
            **_trace_debug_fields(),
        )

        # "Alright." / "bye" while a hangup is open answers the farewell. Starting
        # a turn here is how the model used to say "Goodbye." and never call the
        # tool again. So is a final "Al": the hangup wait reads it as no retract.
        # Holding it would be no better: a hold interrupts the turn that runs
        # commit_hangup, and its expiry starts a turn. A retract ("wait") still
        # falls through and cancels the hangup.
        if self._hangup_open and _answers_farewell(final_text, self._hangup_line()):
            logger.info(
                "end_call_caller_ack",
                action=decision.action.value,
                text_preview=final_text[:160],
            )
            # Not a turn, so the reply started on it goes with it (one started on another utterance waits for that
            # utterance's own final).
            await self._discard_speculative_on(final_text, reason="hangup_ack")
            # A held fragment the detector folded into this line (a merge, a supersede) is answered with it. Its
            # timer was cancelled above; left set, it would keep the hangup's teardown waiting on a commit no one
            # decides.
            self._drop_hold()
            self._settle_consumed_commit(final_text)
            return

        if decision.action is CommitAction.HOLD:
            release_since = self._hold_release_anchors(final_text, commit_quiet_since, commit_words_since)
            # A speculative reply on this same text stays held. The expiry
            # confirms it; resumed speech discards it. Interrupting here would
            # throw the attempt away on a pause the detector merely wants to
            # wait out.
            if self._speculative_matches(final_text):
                timeout = (
                    decision.hold_timeout_secs if decision.hold_timeout_secs is not None else self.hold_timeout_secs
                )
                await self._arm_hold(
                    final_text,
                    timeout,
                    segment=text,
                    release_on_audio=decision.release_on_audio_eou,
                    quiet_since=release_since[0],
                    partial_since=release_since[1],
                )
                return
            if self._speculative_attempt is not None:
                await self._discard_speculative(reason="transcript_changed")
            # HOLD = "not sure yet" — do NOT chop an audible reply for a
            # deferred fragment (echo-ish "Hello, hello." mid-TTS was wiping
            # greetings). Partials that meant barge-in already interrupted.
            # NEW_TURN / hold expiry / CONTINUE interrupt when the turn starts.
            # A protected tool is the same: arm the hold, never cancel the call.
            if self._interruptions_suppressed():
                logger.info(
                    "stt_hold_deferred",
                    text_preview=final_text[:80],
                    reason=decision.reason,
                    interruption_mode=self._active_interruption_mode(),
                )
            elif self._assistant_audio_playing:
                logger.info(
                    "stt_hold_defer_during_tts",
                    text_preview=final_text[:80],
                    reason=decision.reason,
                )
            else:
                await self.interrupt()
                self._cancel_turn.clear()
            # Detector returns the full utterance to hold (refine/merge already applied).
            timeout = decision.hold_timeout_secs if decision.hold_timeout_secs is not None else self.hold_timeout_secs
            await self._arm_hold(
                final_text,
                timeout,
                segment=text,
                release_on_audio=decision.release_on_audio_eou,
                quiet_since=release_since[0],
                partial_since=release_since[1],
            )
            await self._sync_entity_patience(final_text)
            return

        # A protected tool or uninterruptible reply keeps this utterance for the
        # next turn. The detector may have glued it onto the in-flight prompt
        # (CONTINUE_TURN); that prompt already has a turn, so only the new words
        # are carried.
        attempt = self._speculative_attempt
        if (
            attempt is not None
            and not self._speculative_matches(final_text)
            and not (
                # An acknowledgement the attempt goes on past, while the call ends, dropped just below: the
                # backchannel branch leaves the attempt to its utterance (``_discard_speculative_on``).
                self._call_ending_task_live()
                and not self._interruptions_suppressed()
                and _goes_on_past(attempt.text, final_text)
                and false_interrupt_followup(final_text)
                and self._pure_ack_keeps_the_reply(final_text)
            )
        ):
            # A different final for an unconfirmed attempt: drop it first. Its tools wait on its gate, and the
            # protection below would otherwise defer this transcript behind the very tool that waits for it.
            await self._discard_speculative(reason="transcript_changed")
        if self._interruptions_suppressed():
            # The detector already folded a pending hold into ``final_text`` when
            # it superseded one. Drop the hold itself so it cannot block the
            # carried turn (its timer was cancelled at the top of this method).
            self._held_user_text = None
            self._hold_armed_timeout_secs = None
            self._defer_user_speech(self._carried_commit_text(text, final_text), segment=text)
            return

        # A pure "Yeah." / "Yeah. Okay." while the reply or its resumed tail is
        # still in the ear does not start a new model call. A real request still
        # does. The first ack after playback has already stopped resumes a
        # finished tail below. Settling the commit stops the stale-partial
        # watchdog from speaking that acknowledgement again once the window
        # has closed.
        if false_interrupt_followup(final_text) and self._pure_ack_keeps_the_reply(final_text):
            logger.info("stt_backchannel_ignored", text_preview=final_text[:80])
            await self._discard_speculative_on(final_text, reason="backchannel")
            # Like a turn would, this decision consumed any hold the detector folded into it.
            self._drop_hold()
            self._settle_consumed_commit(final_text)
            return

        # A real accept cancels any pending HOLD, then interrupts so truncation
        # can append a heard assistant fragment *before* we rewrite the user
        # entry (CONTINUE_TURN must see that fragment to pop it).
        async with self._user_turn_lock:
            if self._closed:
                return
            if self._speculative_matches(final_text):
                await self._confirm_speculative(final_text, vad_endpointed=vad_endpointed, segment=text)
                return
            if self._speculative_attempt is not None:
                await self._discard_speculative_held(reason="transcript_changed")
            self._cancel_hold()
            self._held_user_text = None
            self._hold_armed_timeout_secs = None
            # Speech captured while a tool blocked barge-in rides along, so it
            # is not dropped when the caller later interrupts the reply.
            final_text = self._take_deferred_prefix(final_text)
            # Cutting the reply finishes the call's turn: hold the session until the caller's starts,
            # or a turn queued behind the cut one slips in (while CONTINUE_TURN rewrites its memory, too).
            with self._scheduler.holding():
                await self.interrupt()
                if self._closed:
                    return
                self._cancel_turn.clear()

                replace = False
                if decision.action is CommitAction.CONTINUE_TURN:
                    # interrupt() may have recorded the heard fragment of the aborted
                    # reply right after the fragment's user entry (interruption
                    # truncation). A continuation merges the fragment into a single
                    # utterance, so that reply is superseded — drop it so the merge
                    # below updates the fragment user entry instead of appending a
                    # duplicate user line around a stray assistant fragment.
                    if (
                        len(self._transcript) >= 2
                        and self._transcript[-1].role == "assistant"
                        and self._transcript[-2].role == "user"
                        and self._transcript[-2].text == state.active_user_text
                    ):
                        self._transcript.pop()
                    replace = bool(self._transcript and self._transcript[-1].role == "user")
                    # Transcript cleanup alone is not enough — parent-chain memory still
                    # has user:fragment + assistant:heard unless we mirror the rewrite.
                    await self._align_continue_memory(fragment_user_text=state.active_user_text)

                await self._begin_user_turn(
                    final_text,
                    replace_user_entry=replace,
                    segment=text,
                    vad_endpointed=vad_endpointed,
                    predictive_endpoint=predictive_endpoint,
                )

    # -- Internal: event turns (notify, background results) ------------------

    # How long the caller must have been quiet (no partial, no commit) before
    # the agent speaks up on its own. Covers the gap between a commit arriving
    # and the detector deciding what it is, which nothing else marks as busy.
    EVENT_TURN_QUIET_SECS = 0.6
    # An uncommitted partial stops counting as the caller talking after this
    # long. The stale-partial sweeper rescues real ones well before; what it
    # leaves stranded (echo it refused) would otherwise hold events all call.
    EVENT_TURN_STRANDED_PARTIAL_SECS = 5.0
    EVENT_TURN_POLL_SECS = 0.05
    # ``end_call()`` hangs up anyway after this, should the goodbye never finish.
    END_CALL_MAX_WAIT_SECS = 20.0
    END_CALL_TAIL_SECS = 0.4
    #: A reply left to its own utterance (a dropped commit ``_closes_utterance`` did not tie to it) holds a
    #: hangup's or a transfer's teardown only this long past the last sign of that utterance: a partial, a commit,
    #: local VAD speech. Longer than a transcriber takes to send the final of an utterance that went quiet (the
    #: stale-partial watchdog counts on ~1.2 s of provider debounce), so a late final still arrives and decides as
    #: usual. Not ``hangup_grace_secs``: that is the app's quiet window after a goodbye (0 by default), not how late
    #: a transcript comes, and a transfer has none.
    CALL_ENDING_LEFT_REPLY_SECS = 1.5
    #: ``transfer_call()``: how long the provider has to answer the request before its silence is a refusal.
    TRANSFER_TIMEOUT_SECS = 15.0
    #: ``transfer_call()``: how long a request still out when the session closes has left to be answered (the
    #: carrier ends the media stream as it dials, often before the request has its answer). The telephony bridge
    #: gives its own request 10 s.
    TRANSFER_CLOSE_GRACE_SECS = 10.0

    def _spawn_session_task(self, coro: Coroutine[Any, Any, None], *, name: str | None = None) -> asyncio.Task[None]:
        """Start a task from the session's own context (see ``_session_context``)."""
        context = self._session_context.copy() if self._session_context is not None else None
        return asyncio.create_task(coro, name=name, context=context)

    def _session_store(self, *, create: bool = False) -> BackgroundTaskStore | None:
        """The background store of this call's conversation; made on demand with ``create``."""
        store = None
        # The seed too: notify() before turn one hangs the store on the context that turn will reuse.
        for ctx in (self._turn_run_context, self._last_run_context, self._seed_run_context()):
            if ctx is not None and ctx._bg_store is not None:
                store = ctx._bg_store
                break
        if store is None:
            store = self._unbound_store
        if store is None:
            ctx = self._turn_run_context or self._last_run_context or self._seed_run_context()
            # An owned session may have joined before it had a store: one that continues this call's
            # last run (a chat opened on it), or, before the call's first turn, the one the call itself
            # continues. Not the parent of a run the call has made: a session that continues that one
            # is a run behind the call (a client that had not seen its last reply), and joining it
            # would take the call back to its head.
            joined = None
            if ctx is not None:
                joined = store_joined_from(ctx.id)
                # `is None`, not truth: a store with no tasks is empty, not missing.
                if joined is None and ctx.parent_id and not ctx._trace:
                    joined = store_joined_from(ctx.parent_id)
            if joined is not None:
                adopt_background_store(ctx, joined)
                store = joined
            elif create:
                if ctx is not None:
                    store = ensure_background_store(ctx)
                else:
                    self._unbound_store = store = BackgroundTaskStore()
        if store is not None:
            self._own_store(store)
        return store

    def _own_store(self, store: BackgroundTaskStore) -> None:
        if self._scheduler.store is store:
            return
        try:
            # From a channel letting go of it (a stopped driver's queued turns), once they are done.
            self._scheduler.take_over(store)
        except RuntimeError as e:
            # Another channel (a text continuation stream) owns this conversation.
            logger.warning("voice_session_store_owned_elsewhere", error=str(e))

    def _seed_run_context(self) -> RunContext | None:
        """The empty-trace context turn one will reuse, when run() seeded one."""
        if self._session_context is None:
            return None
        ctx = self._session_context.run(get_run_context)
        return ctx if ctx is not None and not ctx._trace else None

    def _on_turn_run_started(self, followup: Followup | None) -> None:
        """The turn's run exists: mark it the call's own, hang the call's store on it, stamp an event turn."""
        ctx = get_run_context()
        if ctx is None or not ctx._trace:
            return
        self._turn_run_context = ctx
        # Before the run resumes: its session admission check must see it as the call's own.
        self._scheduler.mark_own(ctx)
        self._scheduler.note_run(ctx.id)
        if ctx._bg_store is None:
            previous = self._last_run_context._bg_store if self._last_run_context is not None else None
            # `is None`, not truth: a store with no tasks is empty, not missing.
            store = previous if previous is not None else self._unbound_store
            if store is not None:
                adopt_background_store(ctx, store)
                self._unbound_store = None
        elif self._unbound_store is not None and self._unbound_store is not ctx._bg_store:
            # The run inherited its conversation's store: what notify() queued before it goes there.
            unbound, self._unbound_store = self._unbound_store, None
            self._scheduler.release(unbound)
            ctx._bg_store.requeue([], unbound.drain_events(settle=False))
        if ctx._bg_store is not None:
            self._own_store(ctx._bg_store)
        if followup is not None:
            followup.started(ctx)

    def _turn_parks_on_caller(self) -> None:
        """The turn's run asked the caller (an approval, ``ask_user``) and ends parked on them.

        No event turn starts from here (it would resume that run). The store
        is made now so the run's resume, sent over HTTP, joins the session:
        admitted by the call and its head, not invisible to it.
        """
        self._turn_asked_caller = True
        self._session_store(create=True)

    async def _screen_client_event(self, text: str) -> tuple[str, list[Any]]:
        """Run the agent's input guardrails on event text the caller's device sent.

        Returns the (possibly redacted) text and the rails that fired, for the
        receiving run's guardrail report. Raises ``PermissionError`` on a block.
        """
        runner = getattr(self.agent, "_guardrail_runner", None)
        if runner is None or not runner.has_stage(GuardrailStage.INPUT):
            return text, []
        # The event as ``ctx.payload``, as a prompt's check gets its message: a rail may read it. A user message
        # with ``source="client"``, never a runtime one: rails that let the runtime's own text through screen this.
        payload = Message(role="user", content=[TextContent(text=text)], metadata={"source": "client"})
        ctx = GuardrailContext(
            stage=GuardrailStage.INPUT, agent_path=getattr(self.agent, "_path", None), payload=payload
        )
        outcome = await runner.run_stage(GuardrailStage.INPUT, text, ctx)
        if outcome.verdict is not None:
            # No run exists yet to carry a guardrail report, so the log is the record.
            logger.warning(
                "voice_client_event_blocked",
                rail=outcome.rail.name,
                reason=outcome.verdict.reason,
                text_preview=text[:120],
            )
            raise PermissionError(f"Blocked by guardrail {outcome.rail.name!r}.")
        return outcome.text, list(outcome.triggered)

    def _ensure_event_watch(self) -> None:
        if self._closed or self._handover_status is not None:
            return
        if self._event_task is not None and not self._event_task.done():
            return
        self._event_task = self._spawn_session_task(self._event_watch(), name="voice-event-watch")

    def _stop_event_watch(self) -> None:
        if self._event_task is not None and not self._event_task.done():
            self._event_task.cancel()
        self._event_task = None

    def _watch_for_event_turns(self) -> None:
        """Watch for an event turn if the store holds anything that could ask for one (after a turn, on new work)."""
        if self._closed:
            return
        store = self._session_store()
        if store is not None and self._scheduler.may_need_turn():
            self._ensure_event_watch()

    async def _event_watch(self) -> None:
        """Start event turns for what the call's store holds, once the line allows it.

        Waiting for work is event-driven (the scheduler waits on the store).
        Waiting for the line polls, like the user-idle watcher, because "the
        caller's audio has finished playing" is an estimate with no event.
        """
        try:
            while not self._closed and self._handover_status is None:
                if self._session_store() is None:
                    return
                urgency = await self._scheduler.wait_ready(self._until_line_allows)
                if urgency is None or self._closed:
                    return
                await self._start_event_turn()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Whatever is left still reaches the model with the caller's next turn.
            logger.warning("voice_event_watch_failed", error=str(e), exc_info=True)

    async def _until_line_allows(self) -> None:
        while self._event_turn_blocker(urgent=self._scheduler.pending_turn() == "interrupt") is not None:
            if self._closed:
                return
            await asyncio.sleep(self.EVENT_TURN_POLL_SECS)

    async def _start_event_turn(self) -> bool:
        """Start one event turn with everything pending. Returns whether it started.

        Same lock as the caller's turns, so a commit landing meanwhile waits
        and then barges in on the event turn like on any reply. An ``interrupt``
        event cuts in the way ``submit_user_text`` does.
        """
        async with self._user_turn_lock:
            if self._handover_status is not None:
                return False
            urgent = self._scheduler.pending_turn() == "interrupt"
            if self._event_turn_blocker(urgent=urgent) is not None:
                return False
            # Cutting the reply in flight finishes the call's turn: hold the session until
            # this one starts, or a turn queued behind the cut one slips in first.
            with self._scheduler.holding() if urgent else contextlib.nullcontext():
                if urgent:
                    # Same disarm as submit_user_text: a pending HOLD expiry would
                    # otherwise interrupt() the event turn with leftover speech.
                    self._cancel_hold()
                    self._held_user_text = None
                    self._hold_armed_timeout_secs = None
                    await self.interrupt()
                    # The cut turn may have ended parked on its caller: a turn now would resume it.
                    if self._event_turn_blocker(urgent=True) is not None:
                        return False
                followup = self._scheduler.take()
                if followup is None:
                    return False
                # Busy from here: another channel's turn arriving before the task starts waits or is refused.
                self._scheduler.turn_started()
            self._cancel_turn.clear()
            self._turn_vad_endpointed = False
            self._turn_predictive_endpoint = False
            self._turn_stt_latency = None
            self._active_turn_user_text = ""
            self._turn_eou_at = time.monotonic()
            keys = [event.key for event in followup.events if event.key]
            logger.info(
                "voice_event_turn_started",
                task_ids=followup.task_ids,
                event_ids=[event.id for event in followup.events],
                keys=keys,
                urgent=followup.urgent,
                **_trace_debug_fields(),
            )
            task = self._spawn_session_task(self._run_turn("", followup=followup))
            # A task cancelled before its first step never runs _run_turn's
            # finally: hand the work back and clear busy from here too.
            task.add_done_callback(lambda _task: self._event_turn_done(followup))
            self._current_turn_task = task
        await self._emit(
            EventTurnStarted(
                task_ids=followup.task_ids,
                event_ids=[event.id for event in followup.events],
                keys=keys,
                urgent=followup.urgent,
            )
        )
        return True

    def _event_turn_done(self, followup: Followup) -> None:
        followup.release()
        self._turn_task_done()

    def _turn_task_done(self, _task: asyncio.Task[None] | None = None) -> None:
        # A turn task cancelled before its first step never runs _run_turn's finally.
        if self._current_turn_task is None or self._current_turn_task.done():
            self._scheduler.turn_finished()

    def _event_turn_blocker(self, *, urgent: bool = False) -> str | None:
        """Why an event turn cannot start right now, or ``None`` when it can.

        ``urgent`` (an ``interrupt`` event) cuts in on whatever is in flight,
        so only what no turn may cut through blocks it.
        """
        if self._closed:
            return "closed"
        if self._session_context is None:
            # Set by run() once the providers are up and the call identity is seeded.
            return "not_started"
        if self._last_run_paused():
            return "run_awaiting_caller"
        if self._scheduler.other_turn_first("interrupt" if urgent else None):
            return "other_channel_turn"
        if urgent:
            return None
        if self._current_turn_task is not None and not self._current_turn_task.done():
            return "turn_running"
        if self._is_speaking or self._greeting_speaking or self._idle_prompt_speaking or self._tts_tasks:
            return "agent_speaking"
        if self._greeting_task is not None and not self._greeting_task.done():
            return "greeting_pending"
        if self.playback.is_playing or self._greeting_pending_bytes() > 0:
            return "audio_playing"
        if self._held_user_text is not None:
            return "user_holding"
        now = time.monotonic()
        if (
            self._last_partial_at > self._last_commit_at
            and now - self._last_partial_at < self.EVENT_TURN_STRANDED_PARTIAL_SECS
        ):
            return "user_speaking"
        if now - max(self._last_partial_at, self._commit_event_at) < self.EVENT_TURN_QUIET_SECS:
            return "user_speaking"
        if self._endpointer is not None:
            speech_secs = self._endpointer.speech_secs_in_window(self.HOLD_VAD_SPEECH_WINDOW_SECS)
            if speech_secs is not None and speech_secs >= self.MIN_HOLD_VAD_SPEECH_SECS:
                return "user_speaking"
        return None

    def _last_run_paused(self) -> bool:
        """The run the call's next turn chains onto is parked on its caller (``ask_user``, an approval).

        The next run resumes it, and memory resolution drops that run's prompt,
        so an event turn would be swallowed whole. That run is the call's own
        (the one in flight, parked once it asked the caller, or the last one),
        or another channel's turn that has run since (the head).
        """
        if self._turn_run_context is not None and self._turn_asked_caller:
            return True
        ctx = self._turn_run_context or self._last_run_context
        head = self._scheduler.head
        if head is not None and (ctx is None or head != ctx.id):
            return self._scheduler.head_parked
        root = ctx.root_span() if ctx is not None else None
        return is_parked(getattr(root, "status", None))

    # -- Internal: agent turn → TTS ----------------------------------------

    async def _await_turn_deadline(self, awaitable: Any) -> Any:
        """Await ``awaitable``, raising :class:`TimeoutError` if the turn deadline elapses.

        ``turn_timeout_secs <= 0`` disables the deadline. Used for agent
        ``__anext__`` and in-turn TTS drains so a hung LLM/tool cannot leave
        the caller in silence indefinitely.

        Uses :func:`asyncio.timeout` (same-task) rather than
        :func:`asyncio.wait_for`. On Python 3.11 ``wait_for`` wraps the
        awaitable in a child Task, so ``set_run_context`` inside the agent
        generator is discarded when the wait returns — ``_last_run_context``
        stays ``None``, metrics never attach to the trace, and barge-in
        truncation cannot rewrite memory. 3.12+ rewrote ``wait_for`` onto
        ``timeout`` and hid the bug; keep the same-task form everywhere.
        """
        deadline = self._turn_deadline
        if deadline is None:
            return await awaitable
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # The caller already created this coroutine, but it will never be
            # awaited. Close it to avoid a RuntimeWarning on the timeout path.
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            raise TimeoutError("agent turn timed out")
        timeout = asyncio.timeout(remaining)
        try:
            async with timeout:
                result = await awaitable
        except Exception:
            if timeout.expired():
                raise TimeoutError("agent turn timed out") from None
            raise
        # Runnable/TTS cleanup can swallow cancellation and return a result or
        # EOF instead. The timer may fire before the wall-clock deadline on a
        # coarse event-loop clock, so checking monotonic() on the next pull is
        # insufficient. Preserve the timeout even when its cancellation was caught.
        if timeout.expired():
            raise TimeoutError("agent turn timed out")
        return result

    async def _run_turn(
        self,
        user_text: str,
        *,
        followup: Followup | None = None,
        speculative: bool = False,
        tool_gate: SpeculativeGate | None = None,
    ) -> None:
        """One agent turn: the caller's ``user_text``, or an event turn's ``followup`` (``user_text`` "")."""
        # Busy before waiting: a turn queued behind the running one goes after the call's.
        # The task's done callback clears it if this is cancelled before the try below.
        self._scheduler.turn_started()
        speculative_token = None
        voice_token = None
        self._turn_speculative = speculative
        self._turn_memory_reconciled = False
        if not speculative:
            self._latest_turn_unheard = False
        if self._scheduler.other_turn_active:
            # Another channel's turn on this conversation runs: the call's goes after it.
            await self._scheduler.until_no_other_turn(include_queued=False)
        self._is_speaking = True
        self._turn_is_event = followup is not None
        if self.digit_readback_lengths and self.reply_language == "follow":
            # A bare number has no language. A single-language transcriber
            # may report none even on an explicit request to repeat one.
            self._turn_digit_language = digit_language_hint(user_text)
        # One clock for every LLM call in this turn, including an empty retry.
        self._turn_prompt_now = datetime.now(UTC)
        self._turn_asked_caller = False
        self._turn_assistant_text = ""
        self._turn_iteration_prefix = ""
        self._turn_completed_replies = []
        self._turn_memory_baseline = 0
        self._turn_tts_boundary_chars = 0
        self._turn_started_at = time.monotonic()
        self._turn_deadline = self._turn_started_at + self.turn_timeout_secs if self.turn_timeout_secs > 0 else None
        self._turn_index += 1
        self._turn_first_token_at = None
        self._turn_first_audio_at = None
        self._turn_llm_done_at = None
        self._turn_tts_started_at = None
        self._turn_tts_ended_at = None
        self._turn_tts_segments = 0
        self._turn_audio_bytes = 0
        self._turn_audio_playing_until = 0.0
        self._turn_played_baseline = self.playback.played_bytes
        self._turn_tts_segment_records = []
        self._turn_tts_added = {}
        # A goodbye should sound clean. Only a hesitation or an open hangup needs this decision.
        check_hangup = self._hesitator is not None or (self._hangup_open and not speculative)
        hangup_kind = _hangup_utterance_kind(user_text) if check_hangup and user_text.strip() else ""
        self._turn_hesitation_due = hangup_kind != "goodbye"
        self._turn_hesitations = 0
        # A speculative reply that is dropped was never heard: its hesitation
        # must not make the confirmed reply open clean.
        self._hesitation_rewind = self._hesitator.state() if speculative and self._hesitator is not None else None
        if self._caller_pace is not None and followup is None:
            self._set_turn_tempo(user_text, speculative=speculative)
        self._turn_audio_tags = 0
        self._audio_tags_rewind = None
        if self._audio_tag_policy is not None:
            # Same for a laugh: one nobody heard does not start the rest between two.
            self._audio_tags_rewind = self._audio_tag_policy.state() if speculative else None
            self._audio_tag_policy.start_reply()
        # A greeting still draining when this turn starts (deferred barge-in)
        # sits ahead of the reply on the played axis. Seed a text-less segment
        # for it so interruption truncation walks past those bytes instead of
        # crediting the reply with audio the caller never reached.
        greeting_pending = self._greeting_pending_bytes()
        if greeting_pending:
            self._turn_tts_segment_records.append(["", greeting_pending])
        # The same for a listening sound still playing.
        backchannel_pending = self._backchannel_pending_bytes()
        if backchannel_pending:
            self._turn_tts_segment_records.append(["", backchannel_pending])
        self._turn_heard_bytes = None
        self._turn_finalized_ok = False
        self._turn_tts_stream = None
        self._turn_tts_pump = None
        self._turn_stream_record = None
        self._turn_filler_task = None
        self._turn_filler_count = 0
        self._turn_filler_spoken = []
        self._turn_filler_spoke_at = 0.0
        self._turn_filler_text = ""
        self._turn_filler_segments_baseline = 0
        self._turn_filler_audio_baseline = 0
        self._soft_audio_baseline = 0
        self._soft_segments_baseline = 0
        self._hangup_filler_blocked = False
        self._turn_call_ending = asyncio.Event()
        self._turn_beat_cut = None
        self._hangup_farewell_text = ""
        self._hangup_ignored_text = ""
        self._hangup_committed = False
        # A retract on the previous turn must not block a later goodbye.
        # A speculative attempt can be discarded; it must not clear an open hangup.
        self._hangup_retracted = False
        if not speculative and hangup_kind == "retract":
            self._hangup_open = False
        self._turn_tool_seen = asyncio.Event()
        self._turn_tool_seen_at = None
        self._turn_tool_name = None
        self._reset_tool_interruption()
        own_llm_path = self._own_llm_path()
        agen = None
        # Where we were when cancel / finally ran (loop_exit is only set on break/else/exception;
        # CancelledError inside ``await _speak`` left the old code stuck at "not_started").
        turn_phase = "init"
        full_response = ""
        # LLM OutputEvent text is per iteration, not cumulative across tools.
        iteration_text = ""
        iteration_prefix = ""
        empty_retried = False
        first_llm_memory: list[Message] | None = None
        llm_steps = 0
        # Names of this LLM step's calls already counted from their ToolUse delta.
        # Providers stream a call under their item id (``fc_…``, a block index)
        # and finish it under the call id, so the id cannot dedupe the two.
        streamed_tool_names: list[str] = []
        empty_llm_reply = False
        retry_blocked = False
        # This task's run, not ``_turn_run_context`` (a newer turn can replace that).
        speculative_run_id: str | None = None
        try:
            # Direct ``_run_turn`` callers (and anything that did not enter
            # through ``run``) still need this session current so the
            # reply-language line and the greeting note are applied.
            if current_voice_session() is None:
                voice_token = _current_voice_session.set(self)
            if speculative and self._speculative_gate is not None:
                speculative_token = install_speculative_gate(self._speculative_gate)
            elif tool_gate is not None:
                # A turn an EagerEndOfTurn started: its tools wait for EndOfTurn (audio is not held).
                speculative_token = install_speculative_gate(tool_gate)
            if self._last_run_context is not None:
                set_run_context(self._last_run_context)

            # ``RunContext.parent_id`` is the session parent chain, not "previous run for trace".
            # Runnable chains the next voice_live run using ``parent_id = prior_ctx.id``.
            logger.debug(
                "turn_begin",
                user_preview=user_text[:160],
                resume_from_saved_run_id=(self._last_run_context.id if self._last_run_context else None),
                saved_run_parent_id=(self._last_run_context.parent_id if self._last_run_context else None),
                turn_timeout_secs=self.turn_timeout_secs,
                **_trace_debug_fields(),
            )
            text_buffer = ""
            self._turn_tts_scheduled_text = ""

            turn_phase = "creating_agent_generator"
            if followup is not None:
                msg = followup.prompt
            else:
                msg = Message(role="user", content=[TextContent(text=user_text)])
            agent_kwargs: dict[str, Any] = {"prompt": msg}
            if self.model:
                agent_kwargs["model"] = self.model
            if followup is not None:
                apply_message_options(agent_kwargs, followup.options, self.agent)
            if getattr(self.agent, "delivery", "text") != "text":
                # A call reads the reply aloud as it streams. With delivery="tool" that text is a
                # private draft and the reply is a tool call's argument, so here the agent answers
                # in text, whatever it does on other channels.
                agent_kwargs["delivery"] = "text"
            # Another channel's turn ran on this conversation since the call's
            # last one (or before its first): continue from it, not from the
            # call's own last run or the parent it was started with.
            head = self._scheduler.head
            if head is not None and (self._last_run_context is None or head != self._last_run_context.id):
                seed = get_run_context() if self._last_run_context is None else None
                if seed is not None and not seed._trace:
                    # Turn one reuses the seeded context, which ignores a parent_id kwarg.
                    if seed.parent_id != head:
                        await seed._continue_from(head)
                        (await seed.get_session()).update(self.call_context)
                else:
                    agent_kwargs["parent_id"] = head
            # First turn after an opener. The opener was spoken outside any run,
            # so it is in no memory the agent can resolve — without telling it,
            # the model opens by greeting a caller it has already greeted. Turn
            # one only: from turn two on, memory chains through turn one and
            # carries the exchange that followed the greeting. Resolving the
            # agent's own prompt here is not extra work, only earlier work — the
            # override is exactly what ``Agent.handler`` would have resolved.
            #
            # What the caller *heard*, not what was configured: an interruptible
            # opener cut mid-sentence leaves a prefix, and one cut before a
            # single word landed leaves nothing to not-repeat.
            # The reply-language line is not a call kwarg. ``prompt_for_turn``
            # appends it after the greeting note, so the static prefix can
            # still cache and the pin stays last.
            agen = self.agent(**agent_kwargs)
            # Armed at turn start rather than at the first tool call: a model
            # that thinks for seconds before calling anything is dead air too.
            # Never on an event turn: the agent chose to speak, and may choose
            # to say nothing at all.
            arm_think_filler = (
                self.filler is not None
                and self.filler.enabled
                and self.filler.think_delay_secs is not None
                and not self._turn_is_event
            )
            run_started = False
            # Timed ``__anext__`` so a hung LLM/tool cannot stall forever. The
            # for-body is unchanged; only the pull is deadline-aware.
            while True:
                try:
                    event = await self._await_turn_deadline(agen.__anext__())
                except StopAsyncIteration:
                    ctx = get_run_context()
                    root = ctx.root_span() if ctx is not None else None
                    if (
                        not empty_retried
                        and not self._turn_is_event
                        and not self._cancel_turn.is_set()
                        and not self._turn_asked_caller
                        and not self._turn_tool_seen.is_set()
                        and not retry_blocked
                        and llm_steps == 1
                        and empty_llm_reply
                        and first_llm_memory
                        and not full_response.strip()
                        and not text_buffer.strip()
                        and root is not None
                        and root.status.code == "success"
                    ):
                        # Chain the attempt for tracing/session state, but replay the
                        # pre-LLM messages explicitly: no duplicate caller prompt or
                        # empty assistant message, and no lost runtime notifications.
                        # Keep the original turn deadline and metrics budget.
                        empty_retried = True
                        logger.info("voice_empty_turn_retry", run_id=ctx.id)
                        await self._await_turn_deadline(agen.aclose())
                        if self._turn_filler_task is not None:
                            self._turn_filler_task.cancel()
                            await self._await_turn_deadline(
                                asyncio.gather(self._turn_filler_task, return_exceptions=True)
                            )
                        # The empty attempt emitted no reply audio. A cancelled
                        # filler may still have emitted a partial segment: retain
                        # those counters, but do not mistake it for reply speech
                        # that should suppress the retry's fillers.
                        self._turn_filler_segments_baseline = self._turn_tts_segments
                        self._turn_filler_audio_baseline = self._turn_audio_bytes
                        self._turn_filler_task = None
                        # Re-arm after the retry's first event so filler work uses
                        # its live run context. Keep the caller turn's grace period,
                        # spoken phrases, repeat cadence, and remaining budget.
                        arm_think_filler = (
                            self.filler is not None and self.filler.enabled and self.filler.think_delay_secs is not None
                        )
                        retry_kwargs = dict(agent_kwargs)
                        retry_kwargs.pop("prompt", None)
                        retry_kwargs.pop("parent_id", None)
                        retry_kwargs["messages"] = deepcopy(first_llm_memory)
                        full_response = text_buffer = iteration_text = iteration_prefix = ""
                        self._turn_assistant_text = self._turn_iteration_prefix = ""
                        self._turn_tts_scheduled_text = ""
                        self._turn_tts_boundary_chars = 0
                        self._turn_completed_replies = []
                        self._turn_first_token_at = None
                        self._turn_llm_done_at = None
                        set_run_context(ctx)
                        agen = self.agent(**retry_kwargs)
                        run_started = False
                        continue
                    turn_phase = "agent_generator_exhausted"
                    logger.debug(
                        "turn_agent_loop_complete",
                        reason="generator_exhausted",
                        response_chars=len(full_response),
                        **_trace_debug_fields(),
                    )
                    break

                if not run_started:
                    run_started = True
                    self._on_turn_run_started(followup)
                    if speculative:
                        ctx = get_run_context()
                        if ctx is not None:
                            speculative_run_id = ctx.id
                            ctx.update_usage("speculative_generations:started", 1)

                if speculative and not self._speculative_unconfirmed():
                    await self._flush_speculative_outputs()

                # A remote run may resume a nested agent before the outer model starts.
                # Even a first delta or output at <root>.<child>.llm identifies <root>.llm.
                if own_llm_path is None:
                    path = getattr(event, "path", None)
                    if isinstance(path, str) and path.endswith(".llm"):
                        own_llm_path = f"{path.partition('.')[0]}.llm"

                if isinstance(event, StartEvent):
                    self._note_tool_start(event.path, event.call_id)
                    if event.path == own_llm_path:
                        llm_steps += 1
                        streamed_tool_names = []
                        if llm_steps == 1:
                            ctx = get_run_context()
                            root = ctx.root_span() if ctx is not None else None
                            if root is not None and isinstance(root.memory, list):
                                first_llm_memory = list(root.memory)
                    elif event.path != getattr(self.agent, "_path", None):
                        # Includes tools resumed before the first LLM step.
                        retry_blocked = True
                elif (
                    isinstance(event, GuardrailEvent)
                    and not event.shadow
                    and event.action not in ("warn", "error")
                    and (event.stage != "input" or event.action != "replace")
                ):
                    # A deliberately suppressed/blocked answer is not dead air to retry.
                    retry_blocked = True

                if arm_think_filler:
                    # Not before the run's first event: the flow task copies this
                    # task's context, which holds the previous turn's finished
                    # RunContext until the run starts. A filler generated from it
                    # chains to that run as a continuation, and filler TTS usage
                    # lands on it. The deadline still counts from turn start.
                    arm_think_filler = False
                    self._turn_filler_task = asyncio.create_task(self._filler_flow())

                turn_phase = "awaiting_agent_event"
                if self._cancel_turn.is_set():
                    turn_phase = "cancel_turn_flag_at_iter_start"
                    logger.debug(
                        "turn_agent_loop_break",
                        reason="cancel_turn_set",
                        response_chars=len(full_response),
                        **_trace_debug_fields(),
                    )
                    break

                if isinstance(event, DeltaEvent) and isinstance(event.item, ToolUse) and event.item.name:
                    # Arm before the emit await so a barge-in cannot land in the
                    # gap between "the model called the tool" and the tool starting.
                    if (own_llm_path is None or event.path == own_llm_path) and not event.item.is_server_tool_use:
                        counted = event.item.id in self._turn_tool_call_ids
                        self._note_tool_call(
                            event.item.name,
                            event.item.id,
                            getattr(event.item, "input", None),
                            step_tools=self._model_call_tools(event.call_id),
                        )
                        if not counted and event.item.id in self._turn_tool_call_ids:
                            streamed_tool_names.append(event.item.name)
                    # Dead air while a tool runs — surface it so the playground
                    # doesn't look hung (live: get_datetime slept 3–5s with no UI).
                    await self._emit(AgentStatus(text=f"Calling {event.item.name}…"))
                    # Earliest tool-call signal for streaming providers. An agent
                    # called as a tool reports its own tools here too; those are
                    # not what the caller asked for, so fillers never name them.
                    if own_llm_path is None or event.path == own_llm_path:
                        if text_buffer and not self._cancel_turn.is_set():
                            self._schedule_tts(text_buffer)
                            text_buffer = ""
                        # A punctuation-flushed clause may already be scheduled.
                        # Flush that too, without waiting for tool argument deltas.
                        self._schedule_tool_boundary()
                        self._maybe_schedule_filler(event.item.name)
                    continue

                # The run parked waiting for a value or a decision. Nothing else on
                # the wire says so — a caller just hears silence — so lift it into a
                # session event here, at the event, not after the generator drains:
                # end-of-turn would put it behind the span close-out, the terminal
                # OutputEvent and a trace save. The run still ends ``cancelled``
                # (reason ``input_required`` / ``approval_required``); resuming is an
                # HTTP call against ``run_id``, which is why it is carried.
                if isinstance(event, InteractionEvent):
                    turn_phase = "emit_agent_interaction"
                    self._turn_parks_on_caller()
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
                    continue

                if isinstance(event, ApprovalEvent):
                    turn_phase = "emit_agent_approval"
                    self._turn_parks_on_caller()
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
                    continue

                if (
                    isinstance(event, DeltaEvent)
                    and isinstance(event.item, TextDelta | Text)
                    and own_llm_path is not None
                    and event.path != own_llm_path
                ):
                    # An agent called as a tool streams its own text through
                    # this generator: its working notes, a document it drafts.
                    # That is not the reply, and none of it is read aloud.
                    continue

                if isinstance(event, DeltaEvent) and isinstance(event.item, TextDelta | Text):
                    # The farewell already played and teardown is requested.
                    # Another "Goodbye." after the tool result is not spoken.
                    if self._hangup_committed:
                        continue
                    # Google (and others) often emit a full ``Text`` block first, then ``TextDelta`` tails.
                    chunk = event.item.text if isinstance(event.item, Text) else event.item.text_delta
                    if not chunk:
                        continue
                    if self._turn_first_token_at is None and chunk.strip():
                        self._turn_first_token_at = time.monotonic()
                    if not iteration_text:
                        separator = (
                            " " if full_response and not full_response[-1].isspace() and not chunk[0].isspace() else ""
                        )
                        iteration_prefix = full_response + separator
                        self._turn_iteration_prefix = iteration_prefix
                        iteration_text = chunk
                        chunk = separator + chunk
                    else:
                        iteration_text += chunk
                    full_response += chunk
                    text_buffer += chunk
                    self._turn_assistant_text += chunk
                    turn_phase = "emit_agent_text_delta"
                    await self._emit_reply_delta(chunk)

                    # Flush from ``full_response`` vs ``_turn_tts_scheduled_text`` so we never
                    # depend on ``text_buffer`` drifting from the true unscheduled suffix (Gemini
                    # splits ``Text`` + ``text_delta`` unpredictably).
                    if full_response.startswith(self._turn_tts_scheduled_text):
                        tts_tail = full_response[len(self._turn_tts_scheduled_text) :]
                    else:
                        logger.warning(
                            "tts_stream_scheduled_mismatch",
                            scheduled_len=len(self._turn_tts_scheduled_text),
                            full_len=len(full_response),
                            **_trace_debug_fields(),
                        )
                        tts_tail = text_buffer
                    if tts_tail != text_buffer:
                        text_buffer = tts_tail
                    flush_text = _flush_segment(
                        tts_tail,
                        first_segment=len(self._turn_tts_scheduled_text) == 0,
                        audio_playing=self._assistant_audio_playing,
                        first_flush_min_words=self._first_flush_min_words,
                    )
                    if flush_text is not None:
                        turn_phase = "tts_synthesize_flush"
                        logger.debug(
                            "turn_tts_flush_decision",
                            flush_chars=len(flush_text),
                            remainder_chars=len(tts_tail) - len(flush_text),
                            is_partial=flush_text != tts_tail,
                            **_trace_debug_fields(),
                        )
                        self._schedule_tts(flush_text)
                        text_buffer = tts_tail[len(flush_text) :]

                elif isinstance(event, OutputEvent):
                    paused = event.status.code == "cancelled" and event.status.reason in _PAUSE_OUTPUT_REASONS
                    tool_name = self._note_tool_output(event.path, paused=paused)
                    if (
                        tool_name is not None
                        and _is_bridge_tool_name(tool_name)
                        and event.status.code == "success"
                        and (status := handover_status(event.output)) is not None
                    ):
                        # The agent is out of the call, or may be. The next pull would start the model's reply to
                        # the result, which must never be spoken.
                        self._hand_over(status)
                        turn_phase = "handed_over"
                        logger.info(
                            "turn_agent_loop_break", reason="handed_over", status=status, **_trace_debug_fields()
                        )
                        break
                    if self._hangup_committed and self._turn_tool_batch_inflight == 0 and tool_name is not None:
                        # The farewell played and teardown is requested. The next
                        # pull would start an LLM call whose text is never spoken.
                        # The tool result is already in memory, so a hangup the
                        # caller still cancels continues from a complete history.
                        turn_phase = "hangup_committed"
                        logger.info("turn_agent_loop_break", reason="hangup_committed", **_trace_debug_fields())
                        break
                    # Outer Agent OUTPUT mirrors the LLM message; handling both would
                    # double-run reconcile / optional suffix TTS. A nested agent's
                    # LLM output is skipped for the reason its deltas are.
                    if not str(event.path).endswith(".llm") or (
                        own_llm_path is not None and event.path != own_llm_path
                    ):
                        logger.debug(
                            "turn_skip_non_llm_output_event",
                            event_path=event.path,
                            **_trace_debug_fields(),
                        )
                        continue
                    turn_phase = "process_agent_output_event"
                    logger.debug(
                        "turn_agent_runnable_output_event",
                        event_path=event.path,
                        status_code=event.status.code,
                        status_reason=getattr(event.status, "reason", None),
                        output_is_none=event.output is None,
                        **_trace_debug_fields(),
                    )
                    if event.status.code == "success":
                        out = event.output
                        if isinstance(out, Message):
                            msg_text = out.collect_text()
                            empty_llm_reply = (
                                not msg_text.strip()
                                and out.stop_reason in (None, "end_turn", "stop", "completed")
                                and not any(isinstance(c, ToolUseContent) for c in out.content)
                            )
                            # Already said goodbye. Do not fold this line into the
                            # spoken reply; _schedule_tts drops it too.
                            if self._hangup_committed:
                                msg_text = ""
                                text_buffer = ""
                            # Models that skip streaming deliver all text here — this is
                            # the first moment LLM text exists, so stamp first-token now.
                            if msg_text and self._turn_first_token_at is None:
                                self._turn_first_token_at = time.monotonic()
                            # LLM generation for this iteration is complete; stamp before
                            # the TTS drain below so llm_total_ms excludes synthesis time.
                            # Multi-iteration agents overwrite — the last iteration wins.
                            self._turn_llm_done_at = time.monotonic()
                            if msg_text:
                                merged, suffix = _reconcile_final_assistant_text(iteration_text, msg_text)
                                if suffix is not None and merged != iteration_text:
                                    if not iteration_text:
                                        separator = (
                                            " "
                                            if full_response
                                            and not full_response[-1].isspace()
                                            and not msg_text[0].isspace()
                                            else ""
                                        )
                                        iteration_prefix = full_response + separator
                                        self._turn_iteration_prefix = iteration_prefix
                                        suffix = separator + suffix
                                    iteration_text = merged
                                    full_response = iteration_prefix + merged
                                    self._turn_assistant_text = full_response
                                    turn_phase = "emit_agent_text_delta_from_output"
                                    await self._emit_reply_delta(suffix)
                                    text_buffer += suffix
                            # Anything still buffered from deltas (plus any reconciled
                            # suffix above) must hit TTS before we ``anext`` again: the
                            # next event pull runs the outer Runnable's post-hook,
                            # ``dump(output)``, and trace save — and the loop would not
                            # flush ``text_buffer`` until after the outer Agent OUTPUT.
                            if text_buffer and not self._cancel_turn.is_set():
                                turn_phase = "tts_flush_buffer_on_llm_output"
                                self._schedule_tts(text_buffer)
                                text_buffer = ""
                            # Non-streaming providers (and TestModel) surface
                            # tool calls only here, on the final Message — the
                            # second filler hook point, after the text handling
                            # above so spoken text this turn suppresses it.
                            # Also the backup UI status when there was no
                            # ToolUse delta.
                            step_tools = self._model_call_tools(event.call_id)
                            for block in out.content:
                                if isinstance(block, ToolUseContent) and block.name and not block.is_server_tool_use:
                                    if block.name in streamed_tool_names:
                                        streamed_tool_names.remove(block.name)
                                    else:
                                        self._note_tool_call(block.name, block.id, block.input, step_tools=step_tools)
                            for block in out.content:
                                if isinstance(block, ToolUseContent) and block.name:
                                    await self._emit(AgentStatus(text=f"Calling {block.name}…"))
                                    self._maybe_schedule_filler(block.name)
                                    break
                            if not self._cancel_turn.is_set():
                                # Prefer API ``Message`` text, then streamed ``full_response``, so a
                                # Unicode/stream mismatch does not drop ``_pending_tts_after_scheduled``.
                                pending_sources: list[str] = []
                                if msg_text and msg_text.strip():
                                    pending_sources.append(iteration_prefix + msg_text)
                                pending_sources.append(full_response)
                                for assistant_final in pending_sources:
                                    if not str(assistant_final).strip():
                                        continue
                                    pending = _pending_tts_after_scheduled(
                                        self._turn_tts_scheduled_text,
                                        assistant_final,
                                    )
                                    if pending.strip():
                                        logger.debug(
                                            "tts_pending_final_tail",
                                            pending_chars=len(pending),
                                            scheduled_chars=len(self._turn_tts_scheduled_text),
                                            **_trace_debug_fields(),
                                        )
                                        turn_phase = "tts_synthesize_pending_final_tail"
                                        self._schedule_tts(pending)
                                        break
                            if msg_text:
                                if not self._turn_completed_replies:
                                    ctx = get_run_context()
                                    root = ctx.root_span() if ctx is not None else None
                                    if root is not None and isinstance(root.memory, list):
                                        self._turn_memory_baseline = max(0, len(root.memory) - 1)
                                cleaned_out = out.without_empty_text_blocks() or out
                                self._turn_completed_replies.append((cleaned_out, iteration_prefix))
                            calls_tool = out.stop_reason == "tool_use" or any(
                                isinstance(block, ToolUseContent) for block in out.content
                            )
                            iteration_text = ""
                            iteration_prefix = full_response
                            if calls_tool and not self._cancel_turn.is_set():
                                # Synthesis and any optional beat run on the TTS chain,
                                # concurrently with the tool, never on the agent's pull path.
                                self._schedule_tool_boundary()
                                await asyncio.sleep(0)
                            # Only the final LLM iteration drains before trace persistence.
                            elif not self._cancel_turn.is_set():
                                turn_phase = "await_tts_after_llm_output"
                                await self._await_turn_deadline(self._await_tts_chain())
                                # Attach provisional metrics: the outer Agent's trace is first
                                # persisted in its generator ``finally``, before this turn's own
                                # ``finally`` builds the final numbers. The finally re-saves the
                                # trace with final metrics; this keeps the intermediate snapshot
                                # meaningful if the process dies before then.
                                self._attach_metrics_to_trace(self._build_turn_metrics(user_text, interrupted=False))

            # Normally stamped at the .llm OUTPUT event (before the TTS drain);
            # fall back here for runs that never produced one.
            if self._turn_llm_done_at is None:
                self._turn_llm_done_at = time.monotonic()

            # A handover still completes the turn, but leaves pending speech for teardown, never playback.
            if self._handover_status is None:
                if speculative:
                    turn_phase = "await_speculative_confirm"
                    await self._wait_speculative_release()

                if text_buffer and not self._cancel_turn.is_set():
                    turn_phase = "tts_synthesize_tail_buffer"
                    self._schedule_tts(text_buffer)

                if not self._cancel_turn.is_set():
                    turn_phase = "await_tts_before_done"
                    await self._await_turn_deadline(self._await_tts_chain())
                    if not self._speculative_unconfirmed():
                        await self._finish_hangup_rearm(user_text, full_response)

            if not self._cancel_turn.is_set():
                turn_phase = "emit_agent_text_done"
                done_text = full_response
                if full_response.strip():
                    self._transcript.append(TranscriptEntry(role="assistant", text=full_response))
                elif self._hangup_farewell_text:
                    # The model never produced a reply. The farewell already
                    # went to the transcript inside the hangup wait.
                    done_text = self._hangup_farewell_text
                # run_id makes this a current pointer to the conversation: pass
                # it as parent_id over HTTP to continue on another transport.
                await self._emit(AgentTextDone(text=done_text, run_id=self._turn_run_id()))
                self._turn_finalized_ok = True
                logger.debug(
                    "turn_agent_text_done_emitted",
                    response_chars=len(full_response),
                    **_trace_debug_fields(),
                )

        except asyncio.CancelledError:
            logger.debug(
                "turn_cancelled_error",
                turn_phase_at_cancel=turn_phase,
                response_chars=len(full_response),
                **_trace_debug_fields(),
            )
            turn_phase = f"cancelled_during_{turn_phase}"
            raise
        except TimeoutError:
            # Hung LLM / tool / TTS drain hit the wall-clock cap. Surface an
            # error, speak a short apology if the caller heard nothing, and let
            # the session stay open for a retry — do not re-raise.
            turn_phase = "timeout"
            # A deadline can expire while the final drain shields earlier feeds.
            # Stop the whole chain before fallback speech opens another context.
            tasks = list(self._tts_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._tts_tail = None
            await self._abort_tts_stream()
            if self._abandon_own_unconfirmed_attempt(reason="turn_timeout"):
                turn_phase = "cancelled_during_speculative_timeout"  # reported as interrupted, like any discard
                return
            logger.error(
                "turn_timeout",
                timeout_secs=self.turn_timeout_secs,
                response_chars=len(full_response),
                had_audio=self._turn_first_audio_at is not None,
                **_trace_debug_fields(),
            )
            await self._emit(SessionError(message=f"Turn timed out after {self.turn_timeout_secs:g}s"))
            fallback = (self.turn_timeout_fallback or "").strip()
            if fallback and self._turn_first_audio_at is None and not self._cancel_turn.is_set():
                try:
                    await self._abort_tts_stream()
                    # The hung component may be the TTS itself, in which case an
                    # unbounded rescue would hang exactly like the turn it is
                    # rescuing. Bound it; on expiry we give up on the apology.
                    async with asyncio.timeout(min(self.turn_timeout_secs, 10.0)):
                        await self._speak(fallback)
                    self._transcript.append(TranscriptEntry(role="assistant", text=fallback))
                    # The apology is session-synthesized, but the timed-out run
                    # persisted in the generator's aclose — its id still names
                    # the thread. None if the run never started.
                    await self._emit(AgentTextDone(text=fallback, run_id=self._turn_run_id()))
                    self._turn_finalized_ok = True
                except Exception as e:
                    logger.warning("turn_timeout_fallback_failed", error=str(e), exc_info=True)
        except Exception as e:
            turn_phase = "exception"
            if self._abandon_own_unconfirmed_attempt(reason="turn_error"):
                turn_phase = "cancelled_during_speculative_error"  # reported as interrupted, like any discard
                logger.warning("speculative_turn_error", error=str(e), exc_info=True)
                return
            logger.error("turn_error", error=str(e), exc_info=True)
            await self._emit(SessionError(message=f"Turn failed: {e}"))
        finally:
            if voice_token is not None:
                _current_voice_session.reset(voice_token)
            if speculative_token is not None:
                reset_speculative_gate(speculative_token)
            # Cancel-hard: ``interrupt()`` may cancel this task while finally is
            # awaiting TTS gather / metrics emit. Those awaits must not skip
            # truncation, ``_last_run_context`` update, or trace re-save.
            logger.debug(
                "turn_finally",
                turn_phase=turn_phase,
                will_aclose=agen is not None,
                response_chars=len(full_response),
                **_trace_debug_fields(),
            )
            try:
                # A filler that hasn't spoken yet is pointless once the turn is
                # over (reply done, interrupted, or errored) — cancel it before
                # the TTS teardown below.
                if self._turn_filler_task is not None and not self._turn_filler_task.done():
                    self._turn_filler_task.cancel()
                    try:
                        await asyncio.shield(asyncio.gather(self._turn_filler_task, return_exceptions=True))
                    except asyncio.CancelledError:
                        pass
                # Only a normal completion drained the chain. Handover skips that drain.
                self._tts_tail = None
                if turn_phase != "emit_agent_text_done" or self._handover_status is not None:
                    for t in list(self._tts_tasks):
                        if not t.done():
                            t.cancel()
                    if self._tts_tasks:
                        try:
                            await asyncio.shield(asyncio.gather(*self._tts_tasks, return_exceptions=True))
                        except asyncio.CancelledError:
                            pass
                    try:
                        await asyncio.shield(self._abort_tts_stream())
                    except asyncio.CancelledError:
                        pass
                self._tts_tasks.clear()
                # Metrics: finalize and emit exactly once per turn attempt (interrupted included).
                # Runs before ``agen.aclose()`` so interrupted turns still get final metrics
                # attached to the trace before it is persisted.
                interrupted = self._cancel_turn.is_set() or turn_phase.startswith("cancelled_during")
                try:
                    turn_metrics = self._build_turn_metrics(user_text, interrupted=interrupted)
                    self._metrics.append(turn_metrics)
                    self._attach_metrics_to_trace(turn_metrics)
                    await self._emit(TurnMetricsEvent(metrics=turn_metrics))
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.debug("turn_metrics_failed", error=str(e))
                # Close the Agent async generator *before* mutating session state so nested
                # ``voice_live.llm`` spans flush OUTPUT while the run context is still valid.
                # ``task.cancel()`` does not trigger ``async for``'s implicit ``aclose()``.
                #
                # STT often commits again (segment end / refinement) while we're still in
                # ``await _speak`` — ``interrupt()`` cancels this task.  ``CancelledError`` is
                # not a subclass of ``Exception``, so ``suppress(Exception)`` alone lets
                # ``aclose()`` abort before Runnable ``finally`` runs → no OUTPUT in logs.
                if agen is not None:
                    logger.debug("turn_agent_aclose_begin", **_trace_debug_fields())
                    try:
                        await asyncio.shield(agen.aclose())
                    except asyncio.CancelledError:
                        logger.debug(
                            "turn_agent_aclose_swallowed_cancelled_error",
                            **_trace_debug_fields(),
                        )
                    except Exception as e:
                        logger.debug(
                            "turn_agent_aclose_error",
                            error=str(e),
                            **_trace_debug_fields(),
                        )
                    else:
                        logger.debug("turn_agent_aclose_ok", **_trace_debug_fields())

                # Interruption truncation runs after aclose so the salvaged partial
                # assistant message is already in the root span's memory.
                #
                # ``replace_last``: the barge-in can land while this turn awaits the
                # final TTS chain — ``_await_tts_chain`` swallows the cancellation of
                # the TTS tasks, so the turn resumes normally and commits the *full*
                # reply (transcript + AgentTextDone) with ``_cancel_turn`` already
                # set. In that case the committed entry must be rewritten in place;
                # appending would leave the full entry plus a duplicate heard-prefix
                # entry (and ``interrupt()`` skips its own rewrite once
                # ``_last_interruption_heard_text`` is set here).
                truncated = False
                if interrupted:
                    try:
                        truncated = self._apply_interruption_truncation(
                            ctx=get_run_context(),
                            replace_last=self._turn_finalized_ok,
                        )
                    except Exception as e:
                        logger.warning("turn_truncation_failed", error=str(e), exc_info=True)
                ctx = get_run_context()
                # An empty trace means no run happened this turn — the ambient
                # context is the pre-turn seed (call_context / parent_run_id)
                # after a pre-run timeout or cancel. Adopting it would make the
                # NEXT turn's run invisible to _turn_run_id: the agent reuses
                # the empty-trace seed, so the retry's context is identical to
                # _last_run_context and its genuine run would report None.
                # A discarded speculative attempt must not become the parent of
                # the turn that replaces it.
                if self._drop_speculative_context:
                    self._last_run_context = self._speculative_prior_context
                elif ctx is not None and ctx._trace:
                    self._last_run_context = ctx
                    # Re-persist the trace: the agent's own generator saved it on
                    # exhaustion, *before* this finally attached the final metrics.
                    # Live-object providers (in-memory) see the mutation anyway, but
                    # serializing providers (jsonl, platform) captured the provisional
                    # snapshot — without this re-save, stored voice_turn_metrics stay
                    # incomplete (e.g. null llm_total_ms). Providers already receive
                    # one put() per span completion and keep the latest snapshot per
                    # run id, so an extra save is consistent with their contract.
                    try:
                        await asyncio.shield(
                            self._save_turn_trace(ctx, rewritten=truncated or self._turn_memory_reconciled)
                        )
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        logger.debug("turn_trace_resave_failed", error=str(e))
            finally:
                # Last step of this task, after any note_run it still managed.
                # Only rewind when the head is still this task's run, so a
                # newer turn that already took it is left alone.
                if speculative and self._drop_speculative_context:
                    self._last_run_context = self._speculative_prior_context
                    if speculative_run_id is not None:
                        self._speculative_discarded_run_id = speculative_run_id
                    self._rewind_discarded_speculative_head()
                self._is_speaking = False
                # A tool announced but never finished must not keep the next
                # caller turn from starting.
                self._release_unfinished_tool_batch()
                self._active_turn_user_text = ""
                self._turn_speculative = False
                self._drop_speculative_context = False
                await self._settle_audio_hold_at_turn_end()
                self._turn_is_event = False
                self._turn_asked_caller = False
                ran, self._turn_run_context = self._turn_run_context, None
                if followup is not None:
                    # Cut before its run started (a barge-in right after the
                    # start): what it carried goes back for the caller's turn.
                    followup.release()
                # With how the turn's run ended: a chat sharing the conversation holds what is typed
                # while the call's question waits, and gets the session back knowing it does.
                root = ran.root_span() if ran is not None else None
                self._scheduler.turn_finished(is_parked(root.status) if root is not None else None)
                self._watch_for_event_turns()

    # -- Internal: tool-call filler ------------------------------------------

    def _spoken_assistant_text(self) -> str:
        """Everything the assistant said out loud this turn — filler included.

        Echo suppression must match against the filler phrase too (it plays
        through the same speaker); reconciliation and truncation keep using
        ``_turn_assistant_text``, which stays reply-only.

        The greeting joins it for as long as it can still be echoing: before
        the first turn, and afterwards while its audio is out on the wire. That
        second half is the case that matters — a deferred barge-in starts turn
        one *mid-opener*, and a window that closed on turn start would hand the
        speakerphone's echo of the rest of the opener back as a user utterance.

        Dropping it once the audio has drained is deliberate:
        ``_likely_stt_echo`` suppresses any verbatim substring, so a permanent
        entry would silently swallow a caller who later says a phrase the
        opener happened to contain ("your appointment").

        An unconfirmed speculative reply is not in it: its audio is held, so
        nothing of it can echo, and a caller whose words it happens to contain
        ("hello" against "Hello! How can I help?") is not their own echo. The
        reply heard before it is, until the echo grace after that reply's audio
        finished playing: its echo can still be landing ("booking is confirmed").
        """
        if self._latest_turn_unheard:
            # A speculative attempt none of whose audio played (held, or discarded): nothing of it can echo,
            # its filler included. The reply heard before it still can.
            heard = self._last_heard_text if time.monotonic() <= self._audio_plays_until + _ECHO_GRACE_SECS else ""
            return heard or self._with_echoing_greeting("")
        return self._audible_turn_text()

    def _audible_turn_text(self) -> str:
        """This turn's filler and reply, and the greeting while it can still echo."""
        spoken = self._with_echoing_greeting(self._turn_assistant_text)
        if self._turn_filler_text:
            return f"{self._turn_filler_text} {spoken}".strip()
        return spoken

    def _with_echoing_greeting(self, spoken: str) -> str:
        if self._greeting_text and (
            self._turn_index == 0 or self._greeting_speaking or self._greeting_pending_bytes() > 0
        ):
            return f"{self._greeting_text} {spoken}".strip()
        return spoken

    def _own_llm_path(self) -> str | None:
        """Path of the session agent's own LLM events — the only text that is spoken.

        For an agent without a local path, the turn infers it from the root of
        the first model event, including one from a nested agent.
        """
        path = getattr(self.agent, "_path", None)
        return f"{path}.llm" if isinstance(path, str) and path else None

    def _maybe_schedule_filler(self, tool_name: str) -> None:
        """Note a tool call, and kick off the filler flow if the turn has none yet.

        At most one flow per turn — later tool calls (same or subsequent LLM
        iterations) reuse the guard, and a flow armed at turn start
        (``think_delay_secs``) learns of the call through ``_turn_tool_seen``.
        The flow itself decides whether anything is actually spoken.
        """
        self._turn_tool_name = tool_name
        if self._turn_tool_seen_at is None:
            self._turn_tool_seen_at = time.monotonic()
            self._turn_tool_seen.set()
        listed = self.filler is None or self.filler.tools is None or tool_name in self.filler.tools
        if _is_hangup_tool_name(tool_name) or not listed or self._hangup_filler_blocked:
            # Named hangup tools block before the handler runs, so a zero
            # soft-timeout cannot speak "One moment." ahead of commit_hangup.
            # A tool left out of ``filler.tools`` is blocked the same way: it
            # says its own line (a transfer, a goodbye under another name).
            self._block_hangup_filler()
            return
        if self.filler is None or not self.filler.enabled or self._turn_filler_task is not None or self._turn_is_event:
            return
        self._turn_filler_task = asyncio.create_task(self._filler_flow())

    async def _until_first_filler_due(self) -> None:
        """Return once the turn's first filler is due.

        That is ``delay_secs`` after the first tool call or ``think_delay_secs``
        after the turn began, whichever comes first.
        """
        think = self.filler.think_delay_secs
        while True:
            due: list[float] = []
            if think is not None:
                due.append(self._turn_started_at + think)
            if self._turn_tool_seen_at is not None:
                due.append(self._turn_tool_seen_at + self.filler.delay_secs)
            wait = max(0.0, min(due) - time.monotonic()) if due else None
            if self._turn_tool_seen_at is not None or wait == 0.0:
                if wait:
                    await asyncio.sleep(wait)
                return
            try:
                await asyncio.wait_for(self._turn_tool_seen.wait(), timeout=wait)
            except TimeoutError:
                return

    def _filler_phrase_options(self) -> list[str]:
        phrases = self.filler.phrases if self.filler is not None else None
        if isinstance(phrases, dict):
            return phrases.get(language_key(self._own_line_language())) or phrases.get("*") or []
        return phrases or []

    def _instant_filler_phrase(self) -> str | None:
        """A ready-made line from ``FillerConfig.phrases`` for the call's language, or None.

        One not said yet this call, else one from the half said longest ago:
        every line is heard before any repeats, and none comes back within
        half the list. Only a choice: the flow records it when it speaks it, so
        a line picked for a turn whose reply came first does not push it back.
        """
        options = self._filler_phrase_options()
        if not options:
            return None
        said = self._filler_phrases_said
        unsaid = [p for p in options if p not in said]
        if unsaid:
            return random.choice(unsaid)
        oldest_first = sorted(options, key=said.index)
        return random.choice(oldest_first[: max(1, len(oldest_first) // 2)])

    def _record_filler_phrase(self, phrase: str) -> None:
        self._filler_phrases_said = [p for p in self._filler_phrases_said if p != phrase] + [phrase]

    def _filler_ok_to_speak(self) -> bool:
        """The turn is still live and nothing has been spoken since the last
        filler (baselines are 0 before the first one — nothing spoken at all).

        ``_turn_assistant_text`` matters too: streamed deltas can sit in the
        TTS buffer below the flush threshold (nothing *scheduled* yet), but a
        spoken preamble is coming — a filler on top of it would double-talk.
        """
        return (
            not self._hangup_filler_blocked
            and not self._cancel_turn.is_set()
            and not self._turn_finalized_ok
            and not self._speculative_unconfirmed()
            and not self._turn_assistant_text.strip()
            and not self._turn_tts_scheduled_text
            and self._turn_tts_segments == self._turn_filler_segments_baseline
            and self._turn_audio_bytes == self._turn_filler_audio_baseline
        )

    async def _filler_flow(self) -> None:
        """Speak the first filler once it is due; optionally repeat.

        The first line is a ready-made one when ``phrases`` has one for the
        call's language. Otherwise it is generated, and a generation triggered
        by a tool call overlaps the grace delay (latency-critical); one armed
        at turn start waits for a tool call or its thinking deadline rather
        than spend an LLM call on every turn. Follow-ups (``repeat_secs``) fire
        only on continued silence and generate on demand — no speculative
        LLM call per window.
        """
        spoken = self._turn_filler_spoken
        try:
            if self.filler.soft_timeout_secs is not None:
                # Opt-in progress line. The classic delay/think path below is
                # unchanged when this is unset.
                await self._soft_timeout_flow(spoken)
                return
            if spoken:
                # An empty retry is only allowed before any tool call, so
                # earlier phrases covered thinking and may still need a tool filler.
                await self._followup_fillers(spoken, covered_tool=False)
                return
            phrase = self._instant_filler_phrase()
            gen: asyncio.Task[str | None] | None = None
            if phrase is None and self._turn_tool_seen_at is None and self.filler.think_delay_secs is not None:
                # A tool arriving during the thinking wait should start
                # generation immediately, overlapping the remaining grace
                # period. The speech deadline below still gates playback.
                wait = max(0.0, self._turn_started_at + self.filler.think_delay_secs - time.monotonic())
                try:
                    await asyncio.wait_for(self._turn_tool_seen.wait(), timeout=wait)
                except TimeoutError:
                    pass
                if not self._filler_ok_to_speak():
                    return
            if phrase is None and self._turn_tool_seen_at is not None:
                gen = asyncio.create_task(self._generate_filler(self._turn_tool_name, spoken))
            try:
                await self._until_first_filler_due()
                if not self._filler_ok_to_speak():
                    return
                # Chosen again now that it is due: an application that tells the caller's language itself
                # (``set_spoken_language``) does so with the turn, which started while this waited.
                phrase = self._instant_filler_phrase()
                ready_made = phrase is not None
                if phrase is None:
                    if gen is None:
                        gen = asyncio.create_task(self._generate_filler(self._turn_tool_name, spoken))
                    async with asyncio.timeout(self.filler.timeout_secs):
                        phrase = await asyncio.shield(gen)
            except TimeoutError:
                logger.debug("filler_generation_timeout", tool=self._turn_tool_name, **_trace_debug_fields())
                return
            finally:
                if gen is not None and not gen.done():
                    gen.cancel()
            # Re-check: the reply may have started streaming while we generated.
            if not phrase or not self._filler_ok_to_speak():
                return
            if ready_made:
                self._record_filler_phrase(phrase)
            covered_tool = self._turn_tool_seen_at is not None
            await self._speak_filler(phrase, self._turn_tool_name or "")
            await self._followup_fillers(spoken, covered_tool)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Dead air is the status quo — a broken filler must never surface
            # to the caller as an error.
            logger.warning("filler_failed", error=str(e), tool=self._turn_tool_name, **_trace_debug_fields())

    async def _followup_fillers(self, spoken: list[str], covered_tool: bool) -> None:
        """Continue the caller turn's filler budget, including across an empty retry."""
        if not covered_tool and self.filler.repeat_secs is None and len(spoken) < self.filler.max_per_turn:
            await self._tool_filler_after_think(spoken)
            return

        while self.filler.repeat_secs is not None and len(spoken) < self.filler.max_per_turn:
            due = self._turn_filler_spoke_at + self.filler.repeat_secs
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            if not self._filler_ok_to_speak():
                return
            try:
                async with asyncio.timeout(self.filler.timeout_secs):
                    phrase = await self._generate_filler(self._turn_tool_name, spoken)
            except TimeoutError:
                logger.debug("filler_generation_timeout", tool=self._turn_tool_name, **_trace_debug_fields())
                return
            if not phrase or not self._filler_ok_to_speak():
                return
            await self._speak_filler(phrase, self._turn_tool_name or "")

    async def _tool_filler_after_think(self, spoken: list[str]) -> None:
        """The filler for a tool called after a ``think_delay_secs`` filler went out.

        Without repeats the think filler would be the turn's only one, and a
        slow tool after it would run in silence. Due ``delay_secs`` after the
        later of the call and the think filler, so a tool called while that
        filler plays does not get a second line straight after it. Generation
        overlaps the wait, as it does for a tool's first filler.
        """
        spoke_at = self._turn_filler_spoke_at
        await self._turn_tool_seen.wait()
        if not self._filler_ok_to_speak():
            return
        gen = asyncio.create_task(self._generate_filler(self._turn_tool_name, spoken))
        try:
            due = max(self._turn_tool_seen_at or 0.0, spoke_at) + self.filler.delay_secs
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            if not self._filler_ok_to_speak():
                return
            async with asyncio.timeout(self.filler.timeout_secs):
                phrase = await asyncio.shield(gen)
        except TimeoutError:
            logger.debug("filler_generation_timeout", tool=self._turn_tool_name, **_trace_debug_fields())
            return
        finally:
            if not gen.done():
                gen.cancel()
        if not phrase or not self._filler_ok_to_speak():
            return
        await self._speak_filler(phrase, self._turn_tool_name or "")

    def _turn_still_open(self) -> bool:
        return not self._cancel_turn.is_set() and not self._turn_finalized_ok

    def _progress_audio_busy(self) -> bool:
        """True while agent audio is in flight or a reply is about to take the wire.

        A preamble that has finished synthesizing is not busy: the quiet window
        starts after it. Unscheduled reply text is busy so a filler does not
        start in the gap before that text is handed to speech.
        """
        if self._tts_tasks or self.playback.is_playing:
            return True
        text = self._turn_assistant_text
        scheduled = self._turn_tts_scheduled_text
        return bool(text.strip()) and len(scheduled) < len(text) and bool(text[len(scheduled) :].strip())

    def _soft_timeout_still_quiet(self) -> bool:
        # Only a running tool is a wait. Once the batch has returned, the model
        # is writing the answer, and a line then lands just ahead of it.
        return (
            not self._hangup_filler_blocked
            and self._turn_still_open()
            and self._turn_tool_batch_inflight > 0
            and not self._progress_audio_busy()
            and self._turn_audio_bytes == self._soft_audio_baseline
            and self._turn_tts_segments == self._soft_segments_baseline
        )

    async def _await_continuous_quiet(self, window: float) -> bool:
        """True after ``window`` seconds with no agent audio.

        LiveKit ``with_filler``: the delay is continuous idle. Speech resets
        the dwell instead of talking over a preamble or the answer. ElevenLabs
        soft timeout: if the response arrives first, nothing is spoken.
        Returning false means the turn ended or was interrupted before a full
        quiet window.
        """
        while self._turn_still_open():
            if self._hangup_filler_blocked:
                return False
            while self._turn_still_open() and (self._progress_audio_busy() or self._turn_tool_batch_inflight == 0):
                await asyncio.sleep(0.01)
            if not self._turn_still_open():
                return False
            self._soft_audio_baseline = self._turn_audio_bytes
            self._soft_segments_baseline = self._turn_tts_segments
            deadline = time.monotonic() + window
            reset = False
            while time.monotonic() < deadline:
                if not self._turn_still_open():
                    return False
                if not self._soft_timeout_still_quiet():
                    reset = True
                    break
                remaining = deadline - time.monotonic()
                await asyncio.sleep(min(0.01, remaining))
            if not reset and self._soft_timeout_still_quiet():
                return True
        return False

    def _static_progress_phrase(self, spoken: list[str]) -> tuple[str | None, bool]:
        """``(phrase, from_phrase_list)`` when no model call is needed.

        ``message`` wins for every progress line. Otherwise the first line can
        be a ready-made ``phrases`` entry; follow-ups are generated.
        """
        if self.filler.message:
            return self.filler.message, False
        if not spoken:
            phrase = self._instant_filler_phrase()
            if phrase:
                return phrase, True
        return None, False

    async def _speak_think_filler_if_due(self, spoken: list[str]) -> None:
        """Pre-tool cover when soft timeout is on and ``think_delay_secs`` is set.

        Soft timeout itself waits for a tool. A tool that arrives during this
        wait skips the think line and is covered by the progress line instead.
        """
        think = self.filler.think_delay_secs
        if think is None or spoken or self._turn_tool_seen_at is not None:
            return
        wait = max(0.0, self._turn_started_at + think - time.monotonic())
        try:
            await asyncio.wait_for(self._turn_tool_seen.wait(), timeout=wait)
        except TimeoutError:
            pass
        if self._turn_tool_seen_at is not None or not self._filler_ok_to_speak():
            return
        phrase, ready_made = self._static_progress_phrase(spoken)
        if phrase is None:
            try:
                async with asyncio.timeout(self.filler.timeout_secs):
                    phrase = await self._generate_filler(None, spoken)
            except TimeoutError:
                logger.debug("filler_generation_timeout", tool=None, **_trace_debug_fields())
                return
        if not phrase or not self._filler_ok_to_speak():
            return
        if ready_made:
            self._record_filler_phrase(phrase)
        await self._speak_filler(phrase, "")

    async def _soft_timeout_flow(self, spoken: list[str]) -> None:
        """Speak a progress line after a quiet tool wait, then keep waiting.

        ElevenLabs ``soft_timeout_config``: after ``timeout_seconds`` with no
        response, speak ``message`` (or a generated line) and continue waiting
        for the real response. One line unless ``repeat_secs`` re-arms, their
        ``max_soft_timeouts_per_generation`` default of 1. LiveKit
        ``ctx.with_filler(delay=)``: the line goes straight to speech, is not
        added to the reply, and is cancelled if the wait ends first.

        The line is normal turn speech. ``interrupt()`` sets ``_cancel_turn``
        and cancels the TTS task, so barge-in cuts it the same way it cuts a
        reply. A per-tool interruption mode that suppresses that cancel (when
        one is configured) holds the filler with the rest of the tool's speech.

        Pipecat's ``on_function_calls_started`` speaks immediately. This wait
        does not: a tool that finishes inside the window stays silent.
        """
        await self._speak_think_filler_if_due(spoken)
        if not self._turn_still_open():
            return
        if self._turn_tool_seen_at is None:
            await self._turn_tool_seen.wait()
        if not self._turn_still_open():
            return

        first = True
        while len(spoken) < self.filler.max_per_turn and self._turn_still_open():
            window = self.filler.soft_timeout_secs if first else self.filler.repeat_secs
            if window is None:
                return
            if not await self._emit_soft_timeout_line(spoken, window):
                return
            first = False
            if self.filler.repeat_secs is None:
                return

    async def _emit_soft_timeout_line(self, spoken: list[str], window: float) -> bool:
        """Speak one progress line after ``window`` of silence. False → stop."""
        phrase, ready_made = self._static_progress_phrase(spoken)
        gen: asyncio.Task[str | None] | None = None
        if phrase is None:
            # Overlap the model call with the quiet window, same as a tool filler.
            gen = asyncio.create_task(self._generate_filler(self._turn_tool_name, spoken))
        try:
            if not await self._await_continuous_quiet(window):
                return False
            # Chosen again after the wait, as in ``_filler_flow``.
            phrase, ready_made = self._static_progress_phrase(spoken)
            if phrase is None:
                if gen is None:
                    gen = asyncio.create_task(self._generate_filler(self._turn_tool_name, spoken))
                try:
                    async with asyncio.timeout(self.filler.timeout_secs):
                        phrase = await asyncio.shield(gen)
                except TimeoutError:
                    logger.debug("filler_generation_timeout", tool=self._turn_tool_name, **_trace_debug_fields())
                    return False
            if not phrase or not self._soft_timeout_still_quiet():
                return False
            if ready_made:
                self._record_filler_phrase(phrase)
            await self._speak_filler(phrase, self._turn_tool_name or "")
            return True
        finally:
            if gen is not None and not gen.done():
                gen.cancel()

    async def _speak_filler(self, phrase: str, tool_name: str) -> None:
        """Synthesize one filler phrase as a dedicated task on the TTS chain.

        A *separate* task claims ``_tts_tail`` (not the flow task, which lives
        through repeat windows) so reply text scheduled mid-filler waits only
        for the speech, never for a sleeping repeat loop.

        This is caller-audible speech (``AudioOutput``), not ``AgentStatus``.
        A speculative hold that keeps reply audio until end of turn must not
        wrap ``filler=True`` — the caller is waiting on a tool and the line
        is the thing they should hear.
        """
        if self._hangup_filler_blocked:
            return
        # No await between the caller's ok-check and this claim.
        speak_task = asyncio.create_task(self._speak_filler_task(phrase, tool_name))
        self._tts_tail = speak_task
        self._tts_tasks.add(speak_task)
        speak_task.add_done_callback(lambda t: self._tts_tasks.discard(t))
        if self.tool_beat_secs:
            self._schedule_filler_beat(speak_task)
        try:
            await speak_task
        except asyncio.CancelledError:
            speak_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await speak_task
            raise

    async def _speak_filler_task(self, phrase: str, tool_name: str) -> None:
        # Text goes in *before* synthesis: audio can start (and echo back
        # through the mic) mid-``_speak``, so suppression must already know
        # the phrase even if we're cancelled halfway through it.
        self._turn_filler_text = f"{self._turn_filler_text} {phrase}".strip()
        logger.info("filler_speak", phrase=phrase, tool=tool_name, **_trace_debug_fields())
        await self._speak(phrase, filler=True)
        if self._cancel_turn.is_set() or ((task := asyncio.current_task()) is not None and task.cancelling()):
            return
        # Everything below commits only after synthesis finishes: a turn
        # cancelled mid-speak must not count a filler that never reached the
        # transcript or the client.
        self._turn_filler_count += 1
        self._turn_filler_spoken.append(phrase)
        self._turn_filler_spoke_at = time.monotonic()
        # Follow-up condition is "nothing spoken since this filler" — snapshot
        # what the filler itself contributed.
        self._turn_filler_segments_baseline = self._turn_tts_segments
        self._turn_filler_audio_baseline = self._turn_audio_bytes
        # Part of what was said on the call (recordings include it), but
        # never `full_response` / agent memory.
        self._transcript.append(TranscriptEntry(role="assistant", text=phrase, filler=True))
        await self._emit(FillerSpoken(text=phrase))

    async def _generate_filler(self, tool_name: str | None, previous: list[str] | None = None) -> str | None:
        """One-shot LLM completion for the phrase.

        Runs as its own root run (Runnable creates a fresh RunContext when it
        sees a live sibling context), so it never nests into the turn's trace.
        ``tool_name`` is None while the model is still thinking, before any call.
        """
        if self._filler_agent is None:
            model = self.filler.model or self.model or self.agent.model
            # The turn agent's params (reasoning off) come along with its model:
            # a thinking model spends the 64 tokens before it writes the phrase.
            same_model = model == getattr(self.agent, "model", None)
            self._filler_agent = Agent(
                name="voice_filler",
                model=model,
                model_params=dict(getattr(self.agent, "model_params", None) or {}) if same_model else {},
                system_prompt=self.filler.system_prompt,
                max_tokens=64,
                tracing_provider=None,
            )
        doing = (
            f"You are now running the {tool_name!r} tool to handle it."
            if tool_name
            else "You are working out how to handle it."
        )
        prompt = f"The user just said: {self._active_turn_user_text!r}\n{doing} Say your filler phrase."
        if previous:
            said = "; ".join(repr(p) for p in previous)
            prompt += (
                f"\nThe work is taking a while and you already told the caller: {said}. "
                "Say a different short follow-up so they know you're still there."
            )
        out = await self._filler_agent(
            prompt=prompt,
            system_prompt=with_reply_language(
                self.filler.system_prompt, self.effective_reply_language() or self.spoken_language
            ),
        ).collect()
        if out.status.code != "success" or out.output is None:
            logger.debug("filler_generation_failed", status=out.status.code, error=out.error)
            return None
        if getattr(out.output, "stop_reason", None) in ("length", "max_tokens"):
            # A phrase cut at the token cap ("Un", "Un momento,") is worse than silence.
            logger.info("filler_generation_truncated", text=out.output.collect_text()[:40])
            return None
        return out.output.collect_text().strip().strip('"').strip() or None

    async def _seed_call_context(self) -> None:
        """Plant turn one's identity before any turn runs: telephony call
        context on the session bag, and the run this call continues from.

        Extra RunContext attrs are dropped when turn 2 forks a child context
        (runnable.py: existing ``_trace`` → new ``RunContext(parent_id=…)``).
        The session bag is not: turn 1 reuses this empty-``_trace`` context,
        ``_save_trace`` writes ``root.session``, and turn 2+ reloads it via
        ``get_session()``.

        ``parent_run_id`` (text → voice continuity) rides the same seed. It
        must be *on the context*, not passed as ``agent(parent_id=…)``: the
        reuse path in ``Runnable.__call__`` keeps an ambient empty-trace
        context as-is and would drop the kwarg. The seed carries the agent's
        tracing provider so ``get_session()`` (here) and memory resolution
        (turn 1) can actually reach the parent run's trace.
        """
        if not self.call_context and not self.parent_run_id:
            return
        ctx = get_run_context()
        if ctx is None:
            # getattr: the session accepts duck-typed agents (tests, custom
            # wrappers); missing attribute falls back to env auto-detection,
            # which is what a bare RunContext() did before the seed carried
            # the provider at all.
            ctx = RunContext(
                parent_id=self.parent_run_id,
                tracing_provider=getattr(self.agent, "tracing_provider", TRACING_UNSET),
            )
        elif self.parent_run_id and ctx.parent_id is None and not ctx._trace:
            # A transport seeded an ambient context of its own (platform run
            # wrapper). Point it at the conversation this call joins; a context
            # that already names a parent or carries spans is left alone.
            ctx.parent_id = self.parent_run_id
            if ctx._bg_store is None:
                bind_background_store(ctx)
        session_data = await ctx.get_session()
        session_data.update(self.call_context)
        set_run_context(ctx)

    # -- Internal: agent-speaks-first greeting --------------------------------

    def _maybe_start_greeting(self) -> None:
        """Arm the opener flow. No-op when no greeting is configured."""
        if self.greeting is None or self._closed:
            return
        self._greeting_task = asyncio.create_task(self._greeting_flow())

    def _greeting_holds_interrupt(self) -> bool:
        """True while a non-interruptible opener still owns the client's ears.

        ``interrupt()`` spares the opener wholesale rather than the greeting
        opting out of cancellation piecemeal, because the parts are not
        separable: the call that truncates ``_speak`` is the same one that
        clears the client's playback buffer and snapshots heard bytes. Skipping
        all of it keeps the "what the user heard" accounting consistent by
        never starting it.

        The window runs to the end of *playback*, not the end of synthesis.
        TTS outruns the wire by design, so a hold that ended with ``_speak``
        would leave the common barge-in shape — opener synthesized, audio still
        queued — cutting the very sentence that says who is calling.

        It closes early if the reply behind the opener has already put audio on
        the wire: the two then share one client-side buffer that cannot be
        cleared selectively, and the opener has fully drained by then anyway
        (``_schedule_tts`` holds the reply until it has). Fillers and the
        turn-timeout fallback reach ``_speak`` without that gate, which is why
        this is checked rather than assumed.

        Barge-in is deferred, not dropped — the commit behind it still reaches
        ``_begin_user_turn``, and that turn's TTS chains behind the opener on
        ``_tts_tail``. Same contract as Vapi's
        ``firstMessageInterruptionsEnabled: false`` and LiveKit's ``on_enter``
        reply node (``allow_interruptions=False``).

        Never gates ``close()``: that sets ``_closed`` before interrupting, and
        a caller who hung up must not hold the box open to the last syllable.
        """
        if self._closed or self.greeting is None or self.greeting.interruptible:
            return False
        if not (self._greeting_speaking or self._greeting_pending_bytes() > 0):
            return False
        return self._turn_audio_bytes == 0

    async def _interrupt_turn_behind_greeting(self) -> None:
        """Tear down a reply queued behind a non-interruptible opener.

        The opener keeps the wire: its audio, the client's playback buffer and
        its transcript entry are all untouched. Only the reply is cancelled —
        and by construction it has not been heard, because its TTS waits for
        the opener to drain before emitting a byte.

        Without this, a *second* commit inside the opener would find the first
        turn still running (``interrupt()`` spared it along with the greeting)
        and ``_begin_user_turn`` would simply overwrite the task handle,
        leaving two turns racing on one session's turn state.
        """
        if self._current_turn_task is None or self._current_turn_task.done():
            return
        streamed = self._turn_assistant_text
        logger.info(
            "session_turn_cancelled_behind_greeting",
            assistant_chars=len(streamed),
            **_trace_debug_fields(),
        )
        self._cancel_turn.set()
        # The opener is deliberately outside ``_tts_tasks`` while it is
        # non-interruptible, so this drains the reply's segments only.
        for t in list(self._tts_tasks):
            if not t.done():
                t.cancel()
        if self._tts_tasks:
            await asyncio.gather(*self._tts_tasks, return_exceptions=True)
        self._tts_tasks.clear()
        await self._abort_tts_stream()
        self._current_turn_task.cancel()
        with contextlib.suppress(Exception):
            await reap(self._current_turn_task)
        self._rewind_discarded_speculative_head()
        self._active_turn_user_text = ""
        self._turn_finalized_ok = False
        self._is_speaking = False
        heard = self._last_interruption_heard_text
        self._last_interruption_heard_text = None
        # Only when the reply actually streamed text: the client rewrites its
        # newest assistant bubble on this event, and the opener's bubble is
        # still open. Announcing a reply that never produced a token would make
        # the client drop the opener instead.
        if streamed:
            await self._emit(SessionInterrupted(heard_text=heard or ""))
        # The cancelled turn nulled ``_tts_tail`` in its ``finally``. The opener
        # is still speaking and still owns the chain — put it back, or the next
        # reply will talk over it.
        if self._greeting_speak_task is not None and not self._greeting_speak_task.done():
            self._tts_tail = self._greeting_speak_task

    def _greeting_still_wanted(self) -> bool:
        """False once the caller has spoken first (or the session is closing).

        ``delay_ms`` and LLM-authored openers both leave a window in which the
        callee says "hello?" first. Speaking now would talk over their turn, and
        the reason for an opener — that the agent must not wait to be prompted —
        no longer applies once it has been.
        """
        if self._closed:
            return False
        if self._current_turn_task is not None or self._held_user_text is not None:
            logger.info("greeting_skipped", reason="user_spoke_first")
            return False
        return True

    def _user_has_spoken(self) -> bool:
        """Any user speech at all this session — a partial counts, a commit counts."""
        return self._last_partial_at > 0 or self._last_commit_at > 0

    async def _greeting_flow(self) -> None:
        """Hold ``delay_ms``, optionally give the other side first go, resolve the line, speak it."""
        try:
            if self.greeting.delay_ms:
                await asyncio.sleep(self.greeting.delay_ms / 1000)
                if not self._greeting_still_wanted():
                    return
            if self.greeting.after_user_silence_secs:
                # Wait-for-pickup: the callee's "hello?" opens turn one and the
                # agent answers *that*; only a silent line gets the opener.
                deadline = time.monotonic() + self.greeting.after_user_silence_secs
                while time.monotonic() < deadline:
                    if self._closed or self._user_has_spoken():
                        logger.info("greeting_skipped", reason="user_spoke_first")
                        return
                    await asyncio.sleep(0.05)
                if not self._greeting_still_wanted():
                    return
                logger.info(
                    "greeting_after_user_silence",
                    waited_secs=self.greeting.after_user_silence_secs,
                )
            # Static text wins when both are set: ~300ms to first audio against
            # ~1.5s for a generated line, and the wording is known in advance.
            text = (self.greeting.text or "").strip()
            if not text:
                text = (await self._generate_greeting() or "").strip()
                if not text or not self._greeting_still_wanted():
                    return
            await self._await_greeting_speech(self._claim_greeting(text))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Silence at the top of the call is the status quo, not something to
            # surface to the caller as a session error.
            logger.warning("greeting_failed", error=str(e), exc_info=True)

    # -- Internal: user-idle re-engagement ------------------------------------

    def _agent_busy(self) -> bool:
        """Anything that means "it is not the user's silence we are looking at"."""
        if self._is_speaking or self._greeting_speaking or self._idle_prompt_speaking:
            return True
        if self._current_turn_task is not None and not self._current_turn_task.done():
            return True
        if self._greeting_task is not None and not self._greeting_task.done():
            return True  # opener still pending (delay_ms / after_user_silence window)
        if self._held_user_text is not None:
            return True  # a commit is being held for the user to finish
        if self._last_partial_at > self._last_commit_at:
            return True  # the user is mid-utterance
        return self.playback.is_playing or self._greeting_pending_bytes() > 0

    def _user_last_active_at(self) -> float:
        return max(self._last_partial_at, self._last_commit_at, self._last_user_activity_at or 0.0)

    async def _user_idle_watch(self) -> None:
        """Speak a prompt after ``timeout_secs`` of user silence; hang up after ``hangup_after_secs``.

        Polls rather than hooking every state transition: the states that count
        as "busy" live in five places (turn, greeting, filler, playback drain,
        held commit) and a 100ms poll is invisible against an 8s timeout.
        """
        cfg = self.user_idle
        if cfg is None:
            return
        try:
            while not self._closed:
                await asyncio.sleep(0.1)
                if self._closed:
                    return
                now = time.monotonic()
                # After a handover the platform decides when the call ends: the caller may be listening to the
                # person a bridge brought in, and hanging up would drop them both.
                if cfg.hangup_after_secs is not None and not self._agent_busy() and self._handover_status is None:
                    # The agent's tools running (a bridge ringing) is not the caller's silence.
                    heard = self._user_last_active_at()
                    silent_for = now - heard - self._tool_secs_since(heard, now)
                    if silent_for >= cfg.hangup_after_secs:
                        logger.info(
                            "user_idle_hangup",
                            silent_secs=round(silent_for, 1),
                            prompts_spoken=self._idle_prompt_count,
                        )
                        await self.close()
                        return
                if self._agent_busy() or self._handover_status is not None:
                    self._idle_since = None
                    continue
                if self._idle_since is None:
                    self._idle_since = now
                    continue
                if self._idle_prompt_count >= cfg.max_count:
                    continue
                if now - self._idle_since < cfg.timeout_secs:
                    continue
                text = cfg.line_for(self._idle_prompt_count) or (await self._generate_idle_prompt() or "").strip()
                if not text or self._agent_busy() or self._closed:
                    # The user spoke while we were generating — no prompt.
                    self._idle_since = None
                    continue
                self._idle_prompt_count += 1
                logger.info(
                    "user_idle_prompt",
                    count=self._idle_prompt_count,
                    max_count=cfg.max_count,
                    idle_secs=round(now - self._idle_since, 1),
                    text_preview=text[:120],
                )
                await self._speak_idle_prompt(text)
                self._idle_since = None
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a re-engagement nicety must never end the call
            logger.warning("user_idle_watch_failed", error=str(e), exc_info=True)

    async def _speak_idle_prompt(self, text: str) -> None:
        """Say ``text`` outside any turn: interruptible, transcribed, not a turn metric.

        Same shape as an interruptible opener, with its own bookkeeping:

        * ``_is_speaking`` is raised for the duration so ``interrupt()`` sees
          the prompt as active from the first synthesized byte, not only once
          the client reports playback — a callee answering "are you still
          there?" barges in either way.
        * The prompt is in ``_tts_tasks``, so ``interrupt()`` cancels it; the
          cancel path seals the client's bubble with what was heard
          (``_truncate_idle_prompt`` ran inside ``interrupt()`` first).
        * It only ever starts once the previous reply has fully drained
          (``_agent_busy``), so that reply has nothing left to truncate:
          ``_turn_finalized_ok`` is cleared so a barge-in here is attributed to
          the prompt, never re-run against the finished turn.
        """
        self._idle_prompt_speaking = True
        self._is_speaking = True
        self._turn_finalized_ok = False
        self._idle_played_baseline = self.playback.played_bytes
        self._idle_entry = TranscriptEntry(role="assistant", text=text)
        self._transcript.append(self._idle_entry)
        await self._emit(AgentTextDelta(text=text))
        speak_task = asyncio.create_task(self._speak(text, idle=True))
        self._tts_tail = speak_task
        self._tts_tasks.add(speak_task)
        speak_task.add_done_callback(lambda t: self._tts_tasks.discard(t))
        try:
            # Barge-in stops just the prompt. Cancelling the watch must stop its loop too.
            await reap(speak_task)
        finally:
            self._idle_prompt_speaking = False
            self._is_speaking = False
            self._idle_record = None
            self._idle_entry = None
            if speak_task.cancelled():
                # interrupt() mapped playback to the heard prefix. Seal the client's open bubble.
                await self._emit(AgentTextDone(text=self._last_interruption_heard_text or ""))
        if not speak_task.cancelled():
            await self._emit(AgentTextDone(text=text))

    def _truncate_idle_prompt(self) -> None:
        """Align the idle prompt's transcript entry with what the caller heard.

        Called from ``interrupt()`` before the client's buffer is cleared, like
        :meth:`_truncate_greeting`. The prompt is not the session's first audio,
        so heard bytes are measured from the played-bytes origin it started at.
        """
        record = self._idle_record
        self._idle_record = None
        if record is None or self._idle_entry is None:
            return
        full = str(record[0])
        played = max(0, self.playback.played_bytes - self._idle_played_baseline)
        heard = map_played_bytes_to_text([(full, int(record[1]))], played)
        if self._recorder is not None:
            self._recorder.drop_agent_tail(max(0, int(record[1]) - played))
        # By construction the prompt is the newest thing said (it only starts
        # when nothing else is), so SessionInterrupted — and the cancelled
        # speak task's AgentTextDone — describe it, heard in full or not.
        self._last_interruption_heard_text = heard
        if heard == full:
            return
        index = next((i for i, e in enumerate(self._transcript) if e is self._idle_entry), None)
        if index is None:
            return
        logger.info(
            "user_idle_prompt_truncation",
            heard_chars=len(heard),
            prompt_chars=len(full),
            **_trace_debug_fields(),
        )
        if heard:
            self._idle_entry = TranscriptEntry(role="assistant", text=heard)
            self._transcript[index] = self._idle_entry
        else:
            self._transcript.pop(index)
            self._idle_entry = None

    async def _generate_idle_prompt(self) -> str | None:
        """One-shot LLM line for ``user_idle.instructions`` — same shape as the greeting generator."""
        cfg = self.user_idle
        instructions = (cfg.instructions or "").strip() if cfg else ""
        if not instructions:
            return None
        parts = [p for p in (await self._agent_system_prompt(), DEFAULT_USER_IDLE_SYSTEM_PROMPT, instructions) if p]
        idle_prompt = with_reply_language("\n\n".join(parts), self.effective_reply_language())
        if self._idle_agent is None:
            self._idle_agent = Agent(
                name="voice_user_idle",
                model=cfg.model or self.model or self.agent.model,
                system_prompt=idle_prompt,
                max_tokens=96,
                tracing_provider=None,
            )
        recent = " / ".join(e.text for e in self._transcript[-4:] if e.text)[-600:]
        prompt = (
            f"Conversation so far: {recent}\n\nThe user has gone quiet. Say your line." if recent else "Say your line."
        )
        ambient_ctx = get_run_context()
        set_run_context(None)
        try:
            out = await self._idle_agent(prompt=prompt, system_prompt=idle_prompt).collect()
        finally:
            set_run_context(ambient_ctx)
        if out.status.code != "success" or out.output is None:
            logger.warning("user_idle_generation_failed", status=out.status.code, error=out.error)
            return None
        return out.output.collect_text().strip().strip('"').strip() or None

    def _claim_greeting(self, text: str) -> asyncio.Task[None]:
        """Stake the TTS chain for the opener and start synthesizing it.

        Deliberately synchronous, and deliberately the *last* step of the flow:
        everything a racing STT commit could observe — the words, the interrupt
        gate, the tail of the TTS chain — is in place before any await, so a
        transcript already sitting in the provider's queue cannot open turn one
        in the gap and leave the opener half-armed.

        Same shape as :meth:`_speak_filler`: the *speak* task holds
        ``_tts_tail`` so a first reply scheduled mid-greeting queues behind this
        audio instead of interleaving with it.
        """
        self._greeting_text = text
        self._greeting_speaking = True
        # Recorded up front rather than on completion (the filler's shape),
        # because the opener is the first thing on the call: a barge-in appends
        # its user entry the moment it lands, so an entry written after
        # synthesis would sort *after* the words it interrupted. Truncation on
        # barge-in rewrites this entry — see :meth:`_truncate_greeting`.
        self._greeting_entry = TranscriptEntry(role="assistant", text=text)
        self._transcript.append(self._greeting_entry)
        logger.info(
            "greeting_speak",
            text_preview=text[:120],
            interruptible=self.greeting.interruptible,
            generated=not (self.greeting.text or "").strip(),
        )
        speak_task = asyncio.create_task(self._speak_greeting_task(text))
        self._tts_tail = speak_task
        self._greeting_speak_task = speak_task
        if self.greeting.interruptible:
            # ``_tts_tasks`` is the pool ``interrupt()`` cancels, so an
            # interruptible opener is cut like any other speech. A
            # non-interruptible one deliberately stays out of it: that also keeps
            # it out of reach of the *other* thing that drains that pool — a
            # first turn tearing down on an error while we are mid-sentence.
            # ``close()`` still reaches it by cancelling the flow task.
            self._tts_tasks.add(speak_task)
            speak_task.add_done_callback(lambda t: self._tts_tasks.discard(t))
        return speak_task

    async def _await_greeting_speech(self, speak_task: asyncio.Task[None]) -> None:
        try:
            await speak_task
        except asyncio.CancelledError:
            speak_task.cancel()
            raise

    async def _speak_greeting_task(self, text: str) -> None:
        # Delta first so clients open a reply bubble as the audio starts; the
        # interruption rewrite targets that bubble.
        await self._emit(AgentTextDelta(text=text))
        try:
            await self._speak(text, greeting=True)
        except asyncio.CancelledError:
            # Interruptible opener, cut off mid-sentence. ``interrupt()`` has
            # already mapped the played bytes to the heard prefix and rewritten
            # the transcript entry (``_truncate_greeting``); all that is left is
            # sealing the client's open bubble so it does not hang.
            await self._emit(AgentTextDone(text=self._last_interruption_heard_text or ""))
            raise
        finally:
            self._greeting_speaking = False
        # Normal end-of-speech event rather than a greeting-specific one: clients
        # seal the bubble on it, and the telephony bridge flushes its sub-20ms
        # downlink tail on it (``flush_events`` in server/telephony.py).
        await self._emit(AgentTextDone(text=text))

    def _truncate_greeting(self) -> None:
        """Align the opener's transcript entry with what the caller heard.

        Called from ``interrupt()`` while the played axis still means something —
        the next statement clears the client's buffer, discarding whatever the
        opener had queued. Covers both barge-in shapes: cut mid-synthesis, and
        cut after ``_speak`` returned but while audio was still playing (the
        common one, since TTS outruns playback).

        Uses ``playback.played_bytes`` directly rather than a turn baseline: the
        opener is by construction the session's first audio, so the played axis
        and its segment record share an origin.
        """
        record = self._greeting_record
        self._greeting_record = None
        if record is None or self._greeting_entry is None:
            return
        full = str(record[0])
        heard = map_played_bytes_to_text([(full, int(record[1]))], self.playback.played_bytes)
        if heard == full:
            return
        index = next(
            (i for i, e in enumerate(self._transcript) if e is self._greeting_entry),
            None,
        )
        if index is None:
            return
        logger.info(
            "greeting_interruption_truncation",
            heard_chars=len(heard),
            greeting_chars=len(full),
            **_trace_debug_fields(),
        )
        # Only when the opener is still the newest thing said does
        # ``SessionInterrupted`` describe *it* — that is what makes the client
        # rewrite (or drop) the opener's bubble. Once a reply sits on top, that
        # turn's own truncation owns the field.
        was_newest = index == len(self._transcript) - 1
        if heard:
            self._greeting_entry = TranscriptEntry(
                role="assistant", text=heard, timestamp=self._greeting_entry.timestamp
            )
            self._transcript[index] = self._greeting_entry
        else:
            self._transcript.pop(index)
            self._greeting_entry = None
        if was_newest:
            self._last_interruption_heard_text = heard

    async def _await_greeting_drain(self) -> None:
        """Hold a reply's audio until a non-interruptible opener has played out.

        Emission order is playback order, so handing the reply to the transport
        early does not make it arrive sooner — it only stacks it into the same
        client buffer as the opener, at which point barge-in can no longer
        clear one without the other. Waiting keeps
        :meth:`_greeting_holds_interrupt`'s window exact.

        Bounded by the audio still outstanding: a playback tracker that stalls
        (missing acks, a transport that never drains) costs the reply a beat,
        never the call.
        """
        if self.greeting is None or self.greeting.interruptible:
            return
        pending = self._greeting_pending_bytes()
        if pending <= 0:
            return
        bytes_per_second = max(1, self.audio_output.sample_rate * 2)
        deadline = time.monotonic() + pending / bytes_per_second + 1.0
        while self._greeting_pending_bytes() > 0 and not self._cancel_turn.is_set():
            if time.monotonic() >= deadline:
                logger.info(
                    "greeting_drain_wait_timeout",
                    pending_bytes=self._greeting_pending_bytes(),
                    **_trace_debug_fields(),
                )
                return
            await asyncio.sleep(0.02)

    def _greeting_heard_text(self) -> str:
        """The opener as the caller received it, or ``""`` if they never did.

        Tracks the transcript entry rather than ``_greeting_text`` because
        :meth:`_truncate_greeting` rewrites that entry to the heard prefix on a
        barge-in, and drops it entirely when nothing was played.
        """
        if self._greeting_entry is None:
            return ""
        return self._greeting_entry.text

    def _greeting_pending_bytes(self) -> int:
        """Opener audio the caller has not reached yet, on the played axis.

        A deferred barge-in can start turn one while the greeting is still
        draining, and the turn's played baseline is taken *now* — so those bytes
        would otherwise be credited to the reply by interruption truncation,
        making it look like the caller heard words they had not reached.
        """
        record = self._greeting_record
        if record is None:
            return 0
        return max(0, int(record[1]) - self.playback.played_bytes)

    async def _agent_system_prompt(self) -> str | None:
        """The agent's own resolved system prompt, or ``None``.

        Reaches for ``Agent._resolve_system_prompt`` because that is the only
        thing that assembles all three spellings (string, sync/async callable,
        appended skills). Resolved from the session rather than the server's
        session builder because the ``Agent`` there is process-wide and shared
        across connections — a per-call greeting must not mutate it.
        """
        try:
            resolved = await self.agent._resolve_system_prompt()
            if isinstance(resolved, dict):
                # Named sections: as plain text, the way a subagent gets them. Callers join it
                # with their own lines, or pass it as a turn's ``system_prompt`` override.
                resolved = _render_sections(resolved)
        except Exception as e:
            # The turn that follows fails on the same prompt; the opener or idle line goes without it.
            logger.warning("greeting_system_prompt_unavailable", error=str(e), error_type=type(e).__name__)
            return None
        return system_prompt_text(resolved)

    def prompt_for_turn(self, resolved: str | SystemPrompt | None) -> SystemPrompt:
        """This turn's prompt: the agent's static prefix, then per-turn facts.

        Called from ``Agent.handler`` once the turn's run context exists, so a
        callable system prompt still sees the session. The already-greeted note
        is turn one only. The reply-language line is every turn and comes last.
        Both live in the dynamic suffix, so turn two's static prefix matches
        turn one.
        """
        from .prompt import compose_voice_system_prompt

        note = None
        heard = self._greeting_heard_text()
        if heard and self._last_run_context is None:
            note = _already_greeted_note(heard)
        now = getattr(self, "_turn_prompt_now", None) or datetime.now(UTC)
        return compose_voice_system_prompt(
            resolved,
            voice_note=audio_tags_note(self._audio_tag_policy.tags) if self._performs_audio_tags() else None,
            call_context=self.call_context,
            call_context_keys=self.prompt_call_context_keys,
            now=now,
            greeting_note=note,
            continuation_note=self._continuation_note or None,
            reply_language=reply_language_instruction(self.effective_reply_language()),
        )

    async def _generate_greeting(self) -> str | None:
        """One-shot LLM completion for an ``instructions`` opener.

        Its own root run (like :meth:`_generate_filler`) so it never nests into
        a turn's trace, and carrying the agent's own system prompt so the line
        knows who it is calling as.

        Unlike the filler, this runs *before* any turn — on the very context
        :meth:`_seed_call_context` planted for turn one. ``Runnable.__call__``
        reuses a context whose trace is empty, so without clearing it first the
        generator would claim that context as its own run: turn one would then
        fork a child, and the call identity it was supposed to start with would
        have to survive a round-trip through the tracing provider.
        """
        instructions = (self.greeting.instructions or "").strip()
        if not instructions:
            return None
        parts = [p for p in (await self._agent_system_prompt(), DEFAULT_GREETING_SYSTEM_PROMPT, instructions) if p]
        # No user utterance yet, so the unset "match the latest message" policy
        # does not apply. A configured language still pins the opener.
        reply_tag = self.effective_reply_language()
        if reply_tag:
            parts.append(reply_language_instruction(reply_tag))
        # Kept on the session (like ``_filler_agent``) so the assembled prompt is
        # readable after the fact — it is the whole configuration surface of a
        # generated opener, and it runs exactly once per call.
        self._greeting_agent = Agent(
            name="voice_greeting",
            model=self.greeting.model or self.model or self.agent.model,
            system_prompt="\n\n".join(parts),
            max_tokens=128,
            tracing_provider=None,
        )
        seeded_ctx = get_run_context()
        set_run_context(None)
        try:
            out = await self._greeting_agent(prompt="Say your opening line.").collect()
        finally:
            set_run_context(seeded_ctx)
        if out.status.code != "success" or out.output is None:
            logger.warning("greeting_generation_failed", status=out.status.code, error=out.error)
            return None
        return out.output.collect_text().strip().strip('"').strip() or None

    # -- Internal: TTS ------------------------------------------------------

    @staticmethod
    async def _await_tts_predecessor(prev: asyncio.Task | None) -> None:
        if prev is None:
            return
        try:
            # A cancelled predecessor must not kill its successor; cancelling
            # this task must still propagate, including simultaneous cancellation.
            await asyncio.shield(prev)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() or not prev.cancelled():
                raise
        except Exception as e:  # noqa: BLE001 - a failed predecessor must not cancel later speech
            logger.debug("tts_predecessor_failed", error=str(e))

    def _schedule_tts(self, text: str) -> None:
        """Queue ``text`` for serial synthesis without blocking the agent event loop.

        If we ``await`` synthesis inside ``async for event in agen``, the LLM cannot
        yield its final ``OutputEvent`` until TTS finishes — trace ``OUTPUT`` lines and
        nested span teardown are then delayed until interrupt or turn end.

        While a speculative turn is unconfirmed and ``preemptive_tts`` is off
        (the LiveKit default), the text is remembered and synthesized on
        confirmation. The scheduled-text cursor still advances so the flush
        logic does not send the same span twice.
        """
        if not text or self._hangup_committed:
            return
        if self._speculative_unconfirmed() and not self.speculative_generation.preemptive_tts:
            # Capture the preceding tail before the cursor moves, so synthesis
            # on confirmation sees the same markdown context it would have.
            self._speculative_tts_stash.append((text, self._turn_tts_scheduled_text[-2:]))
            self._turn_tts_scheduled_text += text
            return
        self._schedule_tts_now(text)

    def _hesitate(self, clean: str, *, previous_text: str = "") -> Hesitated | None:
        """``clean`` with a hesitation sound, when it opens a model step and gets one.

        Called on the TTS chain, so openings are considered in the order they
        are spoken, and text held back for an unconfirmed speculative turn is
        not considered until it is confirmed. A segment that is only an
        acknowledgement ("Perfecto.") leaves the step's opening to the next one.
        """
        if self._hesitator is None or not self._turn_hesitation_due:
            return None
        language = self.effective_reply_language()
        mid_sentence = previous_text.rstrip()[-1:] in (",", ";", ":", "—", "–")
        hesitated, reason = self._hesitator.consider(clean, language, mid_sentence=mid_sentence)
        self._turn_hesitation_due = reason == "acknowledgement"
        if hesitated is not None:
            self._turn_hesitations += 1
            # INFO on purpose: the sound is heard on the call and is in no transcript.
            logger.info(
                "tts_hesitation",
                opener=hesitated.opener.strip(),
                text_preview=clean.strip()[:60],
                **_trace_debug_fields(),
            )
        elif reason != "no_openers":
            logger.debug("tts_hesitation_skipped", reason=reason, text_preview=clean.strip()[:60])
        elif language not in self._hesitation_unavailable:
            # INFO, once per language: the knob is on and these replies never hesitate.
            self._hesitation_unavailable.add(language)
            logger.info("tts_hesitation_unavailable", language=language, reason="no openers for the reply language")
        return hesitated

    def _performs_audio_tags(self) -> bool:
        """This call's voice turns ``[laughs]`` into a laugh, and ``audio_tags`` is set."""
        return self._audio_tag_policy is not None and self.tts.performs_audio_tags(self.audio_output)

    def _voiced(self, text: str, *, reply: bool = False) -> str:
        """``text`` as the voice is given it. Everything else keeps ``text``.

        ``reply`` is the model's reply of a turn, where audio tags are limited
        and counted. Any other line (a greeting, a filler) is its author's.
        """
        if self._audio_tag_policy is not None:
            text, kept = self._audio_tag_policy.voiced(text, performed=self._performs_audio_tags(), limited=reply)
            if reply and kept:
                self._turn_audio_tags += kept
                # INFO on purpose: the sound is heard on the call, and how often is what to tune.
                logger.info("tts_audio_tag", count=kept, text_preview=text.strip()[:60], **_trace_debug_fields())
        if self._pronouncer is not None:
            text = self._pronouncer.apply(text, self._pronunciation_language())
        if reply and self.digit_readback_lengths and any(ch.isdigit() for ch in text):
            language = self._pronunciation_language()
            if self.reply_language == "follow" and not self._spoken_language_set:
                language = digit_language_hint(text) or self._turn_digit_language or language
            text = read_digits(text, self.digit_readback_lengths, language)
        return text

    def _heard_segments(self) -> list[tuple[str, int]]:
        """This turn's ``(text, bytes)`` records, for mapping played bytes to heard text.

        A hesitation sound is in a record's audio and not in its text. Mapped
        as it is, a cut early in the reply would credit the caller with words
        the playhead had not reached. The sound's share of the audio becomes
        a text-less segment where it was spoken, the way a filler's audio is.
        The share is by characters, like the rest of the mapping, with the
        sound's counted ``SOUND_AUDIO_WEIGHT`` times.
        """
        segments: list[tuple[str, int]] = []
        for record in self._turn_tts_segment_records:
            text, num_bytes = str(record[0]), int(record[1])
            added = self._turn_tts_added.get(id(record))
            if added is None or num_bytes <= 0:
                segments.append((text, num_bytes))
                continue
            offset, chars = added
            if not text[:offset].strip():
                # Leading whitespace stays with the words that follow it.
                offset = 0
            chars *= SOUND_AUDIO_WEIGHT
            spoken_chars = len(text) + chars
            before = num_bytes * offset // spoken_chars
            sound = num_bytes * chars // spoken_chars
            if offset:
                segments.append((text[:offset], before))
            segments.append(("", sound))
            segments.append((text[offset:], num_bytes - before - sound))
        return segments

    def _schedule_tts_now(self, text: str, *, advance_cursor: bool = True, previous_text: str | None = None) -> None:
        if not text:
            return
        if previous_text is None:
            previous_text = self._turn_tts_scheduled_text[-2:]
        if advance_cursor:
            self._turn_tts_scheduled_text += text
        prev = self._tts_tail

        async def chain() -> None:
            await self._await_tts_predecessor(prev)
            await self._await_greeting_drain()
            if self._cancel_turn.is_set():
                return
            clean = _strip_markdown(text, previous_text=previous_text)
            if not clean.strip():
                return
            hesitated = self._hesitate(clean, previous_text=previous_text)
            # Resolve the context after the preceding boundary: an enabled beat
            # may have finished it. Otherwise reuse it to keep prosody continuous.
            if self._turn_tts_stream is None and self._turn_tts_pump is None and not self._cancel_turn.is_set():
                stream = self.tts.open_stream()
                if stream is not None:
                    self._turn_tts_stream = stream
                    record: list = ["", 0]
                    self._turn_stream_record = record
                    self._turn_tts_segment_records.append(record)
                    if self._turn_tts_started_at is None:
                        self._turn_tts_started_at = time.monotonic()
                    self._turn_tts_pump = asyncio.create_task(self._pump_tts_stream(stream, record))
            stream = self._turn_tts_stream
            record = self._turn_stream_record
            if stream is not None:
                if record is None:
                    record = ["", 0]
                    self._turn_stream_record = record
                    self._turn_tts_segment_records.append(record)
                self._turn_tts_segments += 1
                if record is not None:
                    if hesitated is not None:
                        self._turn_tts_added[id(record)] = (len(record[0]) + hesitated.offset, len(hesitated.opener))
                    record[0] += clean
                voiced = self._voiced(clean if hesitated is None else hesitated.spoken, reply=True)
                if not voiced.strip():
                    # Only a mark this voice does not perform: nothing to say.
                    return
                try:
                    await stream.feed(voiced)
                except Exception as e:
                    logger.error("tts_feed_error", error=str(e), text_preview=clean[:80], exc_info=True)
                    await self._emit(SessionError(message=f"TTS failed: {e}"))
                return
            await self._speak(text, previous_text=previous_text, hesitated=hesitated, reply=True)

        t = asyncio.create_task(chain())
        self._tts_tasks.add(t)
        t.add_done_callback(lambda _t: self._tts_tasks.discard(_t))
        self._tts_tail = t

    def _schedule_tool_boundary(self) -> None:
        """Flush speech before a tool; optionally finish its context for a measured beat.

        The barrier is queued behind existing feeds and ahead of post-tool speech.
        It starts while the tool runs, so slow tools consume the beat naturally.
        """
        scheduled = len(self._turn_tts_scheduled_text)
        if scheduled <= self._turn_tts_boundary_chars or not self._turn_tts_scheduled_text.strip():
            return
        self._turn_tts_boundary_chars = scheduled
        prev = self._tts_tail

        async def boundary() -> None:
            await self._await_tts_predecessor(prev)
            if self._cancel_turn.is_set():
                return
            # Whatever is spoken next is the opening of the step after the tool.
            self._turn_hesitation_due = True
            stream = self._turn_tts_stream
            beat = self.tool_beat_secs or 0.0
            if stream is not None:
                # Reuse only after the provider has delivered all pre-tool PCM.
                # This creates an immutable heard-text record for each iteration.
                # Providers without a segment drain finish their context instead.
                try:
                    if beat > 0 or not await stream.flush() or not await stream.drain():
                        await self._finish_tts_stream()
                    elif self._turn_tts_stream is stream:
                        self._turn_stream_record = None
                except Exception as e:  # noqa: BLE001 - isolate provider errors and abort its context
                    logger.error("tts_boundary_failed", error=str(e))
                    await self._emit(SessionError(message=f"TTS failed: {e}"))
                    if self._turn_tts_stream is stream:
                        await self._abort_tts_stream()
            if self._cancel_turn.is_set():
                return
            await self._await_tool_beat()

        task = asyncio.create_task(boundary())
        self._tts_tasks.add(task)
        task.add_done_callback(lambda done: self._tts_tasks.discard(done))
        self._tts_tail = task

    async def _await_tool_beat(self) -> None:
        """Wait until ``tool_beat_secs`` after the turn's audio so far has played.

        A beat is the pause before the next step's speech. A turn that ends the call
        (hangs up, transfers) has no next step, and the teardown waits on the turn's
        TTS tasks as on its goodbye: the beat ends as soon as the turn ends the call,
        already waiting or not. If the caller takes that back, the turn gets the rest
        of it (:meth:`_take_back_call_ending`).
        """
        beat = self.tool_beat_secs or 0.0
        if beat <= 0 or not self._turn_audio_bytes or await self._beat_cut(0.0):
            return
        quiet_since = self._turn_audio_playing_until
        wait_play = quiet_since - time.monotonic()
        if wait_play > 0 and await self._beat_cut(wait_play):
            return
        while self.playback.is_playing:
            quiet_since = max(quiet_since, time.monotonic())
            if await self._beat_cut(self.EVENT_TURN_POLL_SECS):
                return
        remaining = quiet_since + beat - time.monotonic()
        if remaining > 0:
            await self._beat_cut(remaining)

    async def _beat_cut(self, secs: float) -> bool:
        """Wait ``secs`` of a tool beat, or less if the turn ends the call first. Returns whether it did.

        A call ending taken back by the time this wakes does not cut it: the wait goes on to ``secs`` on the
        turn's new event. One that stands is noted, so that taking it back later still gives the turn its beat.
        """
        until = time.monotonic() + secs
        while True:
            ending = self._turn_call_ending
            if ending.is_set():
                woken = True
            elif secs <= 0:
                return False
            else:
                woken = await self._set_within(ending, until - time.monotonic())
            if not woken:
                return False
            if self._turn_call_ending is ending:
                self._turn_beat_cut = (ending, self._current_turn_task)
                return True

    @staticmethod
    async def _set_within(event: asyncio.Event, secs: float) -> bool:
        """Sleep ``secs``, or less if ``event`` is set first. Returns whether it was."""
        if event.is_set():
            return True
        # ``asyncio.sleep`` still times the wait: the beat's clock is the session's.
        slept = asyncio.ensure_future(asyncio.sleep(secs))
        woken = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait((slept, woken), return_when=asyncio.FIRST_COMPLETED)
        finally:
            slept.cancel()
            woken.cancel()
        return event.is_set()

    def _schedule_filler_beat(self, spoken: asyncio.Task) -> None:
        """Hold the reply for ``tool_beat_secs`` after a wait phrase said for a tool call.

        The model's own words before a tool get the beat in
        :meth:`_schedule_tool_boundary`; a filler is spoken only when the model
        said nothing, so without this the result follows the phrase with no
        pause at all. Queued behind the phrase and ahead of the reply; the tool
        runs through it, so one slower than the phrase plus the beat waits for
        nothing. A phrase that covered thinking alone (no tool called by the
        time it ended) gets none.
        """

        async def beat() -> None:
            await self._await_tts_predecessor(spoken)
            if spoken.cancelled() or self._cancel_turn.is_set() or self._hangup_filler_blocked:
                return
            if self._turn_tool_seen_at is None:
                return
            await self._await_tool_beat()

        task = asyncio.create_task(beat())
        self._tts_tasks.add(task)
        task.add_done_callback(lambda done: self._tts_tasks.discard(done))
        self._tts_tail = task

    # -- Mic level ------------------------------------------------------------

    def _wants_mic_activity(self) -> bool:
        return self._caller_pace is not None or self._backchanneler is not None

    def _start_mic_activity(self) -> None:
        """Time the caller's talking from the mic level, for the behaviours that read it."""
        if not self._wants_mic_activity():
            return
        if self.audio_input.encoding != "pcm_s16le":
            # No level to read. Adaptive tempo still hears the upset words.
            logger.warning(
                "mic_activity_unavailable",
                reason="mic audio is not pcm_s16le",
                encoding=self.audio_input.encoding,
                **_trace_debug_fields(),
            )
            return
        self._mic_activity = MicActivity(self.audio_input.sample_rate)

    def _note_caller_utterance(self, text: str, *, grown: bool = False) -> None:
        """The caller said ``text`` and it gets a reply. ``grown``: it is the last utterance, longer."""
        self._note_caller_pace(text)
        self._learn_call_terms(text)
        if self._mic_activity is not None:
            self._utterance_speech_mark = self._mic_activity.speech_secs
        chan = self._backchanneler
        if chan is not None:
            self._turn_backchannels = (self._turn_backchannels if grown else 0) + chan.spoken_this_turn
            chan.agent_replied()

    # -- Listening sounds -----------------------------------------------------

    BACKCHANNEL_POLL_SECS = 0.05

    def _start_backchannel(self) -> asyncio.Task[None] | None:
        """Start watching for the caller's pauses, when listening sounds are on and possible."""
        if self._backchanneler is None:
            return None
        reason = None
        if self._mic_activity is None:
            reason = "mic audio is not pcm_s16le"
        elif self.audio_output.encoding != "pcm_s16le":
            reason = "agent audio is not pcm_s16le"
        if reason is not None:
            logger.warning("backchannel_unavailable", reason=reason, **_trace_debug_fields())
            return None
        self._backchannel_task = asyncio.create_task(self._backchannel_watch())
        return self._backchannel_task

    async def _backchannel_watch(self) -> None:
        try:
            # Ahead of the first pause: a clip asked for when it is needed arrives after it.
            self._backchannel_clips_for(self._backchannel_language())
            while not self._closed:
                await asyncio.sleep(self.BACKCHANNEL_POLL_SECS)
                try:
                    await self._maybe_backchannel()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("backchannel_error", exc_info=True, **_trace_debug_fields())
        except asyncio.CancelledError:
            pass
        finally:
            for task in self._backchannel_clip_tasks.values():
                task.cancel()

    def _backchannel_language(self) -> str:
        return language_key(self._pace_language()) or "*"

    def _backchannel_clips_for(self, key: str) -> dict[str, bytes]:
        """The clips of a language, starting their synthesis the first time it is asked for."""
        if key not in self._backchannel_clip_tasks:
            assert self._backchanneler is not None
            phrases = self._backchanneler.phrases(None if key == "*" else key)
            self._backchannel_clips[key] = {}
            self._backchannel_clip_tasks[key] = asyncio.create_task(self._prepare_backchannel_clips(key, phrases))
        return self._backchannel_clips[key]

    def _agent_voice_busy(self) -> bool:
        """The agent is speaking, or about to: a reply, the greeting, an idle prompt, a filler."""
        if self._is_speaking or self._greeting_speaking or self._idle_prompt_speaking or self._tts_tasks:
            return True
        if self._current_turn_task is not None and not self._current_turn_task.done():
            return True
        return self._greeting_task is not None and not self._greeting_task.done()

    async def _prepare_backchannel_clips(self, key: str, phrases: tuple[str, ...]) -> None:
        """Synthesize each sound once, in the agent's voice, while the agent is not speaking."""
        assert self.backchannel is not None
        clips = self._backchannel_clips[key]
        rate = self.audio_output.sample_rate
        for phrase in phrases:
            for _attempt in range(2):
                while self._agent_voice_busy():
                    await asyncio.sleep(0.1)
                serial = self._interrupt_serial
                try:
                    pcm = b"".join([chunk async for chunk in self.tts.synthesize(phrase)])
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning("backchannel_clip_failed", phrase=phrase, error=str(e), **_trace_debug_fields())
                    break
                if serial != self._interrupt_serial:
                    continue  # an interruption may have cut the take short: once more
                clip = prepare_clip(pcm, rate, volume=self.backchannel.volume)
                if clip is None:
                    # INFO on purpose: a sound the voice cannot say briefly is never heard, and nothing else tells.
                    logger.info(
                        "backchannel_clip_rejected",
                        phrase=phrase,
                        secs=round(len(pcm) / 2 / rate, 2),
                        **_trace_debug_fields(),
                    )
                else:
                    clips[phrase] = clip
                break
        logger.debug("backchannel_clips_ready", language=key, phrases=list(clips), **_trace_debug_fields())

    def _backchannel_pending_bytes(self) -> int:
        """Audio of a listening sound the caller has not reached yet, on the played axis."""
        left = self._backchannel_ends_at - time.monotonic()
        if left <= 0:
            return 0
        return int(left * self.audio_output.sample_rate) * 2

    def _backchannel_reason(self, utterance_secs: float) -> str | None:
        """What says the caller, who has just paused, is not done. ``None`` when nothing does."""
        held = self._held_user_text
        partial = self._latest_partial_text if self._last_partial_at > self._last_commit_at else ""
        text = (partial or held or "").strip()
        if not text:
            return None
        if self._entity_kind is not None or entity_capture_with_held(held, text, partial=bool(partial)):
            return "entity"
        if held is not None:
            return "held"
        if _ends_unfinished(text):
            return "unfinished"
        chan = self._backchanneler
        assert chan is not None
        if chan.long_speech_secs is None or utterance_secs < chan.long_speech_secs:
            return None
        # A sentence that reads as finished is where the agent is about to answer. Three dots are a trail-off.
        if text.endswith(_SENTENCE_CLOSED) and not text.endswith("..."):
            return None
        return "long"

    async def _maybe_backchannel(self) -> None:
        chan, mic = self._backchanneler, self._mic_activity
        if self._handover_status is not None or chan is None or mic is None:
            return
        quiet = mic.quiet_secs()
        if not chan.pause_due(quiet):
            return
        # The agent has the line, or is about to take it.
        if self._closed or self._hangup_open or self._agent_voice_busy() or self.playback.is_playing:
            return
        if self._speculative_attempt is not None or self._commits_in_flight > 0 or self._greeting_pending_bytes() > 0:
            return
        total = mic.speech_secs
        utterance_secs = total - self._utterance_speech_mark
        clips = self._backchannel_clips_for(self._backchannel_language())
        phrase, why = chan.decide(
            now=time.monotonic(),
            pause=total,
            quiet_secs=quiet,
            speech_secs=total - max(self._utterance_speech_mark, self._backchannel_speech_mark),
            utterance_secs=utterance_secs,
            reason=self._backchannel_reason(utterance_secs),
            choices=list(clips),
        )
        if phrase is None:
            return
        clip = clips[phrase]
        self._backchannel_speech_mark = total
        if self._record_audio:
            self._output_audio_chunks.append(clip)
        if self._recorder is not None:
            self._recorder.add_agent(clip)
        # Before the audio is out: nothing may read these bytes as the assistant speaking.
        self._backchannel_only = True
        self._backchannel_ends_at = time.monotonic() + len(clip) / 2 / self.audio_output.sample_rate
        await self._emit(AudioOutput(data=clip))
        self.playback.on_audio_emitted(len(clip))
        await self._emit(BackchannelSpoken(text=phrase, reason=why))
        # INFO on purpose: the agent made a sound that no transcript holds.
        logger.info(
            "backchannel_spoken",
            text=phrase,
            reason=why,
            quiet_secs=round(quiet or 0.0, 2),
            utterance_secs=round(utterance_secs, 2),
            **_trace_debug_fields(),
        )

    # -- Adaptive tempo -------------------------------------------------------

    def _pace_language(self) -> str | None:
        """The language the caller's pace is read in: the reply's, else the transcriber's."""
        return self.effective_reply_language() or self.audio_input.language

    def _speech_since_pace_mark(self) -> float | None:
        """Seconds the caller has talked since their last utterance was heard. ``None`` without a meter."""
        if self._mic_activity is None:
            return None
        return max(0.0, self._mic_activity.speech_secs - self._utterance_speech_mark)

    def _note_caller_pace(self, text: str) -> None:
        """The caller said ``text`` and it gets a reply: read their pace and mood from it."""
        pace = self._caller_pace
        if pace is None:
            return
        pace.heard(text, self._speech_since_pace_mark(), self._pace_language())

    def _set_turn_tempo(self, user_text: str, *, speculative: bool) -> None:
        """Fix the factor on ``tts_tempo`` for the turn that is starting."""
        pace = self._caller_pace
        assert pace is not None
        language = self._pace_language()
        if speculative:
            # Its transcript is not confirmed yet, so it has not been heard: ask what it would say.
            factor = pace.preview(user_text, self._speech_since_pace_mark(), language)
            rate = pace.measure(user_text, self._speech_since_pace_mark())
        else:
            factor = pace.factor(language)
            rate = pace.last_measured
        self._turn_caller_rate = None if rate is None else round(rate, 2)
        if factor != self._tempo_factor:
            # INFO on purpose: the agent's speed changed and no transcript shows it.
            logger.info(
                "tts_tempo_adapted",
                factor=factor,
                previous=self._tempo_factor,
                caller_syllables_per_sec=self._turn_caller_rate,
                upset=pace.upset_left > 0 or (speculative and pace.is_upset(user_text, language)),
                **_trace_debug_fields(),
            )
            self._tempo_factor = factor

    def _turn_tempo_metric(self) -> float | None:
        if self._caller_pace is None or self._turn_is_event:
            return None
        return round(self._effective_tts_tempo() or 1.0, 3)

    def _effective_tts_tempo(self) -> float | None:
        """``tts_tempo``, slowed by what this turn's caller asks for."""
        if self._tempo_factor == 1.0:
            return self.tts_tempo
        return (self.tts_tempo if self.tts_tempo is not None else 1.0) * self._tempo_factor

    def _postprocess_tts(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        """Pause rhythm, pause trim, then tempo. Defaults return ``chunks`` unchanged.

        Rhythm runs first because it sorts silences by the length the provider
        gave them: after a cap, a sentence pause and a gap between two words
        can be the same length. Rhythm is told the cap, so it never lengthens
        a pause past it: the pause limiter measures silence another way and
        cannot be relied on to undo it.

        Byte accounting (playback, ``_turn_audio_bytes``, the segment record,
        the call recorder) runs on whatever this yields, which is the PCM the
        caller can actually hear. Only PCM16 session audio is processed.
        Anything else is returned unchanged and warned about once.
        """
        if not self._tts_pace_enabled():
            return chunks
        encoding = (self.audio_output.encoding or "").strip().lower()
        if encoding not in ("", "pcm_s16le", "pcm16", "linear16"):
            if not self._tts_pace_encoding_warned:
                self._tts_pace_encoding_warned = True
                logger.warning(
                    "tts_pace_skipped",
                    encoding=self.audio_output.encoding,
                    reason="pause rhythm, pause trimming and tempo require pcm_s16le",
                )
            return chunks
        rate = self.audio_output.sample_rate
        tempo = self._effective_tts_tempo()
        rhythm = self.tts_rhythm
        if rhythm is not None:
            from .rhythm import LENGTHENED_MAX_SECS, shape_pauses

            longest = LENGTHENED_MAX_SECS
            if self.max_tts_pause_secs is not None:
                longest = min(longest, self.max_tts_pause_secs)
            chunks = shape_pauses(
                chunks,
                sample_rate=rate,
                join_gaps=rhythm.join_gaps,
                stretch_pauses=rhythm.stretch_pauses,
                promote_gaps=rhythm.promote_gaps,
                gap_min_secs=rhythm.gap_min_secs,
                gap_max_secs=rhythm.gap_max_secs,
                quiet_dbfs=rhythm.quiet_dbfs,
                max_pause_secs=longest,
                # Tempo plays what rhythm yields faster than real time, and
                # rhythm needs to know when the caller has heard it all.
                playback_rate=tempo if tempo is not None else 1.0,
                seed=rhythm.seed,
            )
        if self.max_tts_pause_secs is not None:
            from .pauses import limit_pauses

            chunks = limit_pauses(
                chunks,
                sample_rate=rate,
                max_pause_secs=self.max_tts_pause_secs,
                quiet_dbfs=self.tts_quiet_dbfs,
            )
        if tempo is not None and not math.isclose(tempo, 1.0, abs_tol=1e-6):
            from .tempo import change_tempo

            chunks = change_tempo(chunks, sample_rate=rate, tempo=tempo)
        return chunks

    def _tts_pace_enabled(self) -> bool:
        if self.max_tts_pause_secs is not None or self.tts_rhythm is not None:
            return True
        tempo = self._effective_tts_tempo()
        return tempo is not None and not math.isclose(tempo, 1.0, abs_tol=1e-6)

    def _note_turn_audio(self, num_bytes: int) -> None:
        self._turn_audio_bytes += num_bytes
        self._turn_audio_playing_until = max(time.monotonic(), self._turn_audio_playing_until) + (
            num_bytes / (self.audio_output.sample_rate * 2)
        )
        # Windows measured from "the assistant stopped" (backchannel, echo) start
        # when this audio is expected to finish, not at the caller's next event.
        self._last_assistant_active_at = max(self._last_assistant_active_at, self._turn_audio_playing_until)

    async def _await_tts_chain(self) -> None:
        """Wait for all segments scheduled with :meth:`_schedule_tts` for this turn.

        Streaming mode: after the last feed, close the context (``end``) and
        drain the pump until the provider signals the reply is fully
        synthesized.
        """
        await self._await_tts_predecessor(self._tts_tail)
        self._tts_tail = None
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        if self._cancel_turn.is_set():
            return
        await self._finish_tts_stream()

    async def _finish_tts_stream(self) -> None:
        """Drain owned resources; cancellation leaves them reachable for abort."""
        stream = self._turn_tts_stream
        pump = self._turn_tts_pump
        if stream is not None:
            try:
                await stream.end()
            except Exception as e:
                logger.debug("tts_stream_end_failed", error=str(e))
                if self._turn_tts_stream is stream and self._turn_tts_pump is pump:
                    await self._abort_tts_stream()
                return
        if pump is not None:
            try:
                await asyncio.wait_for(asyncio.shield(pump), timeout=30.0)
            except TimeoutError:
                logger.warning("tts_stream_drain_timeout")
                if self._turn_tts_stream is stream and self._turn_tts_pump is pump:
                    await self._abort_tts_stream()
                return
            except Exception as e:  # noqa: BLE001 - preserve teardown for any provider failure
                logger.debug("tts_stream_drain_failed", error=str(e))
                if self._turn_tts_stream is stream and self._turn_tts_pump is pump:
                    await self._abort_tts_stream()
                return
        # CancelledError propagates without dropping references. Teardown can
        # now abort the context and cancel its shielded pump, even at a boundary.
        if self._turn_tts_stream is stream:
            self._turn_tts_stream = None
        if self._turn_tts_pump is pump:
            self._turn_tts_pump = None

    async def _pump_tts_stream(self, stream: TTSStream, record: list) -> None:
        """Drain one streaming TTS context; mirrors ``_speak``'s accounting."""
        chunk_count = 0
        total_bytes = 0
        records = [record]
        try:
            async for chunk in self._postprocess_tts(stream.audio()):
                if self._cancel_turn.is_set():
                    # INFO on purpose: explains truncated audio_bytes in metrics.
                    logger.info(
                        "turn_tts_stream_break",
                        chunks_sent=chunk_count,
                        audio_bytes=total_bytes,
                        cancel_turn_set=True,
                        **_trace_debug_fields(),
                    )
                    break
                chunk_count += 1
                total_bytes += len(chunk)
                current_record = self._turn_stream_record if self._turn_tts_stream is stream else None
                if current_record is not None and current_record is not record:
                    record = current_record
                    records.append(record)
                await self._deliver_pcm(chunk, record, turnless=False)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("tts_error", error=str(e), chunks_so_far=chunk_count, exc_info=True)
            await self._emit(SessionError(message=f"TTS failed: {e}"))
        else:
            # INFO on purpose: chars-in vs bytes-out is the only signal that
            # catches a TTS provider returning truncated audio.
            logger.info(
                "turn_tts_stream_end",
                text_chars=sum(len(r[0]) + self._turn_tts_added.get(id(r), (0, 0))[1] for r in records),
                text_preview="".join(r[0] for r in records)[:120],
                audio_chunks=chunk_count,
                audio_bytes=total_bytes,
                cancel_turn_set=self._cancel_turn.is_set(),
                **_trace_debug_fields(),
            )
        finally:
            self._turn_tts_ended_at = time.monotonic()

    async def _abort_tts_stream(self) -> None:
        """Barge-in / teardown: stop the streaming context and its pump task."""
        stream = self._turn_tts_stream
        pump = self._turn_tts_pump
        self._turn_tts_stream = None
        self._turn_tts_pump = None
        if stream is not None:
            try:
                await stream.abort()
            except Exception as e:
                logger.debug("tts_stream_abort_failed", error=str(e))
        if pump is not None and not pump.done():
            pump.cancel()
            with contextlib.suppress(Exception):
                await reap(pump)

    async def _speak(
        self,
        text: str,
        *,
        filler: bool = False,
        greeting: bool = False,
        idle: bool = False,
        previous_text: str = "",
        hesitated: Hesitated | None = None,
        reply: bool = False,
        resumed: bool = False,
    ) -> None:
        """Synthesize ``text`` and emit its audio.

        ``greeting`` / ``idle`` mark speech that belongs to no turn (the opener,
        a user-idle prompt): it is kept out of the turn's segment list and
        timings, ignores the per-turn cancel flag (stopping it is
        ``interrupt()``'s job, by cancelling the task) and keeps its own
        ``[text, bytes]`` record for barge-in truncation.

        ``hesitated`` is ``text`` with a hesitation sound added: the voice is
        given that, and the record keeps ``text``. ``reply`` marks the model's
        reply of a turn (see :meth:`_voiced`). ``resumed`` marks the resumed
        tail of one: its record is also the tail's, for a barge-in over it.
        """
        text = _strip_markdown(text, previous_text=previous_text)
        turnless = greeting or idle
        logger.debug(
            "turn_tts_synthesize_begin",
            text_chars=len(text),
            text_preview=text[:120],
            filler=filler,
            greeting=greeting,
            idle=idle,
            cancel_turn_set=self._cancel_turn.is_set(),
            **_trace_debug_fields(),
        )
        chunk_count = 0
        total_bytes = 0
        if not turnless:
            if self._turn_tts_started_at is None:
                self._turn_tts_started_at = time.monotonic()
            self._turn_tts_segments += 1
        # Filler segments record empty text: interruption truncation then counts
        # their played bytes without attributing words to the *reply*.
        segment_record: list = ["" if filler else text, 0]
        spoken = text
        if hesitated is not None:
            spoken = hesitated.spoken
            self._turn_tts_added[id(segment_record)] = (hesitated.offset, len(hesitated.opener))
        if greeting:
            # The opener belongs to no turn: it is not in any turn's segment
            # list (``_run_turn`` seeds a text-less stand-in for whatever is
            # still draining when it starts) and it must not move that turn's
            # TTS timings. Keep a direct handle so its byte count stays
            # readable after the first turn rebinds the record list.
            self._greeting_record = segment_record
        elif idle:
            self._idle_record = segment_record
        else:
            self._turn_tts_segment_records.append(segment_record)
            if resumed and self._resumed_tail is not None:
                self._resumed_tail.record = segment_record
        voiced = self._voiced(spoken, reply=reply)
        if not voiced.strip():
            return
        try:
            async for chunk in self._postprocess_tts(self.tts.synthesize(voiced)):
                # Turnless speech predates / sits outside every turn, so the
                # per-turn cancel flag says nothing about it: stopping it is
                # ``interrupt()``'s job, by cancelling this task.
                if self._cancel_turn.is_set() and not turnless:
                    # INFO on purpose: explains truncated audio_bytes in metrics.
                    logger.info(
                        "turn_tts_synthesize_break",
                        chunks_sent=chunk_count,
                        audio_bytes=total_bytes,
                        cancel_turn_set=True,
                        **_trace_debug_fields(),
                    )
                    break
                chunk_count += 1
                total_bytes += len(chunk)
                await self._deliver_pcm(chunk, segment_record, turnless=turnless)
        except Exception as e:
            logger.error(
                "tts_error",
                error=str(e),
                text_preview=text[:120],
                chunks_so_far=chunk_count,
                exc_info=True,
            )
            await self._emit(SessionError(message=f"TTS failed: {e}"))
        else:
            # INFO on purpose: chars-in vs bytes-out is the only signal that
            # catches a TTS provider returning truncated audio (is_final too
            # early) — at ~16kHz PCM expect very roughly >1.5KB per char.
            logger.info(
                "turn_tts_synthesize_end",
                text_chars=len(spoken),
                text_preview=text[:120],
                audio_chunks=chunk_count,
                audio_bytes=total_bytes,
                cancel_turn_set=self._cancel_turn.is_set(),
                **_trace_debug_fields(),
            )
        finally:
            if not turnless:
                self._turn_tts_ended_at = time.monotonic()

    # -- Internal: interruption truncation ------------------------------------

    async def _align_continue_memory(self, *, fragment_user_text: str) -> None:
        """Mirror CONTINUE_TURN transcript cleanup onto parent-chain memory.

        ``interrupt()`` truncation writes ``assistant:heard`` into
        ``_last_run_context`` memory. Transcript pops that entry before merging
        the user line; without the same cleanup here the next turn still
        "remembers" answering the fragment.

        The fragment *user* entry is popped too (not rewritten to the combined
        text): the merged turn passes the combined text as its prompt, which
        the agent appends to this memory — rewriting left the combined
        utterance in the LLM input twice.
        """
        if not fragment_user_text:
            return
        ctx = self._last_run_context
        if ctx is None:
            return
        root = ctx.root_span()
        if root is None or not isinstance(root.memory, list) or len(root.memory) < 1:
            return
        last = root.memory[-1]
        popped = False
        if getattr(last, "role", None) == "assistant":
            prev = root.memory[-2] if len(root.memory) >= 2 else None
            if prev is not None and getattr(prev, "role", None) == "user":
                if (prev.collect_text() or "") == fragment_user_text:
                    root.memory.pop()
                    popped = True
                    last = root.memory[-1] if root.memory else None
        if last is not None and getattr(last, "role", None) == "user":
            if (last.collect_text() or "") == fragment_user_text:
                root.memory.pop()
                popped = True
        # Shielded: the save finishes even when this task is cancelled meanwhile, and that cancellation goes on.
        try:
            await asyncio.shield(self._save_turn_trace(ctx, rewritten=popped))
        except Exception as e:
            logger.debug("continue_memory_resave_failed", error=str(e))

    def _apply_interruption_truncation(self, ctx: RunContext | None, *, replace_last: bool = False) -> bool:
        """Align transcript and agent memory with what the user actually *heard*.

        Returns whether the root span's reply was rewritten (see ``_save_turn_trace``).

        On barge-in the LLM has usually generated (and we may have synthesized)
        more text than was played. The model call's span keeps the full
        generation for observability, but:

        * the session transcript gets an assistant entry with the heard prefix
          (previously interrupted turns recorded no assistant text at all),
        * the assistant message in the run's memory — what the next turn
          resolves as conversation history — is replaced by the heard prefix,
          or dropped entirely if nothing was played. Without this the agent
          "remembers saying" things that were never spoken, and
        * the run's output becomes that heard reply too (empty when nothing was
          played). Both carry ``metadata["interrupted"] = True``.

        Two call sites: the cancelled turn's ``finally`` (mid-generation
        barge-in, appends the heard prefix) and ``interrupt()`` when the turn
        already completed but buffered audio was still playing
        (``replace_last=True`` — the full reply is already committed, so the
        transcript entry is rewritten in place).
        """
        heard_bytes = self._turn_heard_bytes
        if heard_bytes is None:
            heard_bytes = max(0, self.playback.played_bytes - self._turn_played_baseline)
        segments = self._heard_segments()
        heard_text = map_played_bytes_to_text(segments, heard_bytes)
        # "" means "nothing was heard"; None (never set) means "unknown".
        self._last_interruption_heard_text = heard_text
        # INFO on purpose: this rewrite decides what the transcript/memory keep
        # of an interrupted reply (heard_chars == 0 erases it entirely).
        logger.info(
            "turn_interruption_truncation",
            heard_bytes=heard_bytes,
            heard_chars=len(heard_text),
            generated_chars=len(self._turn_assistant_text),
            tts_segments=len(self._turn_tts_segment_records),
            replace_last=replace_last,
            **_trace_debug_fields(),
        )
        suffix = _unheard_suffix(self._turn_assistant_text, heard_text)
        self._unheard_tail = suffix
        self._unheard_tail_reply = None
        # ``_turn_finalized_ok`` is still this turn's value: True after
        # AgentTextDone, False when generation was cancelled first.
        self._unheard_tail_resumable = bool(suffix) and self._turn_finalized_ok

        if replace_last and self._transcript and self._transcript[-1].role == "assistant":
            if heard_text:
                self._transcript[-1] = TranscriptEntry(role="assistant", text=heard_text)
                self._cut_line = (self._transcript[-1], self._turn_assistant_text)
            else:
                self._transcript.pop()
        elif heard_text:
            self._transcript.append(TranscriptEntry(role="assistant", text=heard_text))
            self._cut_line = (self._transcript[-1], self._turn_assistant_text)

        if ctx is None:
            return False
        root = ctx.root_span()
        if root is None or not isinstance(root.memory, list) or not root.memory:
            return False
        start = min(max(0, self._turn_memory_baseline), len(root.memory))
        originals = list(root.memory[start:])
        output = root.output
        rewritten = _rewrite_reply_to_heard(
            root,
            heard_text,
            start=start,
            completed_replies=list(self._turn_completed_replies),
            iteration_prefix=self._turn_iteration_prefix,
            assistant_text=self._turn_assistant_text,
        )
        if self._unheard_tail_resumable:
            full = (self._turn_assistant_text or "").strip()
            self._unheard_tail_reply = _ReplyAsWritten(
                ctx=ctx,
                start=start,
                originals=originals,
                output=output,
                completed=list(self._turn_completed_replies),
                iteration_prefix=self._turn_iteration_prefix,
                assistant_text=self._turn_assistant_text,
                heard_before=full[: len(full) - len(suffix)],
                written=list(root.memory[start:]),
            )
        return rewritten

    @staticmethod
    async def _save_turn_trace(ctx: RunContext, *, rewritten: bool) -> None:
        """Persist ``ctx``'s trace, re-serializing the root span's memory and output after the session
        rewrote them (interruption truncation, CONTINUE cleanup).

        Serializing providers (jsonl, platform) store the dumps the span keeps alongside its
        messages and output, not the objects themselves.
        """
        if rewritten:
            root = ctx.root_span()
            if root is not None:
                if isinstance(root.memory, list):
                    root._memory_dump = await dump(root.memory)
                root._output_dump = await dump(root.output)
        await ctx._save_trace()

    # -- Internal: metrics ----------------------------------------------------

    def _build_turn_metrics(self, user_text: str, *, interrupted: bool) -> TurnMetrics:
        """Compute :class:`TurnMetrics` from the current turn's monotonic stamps."""

        def _ms(t0: float | None, t1: float | None) -> float | None:
            if t0 is None or t1 is None:
                return None
            return round((t1 - t0) * 1000, 1)

        eou = self._turn_eou_at or None
        eou_to_first_audio = _ms(eou, self._turn_first_audio_at)
        eou_to_first_token = _ms(eou, self._turn_first_token_at)
        # A speculative reply often has its first token before the confirming
        # commit. The eou clocks measure the wait *after* confirmation, so a
        # stage that already happened is 0, not a negative duration.
        if eou_to_first_audio is not None and eou_to_first_audio < 0:
            eou_to_first_audio = 0.0
        if eou_to_first_token is not None and eou_to_first_token < 0:
            eou_to_first_token = 0.0
        ctx = get_run_context()
        stt = self._turn_stt_latency
        return TurnMetrics(
            turn_index=self._turn_index,
            run_id=ctx.id if ctx is not None else None,
            user_text_chars=len(user_text),
            speech_end_to_transcript_ms=stt[0] if stt else None,
            speech_end_source=stt[1] if stt else None,  # type: ignore[arg-type]
            eou_to_llm_first_token_ms=eou_to_first_token,
            eou_to_tts_first_byte_ms=eou_to_first_audio,
            eou_to_first_audio_ms=eou_to_first_audio,
            llm_total_ms=_ms(self._turn_started_at, self._turn_llm_done_at),
            tts_total_ms=_ms(self._turn_tts_started_at, self._turn_tts_ended_at),
            turn_total_ms=_ms(self._turn_started_at, time.monotonic()) or 0.0,
            interrupted=interrupted,
            tts_segments=self._turn_tts_segments,
            audio_bytes=self._turn_audio_bytes,
            playback_acks_received=self.playback.ack_received,
            heard_bytes=self._turn_heard_bytes if interrupted else None,
            vad_endpointed=self._turn_vad_endpointed,
            predictive_endpoint=self._turn_predictive_endpoint,
            filler_spoken=self._turn_filler_count > 0,
            filler_count=self._turn_filler_count,
            hesitations=self._turn_hesitations,
            audio_tags=self._turn_audio_tags,
            backchannels=0 if self._turn_is_event else self._turn_backchannels,
            tts_tempo=self._turn_tempo_metric(),
            caller_syllables_per_sec=None if self._turn_is_event else self._turn_caller_rate,
            event=self._turn_is_event,
            speculative=self._turn_speculative,
            speculative_generations_started=self.speculative_generations_started,
            speculative_generations_discarded=self.speculative_generations_discarded,
        )

    def _attach_metrics_to_trace(self, metrics: TurnMetrics) -> None:
        """Best-effort: store turn metrics on the run's root span metadata."""
        ctx = get_run_context()
        if ctx is None:
            return
        try:
            root = ctx.root_span()
            if root is not None:
                root.metadata["voice_turn_metrics"] = metrics.model_dump()
        except Exception as e:
            logger.debug("turn_metrics_trace_attach_failed", error=str(e))

    # -- Internal: helpers --------------------------------------------------

    def _turn_run_id(self) -> str | None:
        """Id of the in-flight turn's run, or None if no run started.

        Only valid inside ``_run_turn``: the first ``__anext__`` on the agent
        generator swaps the new run's context in (top-level calls leave it set
        on exit), while ``_last_run_context`` still points at the *previous*
        turn until the turn's ``finally`` — so ``ambient is _last_run_context``
        means the generator never got far enough to start a run.

        The identity check alone is not enough: ``_seed_call_context`` plants
        an empty-trace context before turn one, so a turn that dies before the
        first ``__anext__`` would otherwise report the seed's id — a pointer to
        a run that never started and persisted nothing. An empty trace means no
        run recorded anything, whoever owns the context.
        """
        ctx = get_run_context()
        if ctx is None or ctx is self._last_run_context or not ctx._trace:
            return None
        return ctx.id

    async def _emit(self, event: VoiceSessionEvent | None) -> None:
        await self._event_queue.put(event)

    def _drop_queued_audio_output(self) -> int:
        """Remove pending :class:`AudioOutput` frames so interrupt is not delayed.

        TTS can enqueue megabytes of PCM before the consumer (WS send) catches
        up. Barge-in must surface ``SessionInterrupted`` immediately; unplayed
        queued audio is discarded the same way the client clears its buffer.
        Non-audio events stay in order.
        """
        kept: list[VoiceSessionEvent | None] = []
        dropped = 0
        while True:
            try:
                event = self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(event, AudioOutput):
                dropped += 1
                continue
            kept.append(event)
        for event in kept:
            self._event_queue.put_nowait(event)
        return dropped

    async def _cleanup(self) -> None:
        # A second cancellation can arrive while a pump or a turn is unwinding. Finish
        # closing the call in the same order even then, and propagate the cancellation.
        async with contextlib.AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self._finalize_recording)
            cleanup.push_async_callback(self.turn_detector.close)
            cleanup.push_async_callback(self.tts.close)
            cleanup.push_async_callback(self.stt.close)
            cleanup.push_async_callback(self._cancel_current_turn)
            cleanup.push_async_callback(self._abort_tts_stream)
            await self._stop_session_tasks()

    async def _stop_session_tasks(self) -> None:
        self._cancel_hold()
        self._held_user_text = None
        self._stop_event_watch()
        self._stop_end_call()
        store = self._session_store()
        if store is not None and (pending := store.pending_events()):
            # Kept for the conversation's next turn (a text turn continuing it),
            # unless no turn of this call ever ran to hang the store on.
            logger.warning(
                "voice_events_undelivered",
                count=len(pending),
                event_ids=[event.id for event in pending],
                keys=[event.key for event in pending if event.key],
                kept=store is not self._unbound_store,
            )
        self._scheduler.release(store)
        if store is not None:
            forget_idle_background_store(store)
        if self._llm_warmup_task is not None and not self._llm_warmup_task.done():
            self._llm_warmup_task.cancel()
        self._llm_warmup_task = None
        if self._deferred_turn_task is not None and not self._deferred_turn_task.done():
            self._deferred_turn_task.cancel()
        self._deferred_turn_task = None
        # The flow may be sleeping out ``delay_ms`` or waiting on a generation;
        # its speak task is cancelled with the rest of ``_tts_tasks`` below.
        if self._greeting_task is not None and not self._greeting_task.done():
            self._greeting_task.cancel()
        self._greeting_task = None
        if self._endpointer is not None:
            await self._endpointer.close()
            self._endpointer = None
        if self._predict_audio_load_task is not None and not self._predict_audio_load_task.done():
            self._predict_audio_load_task.cancel()
        self._predict_audio_load_task = None
        if self._eou_predictor is not None:
            await self._eou_predictor.close()
            self._eou_predictor = None
        for t in list(self._tts_tasks):
            if not t.done():
                t.cancel()
        if self._tts_tasks:
            await asyncio.gather(*self._tts_tasks, return_exceptions=True)
        self._tts_tasks.clear()
        self._tts_tail = None

    async def _cancel_current_turn(self) -> None:
        if self._current_turn_task and not self._current_turn_task.done():
            self._current_turn_task.cancel()
            try:
                await reap(self._current_turn_task)
            except Exception:
                logger.debug("voice_turn_cleanup_failed", exc_info=True)
            finally:
                self._rewind_discarded_speculative_head()

    async def _finalize_recording(self) -> None:
        """Flush the call recording and fire the on_saved hook. Never raises."""
        if self._recorder is None:
            return
        try:
            from .recording import build_manifest

            manifest = build_manifest(
                session_id=self.session_id,
                started_at=self.started_at,
                meta=self.recording_meta,
                transcript=self._transcript,
                turns=self._metrics,
                recorder=self._recorder,
            )
            result = self._recorder.close(manifest=manifest)
        except Exception as e:
            logger.error("recording_finalize_failed", error=str(e), exc_info=True)
            return
        hook = getattr(self._recorder, "on_saved", None)
        if result is not None and hook is not None:
            try:
                await hook(result)
            except Exception as e:
                logger.error("recording_on_saved_failed", error=str(e), exc_info=True)


def _reconcile_final_assistant_text(streamed: str, final_text: str) -> tuple[str, str | None]:
    """If the model's final ``Message`` extends streamed deltas, return (canonical, suffix).

    Some providers stream only a prefix then put the full reply on the terminal
    ``OutputEvent``; without this, the UI and TTS stop at the streamed prefix.

    If a leading ``Text`` block was skipped and only tail deltas were processed,
    ``streamed`` can equal ``final_text``'s suffix — recover the missing prefix.
    """
    if not final_text:
        return streamed, None
    if not streamed:
        return final_text, final_text
    if final_text.startswith(streamed) and len(final_text) > len(streamed):
        return final_text, final_text[len(streamed) :]
    end = _nfc_aligned_prefix_end(final_text, streamed)
    if end is not None and end < len(final_text):
        return final_text, final_text[end:]
    # Tail-only stream (e.g. missed first ``Text`` item): require non-trivial overlap.
    if len(final_text) > len(streamed) >= 12 and final_text.endswith(streamed):
        prefix = final_text[: -len(streamed)]
        if prefix.strip():
            return final_text, prefix
    return streamed, None


def _already_greeted_note(greeting: str) -> str:
    """One line for the dynamic suffix: the call is already open.

    ``greeting`` is what the caller actually heard, which on a barge-in can be
    a prefix of the configured line. It stays out of the static prefix so turn
    two still matches turn one's cached instructions.
    """
    return (
        f'You already opened this call by saying: "{greeting}". '
        "The caller has heard it. Do not greet them or introduce yourself again — "
        "answer what they just said."
    )


def _outside_links(text: str, ends: list[int]) -> list[int]:
    """Drop boundaries whose punctuation sits inside a markdown link.

    ``[report by Dr. Smith](…)`` split at ``Dr.`` leaves raw markdown on both
    sides, which ``_strip_markdown`` cannot rejoin.
    """
    links = [m.span() for m in _MD_LINK.finditer(text)]
    if not links:
        return ends
    kept: list[int] = []
    for end in ends:
        punct = end - 1
        while punct >= 0 and text[punct].isspace():
            punct -= 1
        if punct >= 0 and any(start <= punct < stop for start, stop in links):
            continue
        kept.append(end)
    return kept


def _spoken_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _sentence_boundary_ends(text: str) -> list[int]:
    """Indexes in *text* right after each real sentence boundary outside a link."""
    return _outside_links(text, sentence_boundary_ends(text))


def _clause_boundary_ends(text: str) -> list[int]:
    """Indexes in *text* right after each comma clause boundary outside a link."""
    return _outside_links(text, clause_boundary_ends(text))


def _first_sentence_end(text: str) -> int | None:
    """Index where the next sentence starts, or ``None`` when this buffer is one sentence."""
    ends = _sentence_boundary_ends(text)
    return ends[0] if ends else None


def _comma_cut(text: str, min_words: int) -> int | None:
    """Comma cut inside the first sentence only, after ``min_words``.

    A comma in a later sentence must not steal the cut from an earlier
    sentence, and must not split a finished multi-sentence reply.
    """
    first_sentence = _first_sentence_end(text)
    for end in _clause_boundary_ends(text):
        if first_sentence is not None and end > first_sentence:
            continue
        if word_count(text[:end]) >= min_words:
            return end
    return None


def _first_segment_cut(text: str, min_words: int | None) -> int | None:
    """Earliest first-segment cut: a sentence, or a comma after ``min_words``.

    ``min_words is None`` leaves the comma path off.
    """
    candidates = [end for end in _sentence_boundary_ends(text) if end >= FIRST_SEGMENT_MIN_CHARS]
    if min_words is not None and (comma := _comma_cut(text, min_words)) is not None:
        candidates.append(comma)
    return min(candidates) if candidates else None


def _last_sentence_boundary_end(text: str) -> int | None:
    """Index in *text* right after the last real sentence boundary outside a link, or ``None``."""
    ends = _sentence_boundary_ends(text)
    return ends[-1] if ends else None


def _flush_segment(
    text: str,
    *,
    first_segment: bool,
    audio_playing: bool = False,
    first_flush_min_words: int | None = None,
) -> str | None:
    """Return the prefix of *text* to send to TTS now, or ``None`` to keep buffering.

    When the buffer contains a sentence boundary in the *middle* (e.g. ``mucho. ¿Hay…``),
    we split there so each TTS segment sees complete sentences.  ElevenLabs produces much
    better prosody with full clauses — feeding ``"…te pueda"`` as a segment causes the
    classic trailing-elongation ("puedaaaa") because TTS thinks the sentence ended.

    When *audio_playing* is True the browser still has audio queued, so there is no rush
    to produce the next chunk.  We keep buffering until ``MAX_TTS_BUFFER_CHARS`` to give
    ElevenLabs the largest possible context for natural prosody.
    """
    if not text:
        return None
    stripped = text.rstrip()
    if not stripped:
        return None
    ends_clause = stripped[-1] in _CLAUSE_END_CHARS

    # Do not emit part of a digit run before we know its full length. A
    # punctuation prefix may have flushed in the preceding delta; the schedule
    # carries it into the sanitizer when this run finally ends.
    if pending := _TRAILING_DIGITS.search(text):
        start = pending.start()
        if start == 0 or text[start - 1] in ".!?…;:":
            return _flush_segment(
                text[:start],
                first_segment=first_segment,
                audio_playing=audio_playing,
                first_flush_min_words=first_flush_min_words,
            )

    # Cap ordinary prose; incomplete numeric runs above wait for their end.
    if len(text) >= MAX_TTS_BUFFER_CHARS:
        if first_segment and (cut := _first_segment_cut(text, first_flush_min_words)) is not None:
            return text[:cut]
        last = _last_sentence_boundary_end(text)
        return text[:last] if last is not None else text

    # Only the unfinished link or URL waits; what precedes it flushes as usual.
    if unfinished := _UNFINISHED_LINK_OR_URL.search(text):
        return _flush_segment(
            text[: unfinished.start()],
            first_segment=first_segment,
            audio_playing=audio_playing,
            first_flush_min_words=first_flush_min_words,
        )

    # While audio is still playing, keep buffering — no need to rush.
    if audio_playing:
        return None

    # Still streaming: the earliest sentence. A comma is a cut only when
    # ``first_flush_min_words`` is set and the clause has that many words.
    # A buffer that already ends on punctuation is sent whole, except that
    # same opt-in comma.
    if first_segment and not ends_clause and (cut := _first_segment_cut(text, first_flush_min_words)) is not None:
        return text[:cut]
    if first_segment and ends_clause and first_flush_min_words is not None:
        if (comma := _comma_cut(text, first_flush_min_words)) is not None:
            return text[:comma]

    lo_clause = FIRST_SEGMENT_MIN_CHARS if first_segment else 2
    if ends_clause and len(stripped) >= lo_clause:
        return text

    if not first_segment and len(text) >= MIN_FLUSH_CHARS:
        last = _last_sentence_boundary_end(text)
        if last is not None:
            return text[:last]
    return None
