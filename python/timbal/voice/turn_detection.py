"""Turn detection for :class:`~timbal.voice.VoiceSession`.

A :class:`TurnDetector` decides how the session reacts to STT output:

* ``on_partial`` — should a live partial transcript barge in (interrupt the
  assistant) or be ignored?
* ``on_committed`` — new turn, continuation, hold (wait), or ignore?

Detectors are pure w.r.t. the session: they receive a :class:`TurnState`
snapshot and return a decision. ``push_audio`` is a no-op by default so
audio-consuming detectors (Smart Turn / LiveKit v1-mini style) can slot in
without session changes.

**Modes** (see :func:`resolve_turn_detector`):

* ``local`` (resolver default) — :class:`LocalAudioTurnDetector` + Smart Turn /
  Namo when ``timbal[voice]`` is installed; falls back to ``lexical`` without
  the extra (never the holdless heuristic)
* ``provider`` — :class:`ProviderTurnDetector`, trust STT/realtime endpointing
* ``lexical`` — :class:`LexicalTurnDetector`, optional zero-dep text overlay
* ``heuristic`` — :class:`HeuristicTurnDetector`, no holds (opt-in only)

Pick by STT when overriding: ``provider`` for Deepgram Flux (the server forces
this automatically), ``local`` for everything else.

Provider-native paths (OpenAI ``semantic_vad``, ElevenLabs Scribe VAD commits,
Deepgram Flux, Gemini Live) map to ``provider`` or a future realtime session
that skips local detection entirely. We deliberately do **not** chase
deprecated text-classifier ONNX models.
"""

from __future__ import annotations

import contextvars
import copy
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel, ConfigDict

from .eou import (
    _DANGLING_TOKENS,
    _WORD_RE,
    AudioEouModel,
    PunctuationEouPredictor,
    TextEouPredictor,
)

if TYPE_CHECKING:
    from .providers import AudioInputConfig

logger = structlog.get_logger("timbal.voice.turn_detection")


class TurnState(BaseModel):
    """Snapshot the session hands the detector — keeps detectors pure and testable."""

    model_config = ConfigDict(extra="forbid")

    assistant_active: bool
    """Agent is generating OR audio is still playing client-side.

    Must not include a pending HOLD — that is :attr:`holding`. Folding HOLD into
    this flag breaks silence-hallucination filtering and mid-hold refinements.
    """
    audio_playing: bool
    """Client likely still has queued TTS audio to play."""
    assistant_text: str
    """Assistant text accumulated so far this turn."""
    active_user_text: str
    """User text of the in-flight turn, or the pending HOLD fragment when holding."""
    seconds_since_turn_start: float
    seconds_since_last_commit: float
    mic_speech_since_last_commit: bool | None = None
    """Whether local VAD heard the user speak since the previous commit.

    ``None`` is "no opinion" — no VAD, or too long a gap to judge — and must never
    be read as ``False``.
    """
    seconds_since_assistant_active: float | None = None
    """Seconds since the assistant was last speaking, or ``None`` while it still is.

    ``None`` also covers "has never spoken", so a detector must treat it as "no echo
    is possible" rather than "long ago".
    """
    partials_since_last_commit: int
    """Partial transcripts seen since the previous committed transcript."""
    holding: bool = False
    """Session is debouncing an incomplete commit (:attr:`CommitAction.HOLD`)."""
    assistant_asked: bool = False
    """The assistant's last spoken line ends in a question: "sí" / "okay" now answer it."""
    answers_commit_request: bool | None = None
    """The commit being decided answers a commit request sent since the previous commit (an endpoint the session
    asked for), or not (one the provider made by itself). ``None``: not known."""
    empty_answer_at: float | None = None
    """Monotonic time the transcriber last answered a commit request with nothing and passed on no commit
    (``last_empty_answer_at``: Scribe, Nova, OpenAI). ``None``: never, or not known."""


class PartialDecision(StrEnum):
    IGNORE = "ignore"
    BARGE_IN = "barge_in"


class CommitAction(StrEnum):
    IGNORE = "ignore"
    NEW_TURN = "new_turn"
    CONTINUE_TURN = "continue"
    HOLD = "hold"
    """Incomplete utterance — don't start the agent yet; wait for more speech
    or the session's hold timeout (Pipecat/LiveKit endpointing pattern).
    Provider holds an explicit cutoff or a configured unfinished phrase.
    Local and lexical opt in on their own."""


class CommitDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: CommitAction
    text: str
    """Final user text for the turn (merged text for ``CONTINUE_TURN`` / ``HOLD``)."""
    reason: str
    """Why, for debug logs ("echo", "refinement", "continuation", "hold", ...)."""
    hold_timeout_secs: float | None = None
    """Optional per-decision override for how long the session may HOLD."""
    release_on_audio_eou: bool = False
    """A HOLD the audio model called unfinished: the session may end it early once a streaming audio model reads the
    pause as the end of the turn (:class:`StreamingAudioTurnDetector`). Never set on a hold the text asked for, on a
    transcript that reads mid-thought, or on a number being dictated."""


class TurnDetector(ABC):
    """Pluggable turn-taking policy.

    Lifecycle: ``start`` → ``on_partial`` / ``on_committed`` (and optionally
    ``push_audio``) → ``close``. ``start``, ``close``, and ``push_audio`` are
    no-ops by default so text-only detectors stay minimal.
    """

    async def start(self, config: AudioInputConfig) -> None:  # noqa: B027
        """Called once when the session starts, before any decisions."""

    async def close(self) -> None:  # noqa: B027
        """Called on session cleanup."""

    def push_audio(self, chunk: bytes) -> None:  # noqa: B027
        """Raw mic PCM, for detectors that run local VAD / audio models."""

    def caller_turn_taken(self) -> None:  # noqa: B027
        """The session gave the caller's turn to the agent.

        Audio pushed so far belongs to that turn. A detector that scores buffered
        audio starts its next window here, so the next turn is not scored with
        this one's speech still in it.
        """

    _echo_leak_seen: bool = False
    """This session has produced verbatim echo, so its AEC demonstrably leaks."""

    def echo_verdict(self, text: str, state: TurnState, *, arm: bool = False) -> bool:
        """Whether ``text`` is the assistant hearing itself.

        Two branches with very different standing. A verbatim substring of what is
        playing is direct evidence and always counts. Garbled resemblance is a guess,
        and only allowed once this session has produced verbatim echo at least once.

        The gate exists because the base rate is everything here. When AEC works — a
        browser, a headset, most calls — there is no echo in the signal at all, so
        *every* fuzzy suppression is a false positive by construction, and the cost is
        the user's turn being silently dropped. When AEC leaks, echo is not a one-off
        but a property of the session, and the verbatim branch will see it. So rather
        than asking the unanswerable per-utterance question, ask the easy per-session
        one first and let the answer arm the aggressive filter.

        Found the hard way. With the fuzzy branch unconditional, `food_long_pause`
        lost the user's "pepperoni pizza please." to a reply of "Got it — a large
        pepperoni pizza." on a *clean* run with no leak injected at all — the
        suppressor firing on echo that could not exist.

        The residual risk is the mirror image: a microphone that leaks only
        distorted, never verbatim, never arms the fuzzy branch and keeps its ghost
        turns. That is the better failure to have, and worth stating plainly because
        the leak corpus behind these thresholds is synthetic — ``--aec-leak`` mixes a
        scaled copy of the TTS into the mic, which yields cleaner substrings than a
        real speaker in a real room, and so flatters this design.
        """
        if not _echo_window_open(state):
            return False
        if _likely_stt_echo(text, state.assistant_text):
            # Only a commit is allowed to arm the latch. A partial is text the STT is
            # still revising, and reading it as evidence about the *microphone* is a
            # category error that costs a turn: in a confirmation flow the user's own
            # partials are verbatim substrings of the reply by construction. `Pepperoni`
            # then `Pepperoni pizza` against "Got it — a large pepperoni pizza." armed
            # the latch on a clean run, and the now-armed resemblance branch ate the
            # commit that followed. Length cannot tell those apart either — the echo
            # this exists to catch is `memory access` at 13 chars, the false proof is
            # `pepperoni pizza` at 15.
            if arm:
                self._echo_leak_seen = True
            return True
        return self._echo_leak_seen and _resembles_stt_echo(text, state.assistant_text)

    ignore_backchannels: bool = False
    """Drop pure EN/ES acknowledgements while the assistant speaks, and for a
    second after playback. Off by default. Commands ("stop", "para", "sí, pero…")
    still interrupt. Shallow :meth:`clone` copies an instance override.
    """

    def suppresses_backchannel(self, text: str, state: TurnState) -> bool:
        """Whether ``text`` is a pure acknowledgement that must not take the turn.

        ElevenLabs ``interruption_ignore_terms``: case-insensitive match of the
        whole utterance, and only as an interruption filter. LiveKit's filler
        filter (agents#4492) is the same rule on a word list — every token has
        to be an acknowledgement, and the filter applies while the agent is
        speaking, not to a later answer of "okay".
        """
        if not self.ignore_backchannels or not text or not text.strip():
            return False
        if not _backchannel_window_open(state):
            return False
        return _is_pure_backchannel(text)

    def clone(self) -> TurnDetector:
        """Per-session copy for shared configs (server ``voice_config``).

        Each :class:`~timbal.voice.VoiceSession` owns its detector's
        ``start``/``push_audio``/``close`` lifecycle, so a single instance must
        not be shared across concurrent sessions. Default is a shallow copy
        (fine for stateless detectors; injected models stay shared). Detectors
        with per-session mutable state must override (see
        :class:`LocalAudioTurnDetector`).
        """
        return copy.copy(self)

    @abstractmethod
    async def on_partial(self, text: str, state: TurnState) -> PartialDecision: ...

    @abstractmethod
    async def on_committed(self, text: str, state: TurnState) -> CommitDecision: ...


# ---------------------------------------------------------------------------
# Heuristics (default implementation)
# ---------------------------------------------------------------------------

_NOISE_PATTERN = re.compile(r"^\s*\(.*\)\s*$")
# Word + closing paren only, no leading "(" — e.g. Scribe hallucinating "(music playing)" as "Music)"
_STT_ORPHAN_CLOSE_CAPTION = re.compile(r"^[A-Za-z][A-Za-z\s'-]{0,48}\)\s*$")
# Opens "(" but no ")" on this commit (split caption or noise)
_STT_INCOMPLETE_OPEN_PAREN = re.compile(r"^\([^)]*$")


def _is_noise(text: str) -> bool:
    """Filter STT artifacts like '(wind blowing)', '(silence)', '(music)', etc."""
    return bool(_NOISE_PATTERN.match(text))


def _is_garbage_commit(text: str) -> bool:
    """Filter silence/noise hallucinations: lone punctuation, broken captions, etc.

    Realtime models often emit parenthetical *sound* labels; on silence you can get
    fragments like ``(`` or ``Music)`` without the user speaking.
    """
    t = text.strip()
    if not t:
        return True
    # Single non-alphanumeric (e.g. "(" from a split "(music)")
    if len(t) == 1 and not t.isalnum():
        return True
    # Tiny all-punctuation runs
    if len(t) <= 3 and all(not c.isalnum() for c in t):
        return True
    if t in {")", "]", "}", "…"}:
        return True
    if _STT_ORPHAN_CLOSE_CAPTION.match(t):
        return True
    if _STT_INCOMPLETE_OPEN_PAREN.match(t):
        return True
    return False


# Filled-pause vocalizations across the languages ElevenLabs Scribe commonly
# transcribes ("uh", "um", Spanish "eh"...). Only real words are excluded:
# "no", "sí", "ok", "ya" must never match.
_HESITATION_TOKENS = frozenset(
    {
        "uh",
        "uhh",
        "uhhh",
        "um",
        "umm",
        "ummm",
        "uhm",
        "uhum",
        "hm",
        "hmm",
        "hmmm",
        "mm",
        "mmm",
        "mhm",
        "mmhm",
        "er",
        "erm",
        "eh",
        "ehh",
        "ehm",
        "em",
        "ah",
        "ahh",
        "ahhh",
        "aah",
        # Spanish and Catalan sounds
        "ee",
        "eee",
        "eeh",
        "emm",
        "ehmm",
        "mmmm",
    }
)
_HESITATION_WORD_RE = re.compile(r"[a-zà-öø-ÿ']+")


def _is_hesitation_only(text: str) -> bool:
    """True when the utterance is nothing but filled pauses ("Uh...", "Um, hmm").

    Hesitations signal *more speech coming* — they must neither barge in on the
    agent nor start a turn of their own ("Uh..." → agent replies to "Uh...").
    """
    words = _HESITATION_WORD_RE.findall(text.lower())
    return bool(words) and all(w in _HESITATION_TOKENS for w in words)


def _normalize_echo(s: str) -> str:
    return " ".join(s.lower().split())


# Similarity between a commit and the best-aligned same-length window of the
# assistant's recent speech, above which the commit is treated as echo.
#
# Calibrated on transcripts from `--aec-leak` runs, not chosen: garbled echo of a
# known reply scores 0.68-1.00 ("archives to retailers." / "advised retailers." /
# "add memory access.") and genuine barge-ins against the same replies score
# 0.24-0.58 ("wait, hold on." 0.43, "stop." 0.40). The two classes do not overlap,
# and 0.65 sits in the gap nearer the echo side on purpose: suppressing real speech
# makes the assistant uninterruptible, which is the worse failure of the two.
#
# The tightest case is `coding_barge_in_echo` at 0.58, where the user quotes the
# assistant's own words back ("sorry, the module cache?") — genuinely ambiguous from
# text alone, and the scenario exists to keep that margin honest.
_ECHO_WINDOW_RATIO = 0.65


# Longest commit a silent mic is allowed to veto. ElevenLabs' inventions on trailing
# silence are one- and two-word stock phrases — "Yes.", "Yeah.", "Okay." — while the
# short barge-ins worth protecting run longer ("Wait, hold on.", "Actually, cancel
# that.") and carry mic energy regardless. Two words leaves margin on both sides.
# Single tokens that cannot be a whole turn, whatever the mic heard.
#
# Deliberately excludes every one-word utterance that *is* a turn — "No.", "Yes.",
# "Stop.", "Wait.", "And?", "So?" all carry intent and `banking_short_reject` is
# literally "No." What remains is a closed class of function words that cannot stand
# alone: either the first word of an utterance the STT cut off, or the likeliest token
# for a breath. Observed as `'I'` committing its own turn after a finished one on
# `deepgram-flux/heuristic` (`banking_digits_pause`, `banking_short_reject`), which
# neither :func:`_is_garbage_commit` (alphanumeric) nor
# :func:`_is_unvoiced_hallucination` (the user really had just spoken) can reach.
#
# Spanish is the same story: after an entity hold (a DNI dictated digit by digit) Flux's
# thresholds go back to normal and the silence commits ``"de"`` every ~0.35 s, each one an
# interruption and a new LLM turn. Only words that cannot be an answer: "y" ("¿Y?") stays
# out like "And?", so do the letters "o" and "u", which a caller may spell on their own,
# "una", which answers a count ("¿Cuántas líneas tiene?" "Una."), and "con", which answers a
# choice ("¿Con hielo o sin hielo?" "Con.") as "sin" does.
#
# "de" stays in, and that is a trade-off: "De." is also how the letter D is said ("¿Y la letra
# del DNI?" "De."). Text alone cannot tell that answer from the ghost "de", and the ghost is
# the reason this set exists, so a bare "De." goes unanswered. The caller has to say it in
# more words ("La de.", "De de Dinamarca.").
_CONTENTLESS_SINGLE_TOKENS = frozenset(
    {"i", "a", "an", "the", "of", "to", "my"} | {"de", "del", "la", "el", "los", "las", "un", "en", "mi", "su"}
)


def is_contentless_utterance(text: str) -> bool:
    """Text every detector drops whatever the call's state: a noise label, punctuation or a broken
    caption, only hesitations, or a lone function word ("the", "I")."""
    return (
        _is_noise(text) or _is_garbage_commit(text) or _is_hesitation_only(text) or _is_contentless_single_token(text)
    )


def _is_contentless_single_token(text: str) -> bool:
    """One function word, alone: a fragment or a mis-transcribed breath, never a turn."""
    words = _WORD_RE.findall(text)
    return len(words) == 1 and words[0].lower() in _CONTENTLESS_SINGLE_TOKENS


MAX_UNVOICED_COMMIT_WORDS = 2


def _is_unvoiced_hallucination(text: str, state: TurnState) -> bool:
    """A short commit the local VAD can prove the user never spoke.

    ElevenLabs invents stock phrases on trailing silence and *commits* them, not
    merely emits them as partials, so they arrive as turns of their own: measured
    across `coding_barge_in_echo`, `food_simple`, `medical_barge_in`,
    `medical_barge_in_twice`, `support_barge_in` and `support_pause_short`, this one
    behaviour accounts for six of the nine residual failures on the two ElevenLabs
    cells and every ghost turn among them.

    Unlike the neighbouring VAD gates this does not require
    :attr:`~timbal.voice.VoiceSession._vad_evidence`, and the exception is deliberate.
    That flag exists to stop inference behaviours switching on for detectors that
    never had them, above all ones that could render the assistant uninterruptible —
    but a real interruption carries mic energy by definition, so the only thing this
    can suppress is a two-word commit for which Silero heard nothing at all in the
    gap since the previous one. Half the failures it addresses are on ``lexical``,
    which has no audio EOU and would therefore never see the fix.

    Silero's own failure mode is missing *quiet* speech, which is why the caller
    abandons the judgement when the gap since the last commit outruns the speech
    history rather than guessing from an empty buffer.
    """
    if state.mic_speech_since_last_commit is not False:
        return False
    return len(text.split()) <= MAX_UNVOICED_COMMIT_WORDS


# How long after the assistant stops speaking its echo may still arrive.
#
# STT commits lag the audio that produced them — ~0.3s of endpointing on Deepgram
# Flux, ~1.6s on ElevenLabs — so the tail of a reply routinely commits after playback
# has already drained. 2s covers both with margin.
_ECHO_GRACE_SECS = 2.0


def _echo_window_open(state: TurnState) -> bool:
    """The assistant is speaking, or stopped recently enough that echo is still landing.

    Gating the echo check on :attr:`TurnState.assistant_active` alone misses precisely
    the leak that arrives last, because the flag drops when playback drains while the
    transcript for that audio is still in flight. Measured under ``--aec-leak``:
    `coding_followup_after_reply` commits ``"memory access."`` — an exact substring of
    its own reply, which the first branch of :func:`_likely_stt_echo` would catch — and
    nothing looks, so it becomes a ghost turn.

    Bounded rather than left open until the next turn, because ``assistant_text``
    outlives the turn that produced it. Without a deadline a user whose genuine
    utterance resembled the last reply would have it dropped — and dropping it means no
    new turn starts to clear that text, so the suppression would never lift.
    """
    if state.assistant_active:
        return True
    since = state.seconds_since_assistant_active
    return since is not None and since <= _ECHO_GRACE_SECS


def _likely_stt_echo(committed: str, assistant_so_far: str) -> bool:
    """The assistant's own words came back, verbatim.

    Kept exact on purpose. A verbatim substring of what is playing right now is the
    only echo evidence that cannot also be produced by a user saying the same thing,
    which makes this the branch safe to run unconditionally — and the branch worth
    latching the fuzzy one behind.
    """
    c = _normalize_echo(committed)
    a = _normalize_echo(assistant_so_far)
    if not a:
        return False
    # Short leaks (punctuation / tail of TTS) often transcribe as 1–9 chars.
    if len(c) < 10:
        return len(c) >= 2 and c in a
    return c in a


def _resembles_stt_echo(committed: str, assistant_so_far: str) -> bool:
    """The assistant's words came back *garbled* — a judgement, not an observation.

    Only meaningful once something else has established that this microphone leaks;
    see :meth:`TurnDetector.echo_verdict`. On its own it cannot be trusted, because
    text similarity cannot separate echo from a user repeating the assistant, and
    that is not a corner case — confirmations, disambiguation and digit readback all
    put the user's next words into the reply by design. Measured against real
    transcripts the two populations interleave: genuine speech scores 0.67 for
    "Pepperoni pizza, please." against "Got it — a large pepperoni pizza." and 0.78
    for "Yes, the blue one.", while true echo scores 0.76 and 0.79 for
    "advertised retailers." and "Our retailers.". No threshold splits that.
    """
    c = _normalize_echo(committed)
    a = _normalize_echo(assistant_so_far)
    if not a or len(c) < 10:
        return False
    tail_len = min(len(a), max(len(c) * 3, 100))
    tail = a[-tail_len:]
    if len(tail) <= len(c):
        return SequenceMatcher(None, c, tail).ratio() >= _ECHO_WINDOW_RATIO
    # Compare against a *same-length* window of the tail, aligned on the longest run
    # the two share. Scoring against the whole tail cannot work: ratio() is
    # 2M/(len(c)+len(tail)) with M <= len(c), and the tail is deliberately sized at
    # 3x the commit, which caps the score at 0.50 — so a perfect echo scored below
    # the old 0.68 threshold and this branch was unreachable. Only exact substrings
    # were ever suppressed, which is precisely why echo the STT garbles slightly
    # walked through the filter built to catch it. Anchoring also beats sliding every
    # window: a weak anchor yields a badly-matched window, so coincidental
    # resemblance elsewhere in the reply cannot inflate the score.
    block = SequenceMatcher(None, c, tail).find_longest_match(0, len(c), 0, len(tail))
    if not block.size:
        return False
    start = max(0, min(len(tail) - len(c), block.b - block.a))
    return SequenceMatcher(None, c, tail[start : start + len(c)]).ratio() >= _ECHO_WINDOW_RATIO


def _is_same_user_utterance_refinement(active: str, new: str) -> bool:
    """True if ``new`` is a longer/corrected transcript of the same user phrase.

    Realtime STT commonly emits multiple ``committed`` events per pause; the
    second is usually an extension, not intentional barge-in.
    """
    if active.strip() == new.strip():
        return True
    a, b = _normalize_echo(active), _normalize_echo(new)
    if not a or not b:
        return False
    if a == b:
        return True
    r = SequenceMatcher(None, a, b).ratio()
    # Near-duplicate punctuation / spacing (possibly seconds apart).
    if min(len(a), len(b)) >= 6 and r >= 0.84:
        return True
    if len(b) > len(a):
        if (len(a) >= 5 and b.startswith(a)) or (len(a) >= 8 and a in b) or r >= 0.74:
            return True
    elif len(a) > len(b) and len(b) >= 8:
        # Second pass shorter but same gist (rare).
        if a.startswith(b) or r >= 0.86:
            return True
    return False


def _join_held(held: str, text: str) -> str:
    """Held fragment + follow-up as one utterance (used by hold_supersede)."""
    held = held.strip()
    if not held:
        return text
    if _ends_in_cut_off_word(held):
        # A restart repeats the stem ("the sched-" / "schedule"). An
        # explicitly split word has a mark on both sides. A lone trailing
        # dash can also mean a pause between words, so don't guess there.
        tail = text.lstrip()
        if re.match(r"[-–—][^\W\d_]", tail):
            return held[:-1] + tail[1:]
        stem = re.search(r"\b([^\W\d_]+)[-–—]$", held)
        word = re.match(r"[^\W\d_]+", tail)
        if stem and word and not _is_contentless_single_token(stem[1]):
            prefix, full = stem[1].casefold(), word[0].casefold()
            if len(full) > len(prefix) and full.startswith(prefix):
                return held[: stem.start()] + tail
    return held + " " + text


def _looks_like_fresh_hold_utterance(text: str) -> bool:
    """True if ``text`` looks like its own utterance, not a VAD-split continuation.

    Used while HOLDing to avoid gluing ``stop`` / short new questions onto an
    incomplete held fragment. Function-word / lowercase multi-word starts
    (``the weather…``) stay eligible for merge.
    """
    n = text.strip()
    if not n:
        return False
    words = _WORD_RE.findall(n)
    if not words:
        return True
    first = words[0].lower()
    if first in _DANGLING_TOKENS:
        return False
    # Lowercase multi-word glue is usually the rest of the held phrase.
    if n[0].islower() and n[0].isalpha() and len(words) >= 2:
        return False
    return True


_CORRECTION_MARKERS = frozenset(
    {"sorry", "no wait", "oh wait", "wait", "actually", "i mean", "scratch that", "my bad", "hold on"}
)
_TRAILING_MARKER_RE = re.compile(r"^(?P<head>.*[.!?])\s*(?P<tail>[^.!?]+[.!?]?)$", re.DOTALL)


def _ends_with_correction_marker(text: str) -> bool:
    """A finished sentence with a self-correction marker stuck on the end.

    The one case no end-of-utterance model can resolve, because there is nothing to
    resolve: "Send it to account 447. Sorry." and "I take the blue pill. No, wait."
    are complete sentences, both EOU signals correctly score them finished, and the
    speaker is nonetheless mid-thought. What gives it away is discourse, not prosody
    or syntax — "Sorry." announces a correction the way a hedge announces a pause,
    which is the same kind of lexical cue :func:`_is_hesitation_only` already reads.

    Deliberately requires the sentence-then-marker *shape* rather than just a marker
    at the end. A bare "Sorry." is a whole turn and holding it only adds dead air,
    and "I'm sorry." is an apology rather than a retraction — both fail the head test.

    Found because ElevenLabs hides it: at `vad_silence_threshold_secs=1.2` the provider
    merges the correction into one commit before any detector sees it, so the defect is
    invisible there and shows up on Flux and Nova instead. That masking is also what the
    1.2s default is buying, at ~630ms of dead air on every turn.
    """
    m = _TRAILING_MARKER_RE.match(text.strip())
    if m is None:
        return False
    tail = " ".join(_WORD_RE.findall(m.group("tail"))).lower()
    return tail in _CORRECTION_MARKERS


# For the early release of a hold only (:class:`StreamingAudioTurnDetector`), where a false hit costs the hold's
# full wait and a miss ends the turn on a caller who is not done. Read on the words alone: a period an STT puts after
# a pause makes any fragment look finished to the text tiers.
#
# Words a sentence does not end on ("I want to go to the.", "Quiero ir a la.", "I live at.", "john dot."): articles,
# possessives, conjunctions, prepositions, the words of an email being spelled. Narrower than ``_DANGLING_TOKENS``,
# whose "you" / "it" end "Thank you." and "That's it.". Not read on a question ("Where are you from?").
_UNFINISHED_LAST_WORDS = frozenset(
    {
        # English
        "the", "a", "an", "my", "your", "our", "their", "its", "and", "or", "but", "because", "if", "than",
        "of", "to", "for", "with", "from", "into", "about", "at", "by", "in", "on", "dot", "underscore", "dash",
        # Spanish
        "el", "la", "los", "las", "un", "unos", "unas", "mi", "mis", "tu", "tus", "su", "sus", "y", "e", "o",
        "pero", "porque", "que", "si", "de", "del", "al", "para", "por", "con", "sin", "en", "arroba", "punto",
        "guion", "barra",
        # Catalan
        "els", "les", "dels", "als", "per", "amb", "però", "perquè", "punt",
    }
)  # fmt: skip
# A sentence that ends on its verb "to be" is a preamble ("My number is.", "Mi número es.", "El meu telèfon és."),
# unless a pronoun or adverb is its subject ("Here it is.", "Así es.", "Això és.").
_COPULAS = frozenset({"is", "are", "was", "were", "es", "son", "era", "eran", "fue", "és", "són", "eren"})
_COPULA_SUBJECTS = frozenset(
    {
        "it", "that", "this", "there", "here", "he", "she", "they", "we", "you", "i", "so", "not", "eso", "esto",
        "ello", "lo", "así", "aquí", "ahí", "allí", "no", "también", "tampoco", "això", "açò", "allò", "així", "ell",
        "ella", "ells", "elles", "també", "tampoc", "ho",
    }
)  # fmt: skip
# Asking for time, anywhere in the last sentence ("Wait a second.", "One moment, please.", "Un momento, por favor.",
# "Wait, let me check my calendar."): the caller is not done, even when it is a sentence of its own.
_WAIT_PHRASES = frozenset(
    {
        "wait", "hold on", "hang on", "one sec", "one second", "one moment", "one minute", "a sec", "a second",
        "a moment", "a minute", "bear with me", "let me check", "let me see", "let me think", "let me look",
        "let me find", "let me grab", "let me get",
        "espera", "espere", "esperá", "esperad", "un momento", "un momentito", "un segundo", "un segundito",
        "un minuto", "un minutito", "dame un", "deme un", "déjame", "déjeme", "a ver",
        "esperi", "un moment", "un momentet", "un segon", "un segonet", "un minut", "deixa m", "deixi m", "a veure",
    }
)  # fmt: skip
# A last clause that only opens what comes next ("Actually.", "So.", "Okay, so.", "And then."): the rest is coming.
_OPENER_CLAUSES = frozenset(
    {
        "actually", "so", "well", "and", "and then", "but", "also", "and also", "bueno", "pues", "entonces",
        "y", "y luego", "y también", "pero", "doncs", "llavors", "i", "i després", "però", "també",
        # and a bare request for time ("Momento.")
        "momento", "momentito", "momentet",
    }
)  # fmt: skip
# A last clause of helper words only, a request or a want with nothing yet asked for ("Can you.", "Could you
# please.", "Hi, I'd like.", "Let me.", "I just.", "Sí, quiero.", "Bon dia, voldria."). A trailing "please" is not a
# word of its own here. Answers made of them are not: "Just me.", and a clause that is exactly a pronoun and a modal
# whose verb is understood ("Yes, I can.", "We will."; not "I'd." or "And I would."), when nothing but answers or
# greetings come before it ("So, I would." is "So I would.").
_HELPER_WORDS = frozenset(
    {
        "can", "could", "would", "will", "should", "may", "might", "must", "shall", "you", "i", "we", "d", "ll",
        "like", "let", "me", "us", "just", "want", "need", "wanna", "gonna", "to", "also", "and", "so",
        "quiero", "quisiera", "gustaría", "puede", "puedes", "podría", "podrías", "necesito", "y", "también",
        "vull", "voldria", "podria", "podries", "pots", "pot", "necessito", "m", "agradaria",
    }
)  # fmt: skip
_ANSWER_MODALS = frozenset({"can", "could", "would", "will", "should", "may", "might", "must", "shall"})
_SUBJECT_PRONOUNS = frozenset({"i", "you", "we"})
_HELPER_ANSWERS = frozenset({"me", "just me", "us", "just us"})
_GREETINGS = frozenset(
    {
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening", "hola", "buenas", "buenos días",
        "buenos dias", "buenas tardes", "buenas noches", "bon dia", "bona tarda", "bona nit", "ei",
    }
)  # fmt: skip
_PLEASE_RE = re.compile(r"[\s,]*\b(?:please|por favor|si us plau|sisplau)\W*$", re.IGNORECASE)
# A short sentence that names what is about to be given ("My phone number.", "Mi correo.", "El meu codi.").
_ENTITY_NOUNS = frozenset(
    {
        "number", "email", "address", "name", "code", "pin", "zip", "postcode", "account", "phone", "número",
        "correo", "dirección", "nombre", "código", "teléfono", "cuenta", "telèfon", "correu", "adreça", "nom", "codi",
        "compte", "dni", "nie",
    }
)  # fmt: skip
_SAYING_VERBS = frozenset({"think", "thought", "said", "say", "know", "believe", "guess", "hope", "mean", "sure"})
# An email being given ("My email is john.", "Mi correo es juan."): after "is", unfinished until its ending, unless
# what follows is a verdict on it ("My email is correct.").
_EMAIL_NAMES = frozenset({"email", "mail", "correo", "correu", "e"})
_EMAIL_NOT_GIVEN = frozenset({"not", "no", "being", "still", "already", "also"})  # "My email is not working."
_EMAIL_IS = frozenset({"is", "es", "és", "was", "era"})
_EMAIL_VERDICTS = frozenset(
    {
        "correct", "right", "fine", "same", "wrong", "different", "ok", "okay", "changed", "file", "correcto",
        "correcta", "correcte", "bien", "bé", "igual", "mismo", "misma", "mateix", "mateixa", "diferente", "diferent",
        "incorrecto", "incorrecte", "malament", "mal",
    }
)  # fmt: skip
# An email being spelled out ("john at gmail.", "juan arroba gmail."): unfinished until it reaches its ending.
_EMAIL_CUES = frozenset(
    {"email", "mail", "correo", "correu", "arroba", "gmail", "hotmail", "yahoo", "outlook", "icloud"}
)
_EMAIL_ENDINGS = frozenset(
    {"com", "net", "org", "es", "cat", "eu", "io", "co", "uk", "edu", "gov", "info", "biz", "me", "de", "fr", "it"}
)
# A letter spelled by a word ("S as in Sam.", "S de Sevilla.", "B for boy."): more letters are coming.
_SPELLED_LETTER_RE = re.compile(r"(?:^| )[a-z] (?:as in|like in|for|de|com|como) \S+ $")
# Fillers after a comma that end a fragment ("I want to, like.", "Quiero ir a, este."): read without them too.
_RELEASE_FILLERS = frozenset({"like", "you know", "este", "esto", "pues", "bueno", "eh", "em", "mm", "doncs", "bé"})


def _release_core(text: str) -> str:
    """``text`` without trailing fillers (hesitations, and ``_RELEASE_FILLERS`` after a comma)."""
    from .entity_patience import _strip_trailing_hesitation

    t = _strip_trailing_hesitation(text.strip()) or text.strip()
    while True:
        m = re.match(r"^(?P<head>.*\S)\s*,\s*(?P<tail>[^,]+?)[.!…]*$", t, re.DOTALL)
        if m is None or " ".join(w.lower() for w in _WORD_RE.findall(m.group("tail"))) not in _RELEASE_FILLERS:
            return t
        t = _strip_trailing_hesitation(m.group("head")) or m.group("head")


# Taking back what was said, as a clause of its own after other words ("…447, sorry.", "Send it Monday, I mean."):
# not a bare "Sorry." or "I'm sorry.", which are whole turns, nor "Sorry?".
_CORRECTION_CLAUSES = frozenset(
    {
        "sorry", "actually", "i mean", "scratch that", "my bad", "perdón", "perdona", "perdone", "digo", "o sea",
        "mejor dicho", "perdó", "vull dir", "o sigui", "no", "no no",
    }
)  # fmt: skip
# ...but a "no" or an apology is part of the answer when everything said before it is an answer alone ("Oh, sorry.",
# "Uh, no.", "Bueno, no.", "Sorry, no.", "Not really, no."). Not after content, digits included ("Send it Monday.
# Uh, no.", "Uh, 447, no."), and never a clause that announces what follows ("No, I mean.").
_ANSWER_CORRECTIONS = frozenset({"no", "no no", "sorry", "perdón", "perdona", "perdone", "perdó"})
_ANSWER_CLAUSES = frozenset(
    {
        "oh", "ah", "uh", "um", "eh", "er", "erm", "hmm", "mm", "well", "yes", "yeah", "yep", "no", "nope", "okay",
        "ok", "sorry", "oh sorry", "bueno", "pues", "vale", "sí", "si", "ay", "uy", "vaya", "perdón",
        "perdona", "doncs", "bé", "d acord", "vaja", "ui", "perdó", "no no",
        "not really", "not at all", "i don t think so", "i don t think", "no thanks", "creo que no", "no creo",
        "para nada", "crec que no", "no ho crec", "gens",
    }
)  # fmt: skip


def _reads_unfinished(text: str) -> bool:
    """``text`` stops mid-thought, asks for time, or takes back what was said (see above)."""
    # "My number's." is "My number is.".
    stripped = re.sub(r"(?<=[^\W\d_])['’]s\b", " is", text.strip())
    words = [w.lower() for w in _WORD_RE.findall(stripped)]
    if not words:
        return False
    sentence = re.split(r"(?<=[.!?¿¡])\s+", stripped)[-1]
    norm = " " + " ".join(w.lower() for w in _WORD_RE.findall(sentence)) + " "
    if any(f" {p} " in norm for p in _WAIT_PHRASES):
        return True
    if stripped.endswith(("?", "？")):
        return False
    if words[-1] in _UNFINISHED_LAST_WORDS:
        return True
    sent = norm.split()
    if _SPELLED_LETTER_RE.search(norm):
        return True
    if (any(w in _EMAIL_CUES for w in sent) or "@" in sentence) and sent and sent[-1] not in _EMAIL_ENDINGS:
        if "at" in sent or "arroba" in sent or "@" in sentence:
            return True
    named = next(
        (i for i, w in enumerate(sent) if w in _EMAIL_NAMES and (w != "e" or sent[i + 1 : i + 2] == ["mail"])), None
    )
    if named is not None:
        rest = sent[named + 1 :]
        k = next((j for j, w in enumerate(rest) if w in _EMAIL_IS), None)
        if (
            k is not None
            and len(rest) > k + 1
            and rest[k + 1] not in _EMAIL_NOT_GIVEN
            and sent[-1] not in _EMAIL_ENDINGS | _EMAIL_VERDICTS
        ):
            return True
    if len(sent) <= 5 and sent and sent[-1] in _ENTITY_NOUNS:
        return True
    if words[-1] == "that" and len(words) >= 2 and words[-2] in _SAYING_VERBS:
        return True
    # Every clause of the text, digits included: an answer's words count as one only after answers or greetings,
    # in any sentence ("So. I would." is a held "So." with "I would." merged into it).
    asked = [
        " ".join(re.findall(r"[^\W_]+", c.lower()))
        for c in re.split(r"[.!?¿¡,;:]+", _PLEASE_RE.sub("", stripped))
        if re.search(r"[^\W_]", c)
    ]
    helpers = asked[-1].split() if asked else []
    if helpers and all(w in _HELPER_WORDS for w in helpers):
        answer = " ".join(helpers) in _HELPER_ANSWERS or (
            len(helpers) == 2 and helpers[0] in _SUBJECT_PRONOUNS and helpers[1] in _ANSWER_MODALS
        )
        if not answer or not all(c in _ANSWER_CLAUSES or c in _GREETINGS for c in asked[:-1]):
            return True
    if words[-1] in _COPULAS and (len(words) < 2 or words[-2] not in _COPULA_SUBJECTS):
        return True
    # Digits make a clause too ("447, sorry.").
    clauses = [c for c in re.split(r"[.!,;:]+", stripped) if re.search(r"[^\W_]", c)]
    last = " ".join(w.lower() for w in _WORD_RE.findall(clauses[-1])) if clauses else ""
    if last in _OPENER_CLAUSES:
        return True
    if len(clauses) < 2 or last not in _CORRECTION_CLAUSES:
        return False
    # Everything before it, digits included: answers alone make a "no" or an apology part of the answer.
    before = [
        " ".join(re.findall(r"[^\W_]+", c.lower())) for c in re.split(r"[.!,;:]+", stripped) if re.search(r"[^\W_]", c)
    ][:-1]
    return not (last in _ANSWER_CORRECTIONS and before and all(c in _ANSWER_CLAUSES for c in before))


_TERMINAL_END_CHARS = frozenset(".?!。？！")


def _looks_like_finished_utterance(text: str) -> bool:
    """True when ``text`` ends with terminal punctuation (not an ellipsis trail-off).

    Used to refuse CONTINUE-merge of short STT crumbs onto an already-complete
    turn ("…killer." + "No." → cancel+restart). Ellipsis / bare mid-thought
    fragments stay "unfinished" so VAD splits can still CONTINUE.
    """
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith("...") or stripped.endswith("…"):
        return False
    return stripped[-1] in _TERMINAL_END_CHARS


# How long after playback a pure backchannel is still ignored.
#
# A final transcript can land ~0.6s after playback ends (Deepgram Flux
# EndOfTurn). 1.0s is the top of that 0.6–1.0s window: late "yeah" commits
# are dropped, and a real "okay" a second later is still an answer.
_BACKCHANNEL_GRACE_SECS = 1.0

# Orthographic variants of the EN/ES acknowledgements. "sí"/"ajá" lose their
# accent under :func:`_normalize_spoken`. LiveKit's filler filter (agents#4492)
# treats mm / mhm / hmm-style listener noises as backchannels, not as answers.
# Flux often commits that sound as "M." or "Mm."; punctuation folds those to
# "m" and "mm". "no", "yes", and "sí" stay out — they are real short turns.
_BACKCHANNEL_WORDS = frozenset(
    {
        "m",
        "mm",
        "mmm",
        "mhm",
        "mhmm",
        "mmhmm",
        "uhhuh",
        "yeah",
        "yep",
        "yup",
        "yah",
        "okay",
        "ok",
        "right",
        "gotcha",
        "vale",
        "aja",
        "claro",
        "si",
        "d'acord",
        "dacord",
        "entesos",
        "molt be",
    }
)
_BACKCHANNEL_PHRASES = frozenset(
    {
        "uh huh",
        "mm hmm",
        "got it",
    }
)
# Longest first so "got it" is consumed as a phrase, not as two unknown words.
_BACKCHANNEL_PHRASE_TOKENS = tuple(
    tuple(phrase.split()) for phrase in sorted(_BACKCHANNEL_PHRASES, key=lambda item: len(item.split()), reverse=True)
)
# Closed commands that are complete turns even when they are also function
# words ("para" is a preposition and "stop"). "sí, pero…" is not in this set:
# it is unfinished when the assistant is idle, and an interrupt while it speaks.
_INTERRUPT_COMMANDS = frozenset(
    {
        "no",
        "wait",
        "hold on",
        "stop",
        "actually",
        "espera",
        "para",
        "oh wait",
    }
)
# Pipecat's incomplete-turn "short" class: the phrase is still open when it
# ends on a conjunction, preposition, determiner, or filler ("because",
# "es que", "eh"). Pronouns and copulas are left out — "thank you" and "así es"
# are finished. Single-letter Spanish conjunctions ("y", "e", "o", "u") match
# the lexical dangling list.
_UNFINISHED_TRAILING = frozenset(
    {
        "and",
        "or",
        "but",
        "so",
        "because",
        "if",
        "when",
        "while",
        "that",
        "which",
        "who",
        "then",
        "as",
        "than",
        "to",
        "of",
        "for",
        "with",
        "from",
        "in",
        "on",
        "at",
        "by",
        "into",
        "about",
        "over",
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "their",
        "his",
        "her",
        "its",
        "um",
        "uh",
        "uhm",
        "eh",
        "y",
        "e",
        "o",
        "u",
        "pero",
        "porque",
        "que",
        "si",
        "cuando",
        "mientras",
        "de",
        "del",
        "para",
        "por",
        "con",
        "sin",
        "en",
        "la",
        "el",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "mi",
        "tu",
        "su",
        "este",
        "pues",
        # Catalan, held only written lowercase (``_LOWERCASE_TRAILING``). "i" (and) is checked on its own in
        # ``_ends_unfinished``: "I" is also a ghost one-word commit. Not "doncs": "D'acord, doncs." closes.
        "però",
        "perquè",
        "quan",
        "mentre",
        "amb",
        "per",
        "els",
    }
)
# Phrases a caller fills a pause with mid-sentence ("Quiero cambiar la fecha, o sea", "és a dir").
_UNFINISHED_PHRASES = (("o", "sea"), ("es", "decir"), ("o", "sigui"), ("és", "a", "dir"))
# A one-word commit is a turn unless the word cannot stand alone. "because" is
# held; "él" (normalized "el") and "sí" are not. "para" is a command, so it is
# absent here even though the multi-word phrase "lo necesito para" still holds.
_UNFINISHED_SINGLE = frozenset(
    {
        "and",
        "or",
        "but",
        "so",
        "because",
        "if",
        "when",
        "while",
        "that",
        "which",
        "who",
        "then",
        "as",
        "than",
        "to",
        "of",
        "for",
        "with",
        "from",
        "in",
        "on",
        "at",
        "by",
        "into",
        "about",
        "over",
        "um",
        "uh",
        "uhm",
        "eh",
        "y",
        "e",
        "o",
        "u",
        "pero",
        "porque",
        "que",
        "cuando",
        "mientras",
        "de",
        "del",
        "por",
        "con",
        "sin",
        "en",
        "este",
        "pues",
        "però",
        "perquè",
        "amb",
    }
)
# Catalan words that are English names too ("My name is Per.", "Hi. Per.", "Dr. Quan."): open only lowercase.
_LOWERCASE_TRAILING = frozenset({"quan", "per", "els"})
# Before a lowercase "i" these make it the letter ("la letra i", "with an i"), not Catalan "and".
_LETTER_I_LEADS = frozenset({"a", "an", "the", "with", "con", "amb", "una", "la", "letra", "lletra", "en", "in", "de"})
_SPOKEN_PUNCT_RE = re.compile(r"[^\w\s']+", re.UNICODE)


def _normalize_spoken(text: str, *, strip_accents: bool = True) -> str:
    """Casefold, strip punctuation, turn hyphens into spaces.

    Accents are stripped for acknowledgement matching ("sí"/"si", "ajá"/"aja").
    The unfinished-word check keeps them: "sí" and "él" are finished answers,
    and folding them onto "si"/"el" would hold "creo que sí".
    """
    folded = text.casefold().replace("’", "'").replace("‘", "'").replace("-", " ")
    if strip_accents:
        folded = unicodedata.normalize("NFD", folded)
        folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    folded = _SPOKEN_PUNCT_RE.sub(" ", folded)
    return re.sub(r"\s+", " ", folded).strip()


_QUESTION_TAIL = re.compile(r"[?\uff1f\u061f][\s\"'»”’)\]]*\Z")


def ends_with_question(text: str) -> bool:
    """Whether ``text`` (an assistant line) ends by asking something: ``?``, ``？`` or ``؟``,
    closing quotes and brackets aside."""
    return bool(text) and _QUESTION_TAIL.search(text.rstrip()) is not None


def _backchannel_window_open(state: TurnState) -> bool:
    """Assistant is speaking, or stopped recently enough that a late commit is still its overlap."""
    if state.assistant_active or state.audio_playing:
        return True
    since = state.seconds_since_assistant_active
    return since is not None and 0 <= since <= _BACKCHANNEL_GRACE_SECS


def _is_pure_backchannel(text: str) -> bool:
    """True when the utterance is only acknowledgements ("yeah okay", "okay got it").

    Multi-word phrases ("got it", "uh huh") are consumed as a span, so stacking
    them with other acknowledgements still matches. One other word ("okay stop")
    does not.
    """
    words = _normalize_spoken(text).split()
    if not words:
        return False
    index = 0
    while index < len(words):
        matched = False
        for phrase in _BACKCHANNEL_PHRASE_TOKENS:
            size = len(phrase)
            if tuple(words[index : index + size]) == phrase:
                index += size
                matched = True
                break
        if matched:
            continue
        if words[index] in _BACKCHANNEL_WORDS:
            index += 1
            continue
        return False
    return True


def _is_interrupt_command(text: str) -> bool:
    """Whole utterance is a command that must not be held or ignored."""
    return _normalize_spoken(text) in _INTERRUPT_COMMANDS


_CUT_OFF_HOLD_SECS = 1.2


def _ends_in_cut_off_word(text: str) -> bool:
    """A provider cutoff mark carries meaning even when the words match an earlier prediction."""
    return bool(re.search(r"[^\W\d_][-–—]\s*$", text)) and not _is_interrupt_command(text)


def _has_cutoff_hold(state: TurnState) -> bool:
    """The mark can be followed by a short intervening commit ('check- the')."""
    return state.holding and bool(re.search(r"[^\W\d_][-–—](?:\s|$)", state.active_user_text))


def _is_si_pero(text: str) -> bool:
    """Acknowledgement that already continues ("sí, pero…", "sí, espera")."""
    words = _normalize_spoken(text).split()
    if len(words) < 2 or words[0] != "si":
        return False
    return any(word not in _BACKCHANNEL_WORDS for word in words[1:])


# Scribe can send "Espera, tinc-" without ever sending "Espera." on its own.
# Require a clause boundary: "stop sign" and "wait for" still need more words.
_LEADING_INTERRUPT = re.compile(r"^\s*[¡¿]?(?:espera|wait|stop)[,!.?…]\s+\w", re.IGNORECASE)


def _cuts_through_backchannels(text: str, state: TurnState) -> bool:
    if _is_interrupt_command(text) or _is_si_pero(text):
        return True
    if not _LEADING_INTERRUPT.match(text):
        return False
    # A trailing dash from the unfinished word defeats the verbatim echo check.
    return _normalize_spoken(text) not in _normalize_spoken(state.assistant_text)


def _verb_forms(*heads: str) -> frozenset[str]:
    """Regular inflections: turn(s/ed/ing), log → logged, come → coming, try → tried, pass → passes."""
    forms: set[str] = set()
    for head in heads:
        forms.add(head)
        if head.endswith("y") and head[-2] not in "aeiou":
            forms.update((head[:-1] + "ies", head[:-1] + "ied", head + "ing"))
            continue
        forms.add(head + "es" if head.endswith(("s", "sh", "ch", "x", "z", "o")) else head + "s")
        if head.endswith("e"):
            forms.update((head + "d", head[:-1] + "ing"))
            continue
        forms.update((head + "ed", head + "ing"))
        if len(head) >= 3 and head[-1] not in "aeiouwxy" and head[-2] in "aeiou" and head[-3] not in "aeiou":
            forms.update((head + head[-1] + "ed", head + head[-1] + "ing"))
    return frozenset(forms)


# Words of ``_UNFINISHED_TRAILING`` that also end finished sentences. Each one
# stays open unless the words before it close it, and only contexts that are
# rarely a fragment are listed: a context left out costs a short wait (the
# hold), one listed wrongly answers half a sentence.
#
# Particles: "Turn it on.", "Count me in.", "Hold on.", "It's over.", "Turn the
# lights on." versus "It depends on", "I'll see you on", "My appointment is
# on", "Can I come in" + "on Monday". "about" and "to" are not particles here:
# "Tell me about" and "I want to" are the fragments the hold exists for, so
# the elliptical "I'd like to." waits it out.
_PARTICLE_TAILS = frozenset({"in", "on", "over", "by"})
# Particle verbs complete with the particle straight after them ("log in").
_INTRANSITIVE_PARTICLE_VERBS: dict[str, frozenset[str]] = {
    "in": _verb_forms("log", "sign", "check", "opt", "chime", "join", "give", "cave", "pop", "jump", "drop")
    | {"gave", "given"},
    "on": _verb_forms("hold", "hang", "carry", "move", "log", "sign") | {"held", "hung"},
    "over": _verb_forms("start", "come", "move", "sleep", "pull", "roll", "take") | {"came", "took", "taken", "slept"},
    "by": _verb_forms("stand", "stop", "drop", "come", "swing", "pass", "walk") | {"stood", "came", "swung"},
}
# Particle verbs that take their object between verb and particle: a pronoun
# ("turn it on") or a determiner and one word ("turn the lights on"). Right
# after the verb ("Can you turn on") the particle still waits for its object,
# and a preposition there ("talk about it over") is not an object. Verbs whose
# particle usually goes on to a place, a time or a means are left out: "put
# my name on", "do it over", "leave a message on", "check the status in",
# "bring the papers in".
_SEPARABLE_PARTICLE_VERBS: dict[str, frozenset[str]] = {
    "in": _verb_forms("plug", "fill", "hand", "let", "count", "log", "sign", "turn") | {"let"},
    "on": _verb_forms("turn", "switch", "try", "pass"),
    "over": _verb_forms("hand", "think", "talk", "look", "pass", "turn", "start") | {"thought"},
}
_OBJECT_PRONOUNS = frozenset({"it", "me", "them", "him", "her", "us", "you", "this", "that", "these", "those"})
_DETERMINERS = frozenset(
    {"the", "a", "an", "my", "your", "his", "her", "its", "our", "their", "this", "that", "these", "those"}
)
# A bare letter after one of these is the letter's name ("option a", "vitamin
# e"), not the article or the Spanish conjunction.
_LETTER_TAILS = frozenset({"a", "e", "o", "u", "y"})
_LETTER_LABELS = frozenset(
    {
        "option",
        "plan",
        "letter",
        "vitamin",
        "type",
        "grade",
        "class",
        "section",
        "row",
        "gate",
        "seat",
        "block",
        "zone",
        "level",
        "tier",
        "unit",
        "door",
        "terminal",
        "platform",
        "part",
        "opción",
        "letra",
        "vitamina",
        "tipo",
        "fila",
        "puerta",
        "nivel",
        "zona",
        "bloque",
    }
)
_SENTENCE_END = (".", "!", "?", "…", "¡", "¿")
# Closers that end a finished sentence after these words: "I think so.",
# "Okay then.", "I'd like that.". "and so", "and then", "I think that" and
# "the problem is that" stay open.
_CLOSED_AFTER: dict[str, frozenset[str]] = {
    "so": _verb_forms("think", "hope", "guess", "believe", "suppose", "say", "imagine", "expect", "reckon", "figure")
    | {"thought", "said", "afraid", "told"},
    "then": frozenset({"okay", "ok", "alright", "right", "fine", "bye", "goodbye", "until", "since", "by", "back"})
    | {"even", "you", "good", "great", "sure"},
    "that": _verb_forms("like", "love", "take", "want", "need", "try", "prefer", "buy", "choose", "pick", "use")
    | _verb_forms("hate", "remember", "do", "get")
    | {"did", "done", "got", "took", "chose", "bought", "saw"}
    | {"for", "with", "about", "of", "on", "at", "from", "all"},
}
_RAW_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def _tail_closes_phrase(words: list[str], raw: str) -> bool:
    """Whether the trailing function word ends a finished sentence here.

    ``words`` is the normalized commit (two words or more), ``raw`` the commit
    as the STT wrote it, case kept.
    """
    last, prev = words[-1], words[-2]
    if last in _PARTICLE_TAILS:
        if prev in _INTRANSITIVE_PARTICLE_VERBS[last]:
            return True
        # "It's over." Not "is on" / "is in": a date or a place usually follows.
        if last == "over" and (prev in {"is", "are", "was", "were"} or prev.endswith(("'s", "'re"))):
            return True
        heads = _SEPARABLE_PARTICLE_VERBS.get(last)
        if heads is None:
            return False
        # "turn it on": verb, pronoun, particle. "turn the lights on": verb, determiner, word, particle.
        if len(words) >= 3 and words[-3] in heads and prev in _OBJECT_PRONOUNS:
            return True
        return len(words) >= 4 and words[-4] in heads and words[-3] in _DETERMINERS and prev not in _UNFINISHED_TRAILING
    if last in _LETTER_TAILS:
        if prev in _LETTER_LABELS:
            return True
        # STT capitalizes a spelled letter ("I'll take A."), not the article or
        # "y" / "o". At the start of a sentence the capital says nothing.
        tokens = _RAW_WORD_RE.findall(raw)
        if not tokens or tokens[-1] != last.upper():
            return False
        return not raw[: raw.rfind(tokens[-1])].rstrip().endswith(_SENTENCE_END)
    closers = _CLOSED_AFTER.get(last)
    return closers is not None and prev in closers


def _ends_unfinished(text: str) -> bool:
    """Commit ends on a trailing function word, so the phrase is still open.

    A question mark is a finished turn ("And?", "So?"). A period is not: STT
    writes "because." on a fragment. A lone acknowledgement ("sí") is an
    answer even though "si" is also the conjunction "if". Accents stay, so
    "creo que sí" and "es él" are finished while "no sé si" and "dame el" are not.
    A word that also ends finished sentences is open only where its context
    does not close it (:func:`_tail_closes_phrase`): "Turn it on.", "Option A.",
    "I think so." are turns; "It depends on", "I want a", "and so" are held.
    """
    stripped = text.strip()
    if not stripped or stripped.endswith(("?", "？")):
        return False
    words = _normalize_spoken(stripped, strip_accents=False).split()
    if any(len(words) > len(p) and tuple(words[-len(p) :]) == p for p in _UNFINISHED_PHRASES):
        return True
    raw_last = _RAW_WORD_RE.findall(stripped)[-1:]
    # Catalan "i" (and), written lowercase: "I" is the English pronoun or a spelled letter ("So do I.").
    if len(words) >= 2 and raw_last == ["i"]:
        return words[-2] not in _LETTER_I_LEADS and words[-2] not in _LETTER_LABELS
    if words and words[-1] in _LOWERCASE_TRAILING and raw_last != [words[-1]]:
        return False
    if not words or words[-1] not in _UNFINISHED_TRAILING:
        return False
    if len(words) == 1:
        return words[0] in _UNFINISHED_SINGLE
    return not _tail_closes_phrase(words, stripped)


def _is_cumulative(held: str, new: str) -> bool:
    """Does the transcript already include the held words, possibly completing a clipped stem?"""
    held_norm = _normalize_spoken(held)
    new_norm = _normalize_spoken(new)
    return bool(held_norm) and (
        new_norm == held_norm
        or new_norm.startswith(held_norm + " ")
        or (_ends_in_cut_off_word(held) and new_norm.startswith(held_norm))
    )


def _merge_cumulative(held: str, new: str) -> str:
    """Held fragment plus the follow-up, without doubling a cumulative transcript."""
    return new.strip() if _is_cumulative(held, new) else _join_held(held, new)


def _validate_positive_seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


class HeuristicTurnDetector(TurnDetector):
    """Default detector: the regex/similarity heuristics tuned for ElevenLabs Scribe.

    Thresholds are class attributes so subclasses can tweak without copying logic.
    """

    MIN_BARGE_IN_PARTIAL_CHARS = 4
    # A single short partial while the assistant is speaking is far more often
    # a mic blip / mis-transcribed speaker echo (e.g. "Nice.") than a real
    # interruption — and a false barge-in cancels TTS mid-reply and truncates
    # the committed transcript to what was heard (possibly nothing). Require a
    # few words before interrupting on a *partial*; real short commands
    # ("Stop.") still interrupt ~1s later via their *commit* (NEW_TURN path).
    # Same knob as Pipecat's MinWordsInterruptionStrategy(min_words=3) and
    # LiveKit's min_interruption_words.
    MIN_BARGE_IN_PARTIAL_WORDS = 3
    HALLUCINATION_MIN_CHARS = 41
    EARLY_DUPLICATE_WINDOW_SECS = 1.5
    EARLY_DUPLICATE_MIN_CHARS = 5
    EARLY_DUPLICATE_RATIO = 0.58
    CONTINUATION_WINDOW_SECS = 3.0
    CONTINUATION_MAX_CHARS = 30
    # After a finished commit has already started a turn, Scribe often emits a
    # trailing crumb ("No.", "He", "Okay.") within tens of ms. CONTINUE-merging
    # those cancels the LLM for a frankenstein — IGNORE ultra-early crumbs;
    # later short barge-ins ("Stop.") still fall through to NEW_TURN.
    TRAILING_CRUMB_WINDOW_SECS = 0.4
    TRAILING_CRUMB_MAX_WORDS = 2

    async def on_partial(self, text: str, state: TurnState) -> PartialDecision:
        if not state.audio_playing or not text:
            return PartialDecision.IGNORE
        if self.suppresses_backchannel(text, state):
            logger.debug(
                "stt_partial_skipped",
                text_preview=text[:80],
                is_backchannel=True,
                audio_playing=state.audio_playing,
            )
            return PartialDecision.IGNORE
        is_noise = _is_noise(text)
        is_hesitation = _is_hesitation_only(text)
        is_echo = self.echo_verdict(text, state) if not is_noise else False
        # The min-words gate stays for blips ("Nice."). Commands the backchannel
        # list must not swallow ("stop", "para", "sí, pero…") cut TTS on the
        # partial, or they wait out endpointing next to the words we just dropped.
        if self.ignore_backchannels and _cuts_through_backchannels(text, state) and not is_noise and not is_echo:
            return PartialDecision.BARGE_IN
        too_short = len(text) < self.MIN_BARGE_IN_PARTIAL_CHARS or len(text.split()) < self.MIN_BARGE_IN_PARTIAL_WORDS
        if not is_noise and not is_hesitation and not is_echo and not too_short:
            return PartialDecision.BARGE_IN
        logger.debug(
            "stt_partial_skipped",
            text_preview=text[:80],
            too_short=too_short,
            is_noise=is_noise,
            is_hesitation=is_hesitation,
            is_echo=is_echo,
            audio_playing=state.audio_playing,
        )
        return PartialDecision.IGNORE

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
        if _is_noise(text):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="noise")
        if _is_garbage_commit(text):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="garbage")
        if _is_hesitation_only(text):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="hesitation")
        if _is_contentless_single_token(text) and not _has_cutoff_hold(state):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="contentless")
        # A long commit with zero preceding partials while nothing is playing is
        # almost always an STT hallucination on silence. Uses assistant_active
        # only — pending HOLD must not flip that flag (see TurnState.holding).
        # Also skip while HOLDing: the follow-up commit is the rest of an
        # incomplete utterance (often arrives with few/no partials after a
        # thinking pause) and must reach the hold_merge / hold_refinement path.
        if (
            state.partials_since_last_commit == 0
            and len(text) >= self.HALLUCINATION_MIN_CHARS
            and not state.assistant_active
            and not state.holding
        ):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="hallucination")
        if self.echo_verdict(text, state, arm=True):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="echo")
        if _is_unvoiced_hallucination(text, state):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="hallucination_no_vad")
        if self.suppresses_backchannel(text, state) and not state.assistant_asked:
            # A partial "sí" still does not cut the line; a committed one after a question is the answer.
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="backchannel")
        # Pending HOLD: STT often re-commits a longer form of the same fragment.
        # Mid-turn "refinement" IGNORE would freeze the held text until timeout —
        # re-HOLD with the updated utterance instead (session trusts decision.text).
        # Do NOT glue every non-refinement onto the held fragment — a separate
        # utterance ("stop", a new question) must supersede the hold.
        if state.holding and state.active_user_text:
            if _is_same_user_utterance_refinement(state.active_user_text, text):
                better = text if len(text.strip()) >= len(state.active_user_text.strip()) else state.active_user_text
                return CommitDecision(action=CommitAction.HOLD, text=better, reason="hold_refinement")
            # Same gates as mid-turn VAD-split continuation — but still refuse
            # to glue a self-contained utterance ("stop", a short new question).
            if (
                state.seconds_since_last_commit < self.CONTINUATION_WINDOW_SECS
                and len(text) < self.CONTINUATION_MAX_CHARS
                and not _looks_like_fresh_hold_utterance(text)
            ):
                combined = _join_held(state.active_user_text.rstrip(", "), text)
                return CommitDecision(action=CommitAction.HOLD, text=combined, reason="hold_merge")
            # Supersede = start the turn NOW, but never DROP the held fragment:
            # it is speech the user actually said and was never answered. STT
            # capitalizes every committed segment, so a mid-thought
            # continuation after a forced/VAD split ("…thinking about" +
            # "Something.") systematically looks "fresh" — discarding the
            # fragment here loses half the utterance. Prepending is right for
            # true supersedes too ("what's the weather… actually tell me a
            # joke" reads as a natural self-correction).
            return CommitDecision(
                action=CommitAction.NEW_TURN,
                text=_join_held(state.active_user_text, text),
                reason="hold_supersede",
            )
        if state.assistant_active and state.active_user_text:
            if _is_same_user_utterance_refinement(state.active_user_text, text):
                return CommitDecision(action=CommitAction.IGNORE, text=text, reason="refinement")
            # Very soon after turn start, VAD often double-fires near-identical commits.
            if state.seconds_since_turn_start < self.EARLY_DUPLICATE_WINDOW_SECS:
                a, b = _normalize_echo(state.active_user_text), _normalize_echo(text)
                if (
                    min(len(a), len(b)) >= self.EARLY_DUPLICATE_MIN_CHARS
                    and SequenceMatcher(None, a, b).ratio() >= self.EARLY_DUPLICATE_RATIO
                ):
                    return CommitDecision(action=CommitAction.IGNORE, text=text, reason="early_duplicate")
            # VAD split a single utterance into two fast commits (e.g. "Hola, ¿qué tal" + "estás?").
            # Combine and restart the turn instead of treating the fragment as a new query.
            if (
                state.seconds_since_last_commit < self.CONTINUATION_WINDOW_SECS
                and len(text) < self.CONTINUATION_MAX_CHARS
            ):
                # Active already looks finished + trailer looks like its own
                # utterance → not a VAD mid-phrase split. Ultra-early crumbs
                # are STT ghosts (live: "…killer." then "No." at +55ms);
                # anything later is a real short barge-in → NEW_TURN below.
                if _looks_like_finished_utterance(state.active_user_text) and _looks_like_fresh_hold_utterance(text):
                    words = _WORD_RE.findall(text)
                    if (
                        state.seconds_since_last_commit < self.TRAILING_CRUMB_WINDOW_SECS
                        and len(words) <= self.TRAILING_CRUMB_MAX_WORDS
                    ):
                        # Question-final trailers after a finished active are usually
                        # VAD splits ("¿qué tal?" + "estás?"), not Scribe ghosts
                        # ("…killer." + "No."). Ghost crumbs are statement/ack-shaped.
                        if text.rstrip().endswith(("?", "？")):
                            combined = state.active_user_text.rstrip(", ") + " " + text
                            return CommitDecision(
                                action=CommitAction.CONTINUE_TURN,
                                text=combined,
                                reason="continuation",
                            )
                        return CommitDecision(
                            action=CommitAction.IGNORE,
                            text=text,
                            reason="trailing_crumb",
                        )
                else:
                    combined = state.active_user_text.rstrip(", ") + " " + text
                    return CommitDecision(
                        action=CommitAction.CONTINUE_TURN,
                        text=combined,
                        reason="continuation",
                    )
        return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="new_turn")


class RawTurnDetector(TurnDetector):
    """No filtering at all — a debugging detector.

    Every committed transcript starts a NEW_TURN and every non-empty partial
    during playback barges in. None of the silence/noise/echo/refinement
    heuristics run, so you see exactly what STT emits (including the agent's
    own speech leaking back through the mic). Never use in production:
    without echo suppression an open-speaker setup will happily talk to
    itself in a loop — which is precisely what this mode makes visible.

    Opt-in: ``resolve_turn_detector("raw")`` or the playground dropdown.
    """

    async def on_partial(self, text: str, state: TurnState) -> PartialDecision:
        if state.audio_playing and text:
            return PartialDecision.BARGE_IN
        return PartialDecision.IGNORE

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:  # noqa: ARG002
        return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="raw")


class ProviderTurnDetector(TurnDetector):
    """Trust the STT / realtime provider's endpointing.

    Use when ElevenLabs Scribe VAD commits, Deepgram Flux, AssemblyAI, OpenAI
    ``semantic_vad``, or similar already decide turn boundaries. We only drop
    obvious noise/garbage (and assistant echo while speaking) — no heuristic
    continuation merging that fights the provider.

    An explicit mid-word cutoff waits briefly for the rest of the word.
    ``hold_unfinished_secs`` (default off) additionally HOLDs a commit that ends on a
    trailing EN/ES conjunction, preposition, determiner, or filler and merges
    the follow-up. It does not fire while the assistant is speaking: a HOLD
    during playback is deferred and would swallow "sí, pero…". A resumed
    unheard turn is a separate decision and belongs on commits this method
    still returns as ``NEW_TURN``.

    Opt-in: ``resolve_turn_detector("provider")`` or
    ``VoiceSession(..., turn_detector=ProviderTurnDetector())``.
    """

    def __init__(self, *, hold_unfinished_secs: float | None = None) -> None:
        # Keyword-only so a resumed-merge window can sit beside this without
        # shifting arguments. The two decisions stay independent.
        if hold_unfinished_secs is None:
            self.hold_unfinished_secs: float | None = None
            return
        self.hold_unfinished_secs = _validate_positive_seconds("hold_unfinished_secs", hold_unfinished_secs)

    def _continues_open_hold(self, text: str, state: TurnState) -> bool:
        """A one-word function-word follow-up ("the", "eh") belongs to the hold.

        Those tokens are otherwise dropped as contentless or hesitation, which
        is right for a ghost "the" after a finished turn and wrong once a
        phrase is already open ("I need it for" + "the").
        """
        if _has_cutoff_hold(state) and _is_contentless_single_token(text):
            return True
        if self.hold_unfinished_secs is None or not state.holding or not state.active_user_text:
            return False
        words = _normalize_spoken(text).split()
        return len(words) == 1 and words[0] in _UNFINISHED_TRAILING

    def _unfinished_decision(self, text: str, state: TurnState) -> CommitDecision | None:
        """HOLD an open phrase, or merge it with the commit that follows.

        Returns None when the commit should keep the caller's normal action
        (a new turn, or a resumed merge decided by another knob).
        """
        held = state.active_user_text if state.holding else ""
        # Flux can commit a clipped word even when its eager prediction
        # looked complete. Keep it together with its continuation, including
        # cumulative revisions, without enabling lexical holds by default.
        cutoff_hold = _has_cutoff_hold(state)
        if (
            not state.assistant_active
            and not state.audio_playing
            and (_ends_in_cut_off_word(text) or (cutoff_hold and _is_contentless_single_token(text)))
        ):
            return CommitDecision(
                action=CommitAction.HOLD,
                text=_merge_cumulative(held, text) if held else text,
                reason="cut_off_word",
                hold_timeout_secs=self.hold_unfinished_secs or _CUT_OFF_HOLD_SECS,
            )
        if self.hold_unfinished_secs is None and not cutoff_hold:
            return None
        if held:
            merged = _merge_cumulative(held, text)
            # Re-HOLD during playback would defer the interrupt. A follow-up
            # that arrives over the assistant starts the merged turn now.
            if state.assistant_active or state.audio_playing:
                return CommitDecision(action=CommitAction.NEW_TURN, text=merged, reason="unfinished_merge")
            if self.hold_unfinished_secs is not None and _ends_unfinished(merged) and not _is_interrupt_command(text):
                return CommitDecision(
                    action=CommitAction.HOLD,
                    text=merged,
                    reason="unfinished_merge",
                    hold_timeout_secs=self.hold_unfinished_secs,
                )
            return CommitDecision(action=CommitAction.NEW_TURN, text=merged, reason="unfinished_merge")
        if state.assistant_active or state.audio_playing:
            return None
        if _is_interrupt_command(text) or not _ends_unfinished(text):
            return None
        return CommitDecision(
            action=CommitAction.HOLD,
            text=text,
            reason="unfinished",
            hold_timeout_secs=self.hold_unfinished_secs,
        )

    async def on_partial(self, text: str, state: TurnState) -> PartialDecision:
        # Provider already endpointed; partials are captions only unless clearly
        # a barge-in while audio is playing.
        if not state.audio_playing or not text:
            return PartialDecision.IGNORE
        if self.suppresses_backchannel(text, state):
            return PartialDecision.IGNORE
        if _is_noise(text) or _is_garbage_commit(text) or _is_hesitation_only(text):
            return PartialDecision.IGNORE
        if self.echo_verdict(text, state):
            return PartialDecision.IGNORE
        if self.ignore_backchannels and _cuts_through_backchannels(text, state):
            return PartialDecision.BARGE_IN
        # Same min-words gate as HeuristicTurnDetector: one short partial while
        # the assistant is speaking is more often a mic blip than a barge-in.
        if len(text.strip()) < 4 or len(text.split()) < HeuristicTurnDetector.MIN_BARGE_IN_PARTIAL_WORDS:
            return PartialDecision.IGNORE
        return PartialDecision.BARGE_IN

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
        if _is_noise(text):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="noise")
        if _is_garbage_commit(text):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="garbage")
        continuing = self._continues_open_hold(text, state)
        if _is_hesitation_only(text) and not continuing:
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="hesitation")
        if _is_contentless_single_token(text) and not continuing:
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="contentless")
        if self.echo_verdict(text, state, arm=True):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="echo")
        if _is_unvoiced_hallucination(text, state):
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="hallucination_no_vad")
        if self.suppresses_backchannel(text, state) and not state.assistant_asked:
            # A partial "sí" still does not cut the line; a committed one after a question is the answer.
            return CommitDecision(action=CommitAction.IGNORE, text=text, reason="backchannel")
        # Unfinished HOLD before the final NEW_TURN. A resumed-merge check
        # belongs between these two: it only applies to commits that would
        # otherwise start a turn, and it must not see a backchannel.
        unfinished = self._unfinished_decision(text, state)
        if unfinished is not None:
            return unfinished
        return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="provider")


class LexicalTurnDetector(HeuristicTurnDetector):
    """Heuristic + optional zero-dep text EOU (punctuation / dangling tokens).

    Not a substitute for audio Smart Turn. Useful when you want HOLD on
    obviously unfinished transcripts without installing ``timbal[voice]``.

    On a fresh (idle) commit that scores incomplete → :attr:`CommitAction.HOLD`.
    On a follow-up while holding / mid-turn with an incomplete active fragment →
    :attr:`CommitAction.CONTINUE_TURN`.
    """

    completion_threshold: float = 0.5
    CONTINUATION_WINDOW_SECS_LEXICAL = 6.0
    DEFAULT_HOLD_TIMEOUT_SECS = 1.5

    def __init__(self, text_eou: TextEouPredictor | None = None) -> None:
        self.text_eou = text_eou or PunctuationEouPredictor()

    async def start(self, config: AudioInputConfig) -> None:  # noqa: ARG002
        await self.text_eou.start()

    async def close(self) -> None:
        await self.text_eou.close()

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
        decision = await super().on_committed(text, state)
        if decision.action is CommitAction.IGNORE:
            return decision
        if decision.action is CommitAction.CONTINUE_TURN:
            return decision
        # Parent already replaced the held fragment with a distinct utterance
        # ("stop", a new question). Do not re-HOLD just because state.holding
        # is still true — that defers the supersede until the old timer fires.
        if decision.reason == "hold_supersede":
            return decision

        candidate = decision.text or text

        # Parent glued a short non-refinement onto the held fragment (hold_merge).
        # If the new commit alone looks complete and isn't a function-word
        # continuation ("the weather…"), drop the held fragment — otherwise
        # "stop" / a short new question becomes garbled user text.
        if (
            state.holding
            and decision.action is CommitAction.HOLD
            and decision.reason == "hold_merge"
            and _looks_like_fresh_hold_utterance(text)
        ):
            p_new = await self.text_eou.predict_eou(text)
            if p_new >= self.completion_threshold:
                # Start now, but keep the held fragment (see the parent's
                # hold_supersede: never drop transcribed user speech).
                return CommitDecision(
                    action=CommitAction.NEW_TURN,
                    text=_join_held(state.active_user_text, text),
                    reason="lexical_hold_supersede",
                )

        # Parent HOLD (hold_refinement / hold_merge): re-score the updated
        # utterance — it may now look complete. Only enter on HOLD decisions;
        # ``state.holding`` alone must not override a parent NEW_TURN.
        if decision.action is CommitAction.HOLD:
            p = await self.text_eou.predict_eou(candidate)
            if p < self.completion_threshold:
                return CommitDecision(
                    action=CommitAction.HOLD,
                    text=candidate,
                    reason="lexical_hold" if not state.holding else "lexical_hold_update",
                    hold_timeout_secs=self.DEFAULT_HOLD_TIMEOUT_SECS,
                )
            return CommitDecision(
                action=CommitAction.NEW_TURN,
                text=candidate,
                reason="lexical_hold_complete",
            )

        # Mid-turn incomplete fragment + new commit → merge (same as old semantic path).
        if state.assistant_active and state.active_user_text:
            if state.seconds_since_last_commit < self.CONTINUATION_WINDOW_SECS_LEXICAL:
                p_active = await self.text_eou.predict_eou(state.active_user_text)
                if p_active < self.completion_threshold:
                    combined = state.active_user_text.rstrip(", ") + " " + text
                    return CommitDecision(
                        action=CommitAction.CONTINUE_TURN,
                        text=combined,
                        reason="lexical_continuation",
                    )
            return decision

        # Idle: hold if this commit itself looks incomplete.
        p = await self.text_eou.predict_eou(candidate)
        if p < self.completion_threshold:
            return CommitDecision(
                action=CommitAction.HOLD,
                text=candidate,
                reason="lexical_hold",
                hold_timeout_secs=self.DEFAULT_HOLD_TIMEOUT_SECS,
            )
        return decision


# Back-compat alias from the short-lived Phase-1a name.
SemanticTurnDetector = LexicalTurnDetector


class LocalAudioTurnDetector(HeuristicTurnDetector):
    """Local audio EOU (Pipecat Smart Turn / LiveKit v1-mini shaped).

    Buffers mic PCM via :meth:`push_audio`. On each STT commit, after the usual
    noise/echo filters, scores the recent audio window with an injected
    :class:`~timbal.voice.eou.AudioEouModel`. Incomplete → :attr:`CommitAction.HOLD`
    (session debounce); complete → :attr:`CommitAction.NEW_TURN`.

    Without an ``audio_eou`` model this degrades to :class:`HeuristicTurnDetector`
    (no HOLD) so opting into ``"local"`` without ``timbal[voice]`` never breaks.
    """

    completion_threshold: float = 0.5
    # Grace window after an incomplete-scored commit before the fragment runs
    # anyway. Reference points: LiveKit's max_endpointing_delay is 6.0s of
    # *total* silence when their EOU model says "not done"; Pipecat's
    # smart-turn fallback (stop_secs) is 3.0s of continued silence. The HOLD
    # only arms after the STT VAD silence (~1.2s with the server default), so
    # 3.0s here gives ~4.2s total — between the two. This is also the full
    # price of a *wrong* "incomplete" score (e.g. Smart Turn on a bare
    # "Thank you."), and no re-score can rescue those mid-hold: the backend
    # trims trailing silence before scoring, so waiting longer reproduces the
    # same window and the same score.
    DEFAULT_HOLD_TIMEOUT_SECS = 3.0
    # Confidence tier for the HOLD (LiveKit's min/max endpointing delay shape,
    # with the transcript as the confidence signal): when the audio model says
    # "incomplete" but the text looks finished (terminal punctuation — Smart
    # Turn systematically under-scores short closers like "Thank you." /
    # "I am David." / "Quite good."), the hold shrinks to this. Both-signals-
    # incomplete keeps the full timeout.
    #
    # Was 0.35 on the reasoning that a second tax on top of the endpointer's
    # ~0.5-3s felt like dead air. Swept properly once dead air became
    # measurable (benchmarks/voice/sweep.py), across 0.35/0.8/1.2/2.0/3.0 and
    # then 0.35 vs 1.2 over 684 runs of the full suite on all three STT
    # backends under `local`: correctness 84% -> 92%, with every scenario this
    # tier exists to protect — closers, all four barge-ins, short answers —
    # unchanged at 100%. The intuition was half right: holding longer does cost
    # dead air, but only in the tail (p95 1969 -> 2683ms) because the tier fires
    # on a minority of turns. The median does not move (831 -> 842ms), which is
    # why 0.35 read as free and was never re-examined.
    #
    # 3.0 scores higher still on pause merges (90% vs 81%) and is not worth it:
    # p95 dead air goes to 3617ms and `support_pause_short` starts failing.
    #
    # Re-measured once the replay harness was found to tear down mid-hold — its
    # quiescence window was shorter than this timeout, so any hold that outlived it
    # scored as the product losing a turn, which biased every number above toward
    # shorter holds. The conclusion survives the correction, but 2.0 deserved the
    # look: at 52 runs a value it read as a free win (88% against 83% for 16ms at
    # the median) and did not replicate at 156 — 85% against 82%, four runs inside
    # one standard deviation, while p95 dead air went 1791 -> 3204ms.
    #
    # What the per-scenario split suggests is that no single value is right, since
    # five scenarios improve and five regress: `banking_digits_pause` wants 2.0
    # (67% -> 100%), `support_pause_short` wants 1.2 (100% -> 83%). A tier keyed on
    # something other than text completeness is the interesting direction, not
    # another sweep of this constant.
    TEXT_COMPLETE_HOLD_TIMEOUT_SECS = 1.2
    # The tier needs *confidently* finished text (terminal punctuation scores
    # P_TERMINAL=0.95), not the predictor's complete-leaning neutral (0.60) —
    # unpunctuated text must not shorten the hold.
    TEXT_COMPLETE_TIER_THRESHOLD = 0.9
    # Inverse tier: audio says complete but text looks mid-thought (hedges
    # score P_HEDGE=0.2, dangling/continuing ~0.15). Don't NEW_TURN — short
    # HOLD so a continuation ("…tell me a story") can merge. Neutral (0.60)
    # must NOT trigger this, or every unpunctuated complete fires a hold.
    TEXT_INCOMPLETE_TIER_THRESHOLD = 0.4
    TEXT_INCOMPLETE_HOLD_TIMEOUT_SECS = _CUT_OFF_HOLD_SECS
    # The model consumes the last 8s of *speech*; the EOU backend trims the
    # trailing silence (STT commit debounce, hold pauses) before scoring, so
    # buffer extra raw PCM to keep a full 8s of signal after the trim.
    # 12s of 16kHz PCM16 is ~384KB per session. The window also starts afresh at
    # every turn the session takes (:meth:`caller_turn_taken`), as in Pipecat.
    AUDIO_WINDOW_SECS = 12.0

    def __init__(
        self,
        audio_eou: AudioEouModel | None = None,
        *,
        completion_threshold: float | None = None,
        hold_timeout_secs: float | None = None,
        text_complete_hold_timeout_secs: float | None = None,
        text_incomplete_hold_timeout_secs: float | None = None,
        fallback_text_eou: TextEouPredictor | None = None,
    ) -> None:
        self.audio_eou = audio_eou
        if completion_threshold is not None:
            self.completion_threshold = completion_threshold
        self.hold_timeout_secs = hold_timeout_secs if hold_timeout_secs is not None else self.DEFAULT_HOLD_TIMEOUT_SECS
        self.text_complete_hold_timeout_secs = (
            text_complete_hold_timeout_secs
            if text_complete_hold_timeout_secs is not None
            else self.TEXT_COMPLETE_HOLD_TIMEOUT_SECS
        )
        self.text_incomplete_hold_timeout_secs = (
            text_incomplete_hold_timeout_secs
            if text_incomplete_hold_timeout_secs is not None
            else self.TEXT_INCOMPLETE_HOLD_TIMEOUT_SECS
        )
        # Used when the buffered PCM is too short to score, and as the text
        # confidence signal for both HOLD tiers (complete-text shortens;
        # incomplete-text delays an audio-complete commit). Default is the
        # zero-dep lexical baseline; ``resolve_turn_detector("local")`` injects
        # Namo when ``timbal[voice]`` is installed.
        self.fallback_text_eou = fallback_text_eou or PunctuationEouPredictor()
        # Namo under-scores many finished questions (~0.0 on "How are you?" /
        # "What's two plus two?"). Lexical gate corroborates so we only pay the
        # incomplete-text tax when both agree the user is mid-thought.
        self._lexical_gate = PunctuationEouPredictor()
        self._sample_rate = 16_000
        self._pcm: deque[bytes] = deque()
        self._pcm_bytes = 0
        self._max_pcm_bytes = 0
        # Stream positions in bytes pushed since start(): the end of the newest chunk,
        # and where the caller's current turn (the scored window) starts.
        self._pcm_end = 0
        self._turn_start = 0
        self._endpoint_score: tuple[AudioEouModel, tuple[bytes, float]] | None = None

    async def effective_text_eou(self, text: str) -> float:
        """``P(complete)`` for HOLD tiers / VAD delay — Namo with lexical rescue.

        Namo under-scores many finished questions (~0.0 on "How are you?").
        Only lift the score when the lexical baseline is *confidently* complete
        (terminal punct ≥ :attr:`TEXT_COMPLETE_TIER_THRESHOLD`) — a blunt
        ``max(namo, lexical)`` would also promote neutral unpunctuated
        mid-thoughts (lexical ~0.60) over the incomplete tier and neuter Namo.
        """
        p = await self.fallback_text_eou.predict_eou(text)
        if isinstance(self.fallback_text_eou, PunctuationEouPredictor):
            return p
        p_lex = await self._lexical_gate.predict_eou(text)
        if p_lex >= self.TEXT_COMPLETE_TIER_THRESHOLD:
            return max(p, p_lex)
        return p

    async def start(self, config: AudioInputConfig) -> None:
        self._sample_rate = int(getattr(config, "sample_rate", None) or 16_000)
        # PCM16 mono: 2 bytes/sample.
        self._max_pcm_bytes = int(self._sample_rate * 2 * self.AUDIO_WINDOW_SECS)
        self._reset_pcm()
        if self.audio_eou is not None:
            await self.audio_eou.start(sample_rate=self._sample_rate)
        await self.fallback_text_eou.start()

    async def close(self) -> None:
        if self.audio_eou is not None:
            await self.audio_eou.close()
        await self.fallback_text_eou.close()
        self._reset_pcm()

    def _reset_pcm(self) -> None:
        self._pcm.clear()
        self._pcm_bytes = 0
        self._pcm_end = self._turn_start = 0
        self._endpoint_score = None

    def clone(self) -> LocalAudioTurnDetector:
        """Fresh PCM buffer per session; the ``audio_eou`` model stays shared."""
        cloned = type(self)(
            audio_eou=self.audio_eou,
            completion_threshold=self.completion_threshold,
            hold_timeout_secs=self.hold_timeout_secs,
            text_complete_hold_timeout_secs=self.text_complete_hold_timeout_secs,
            text_incomplete_hold_timeout_secs=self.text_incomplete_hold_timeout_secs,
            fallback_text_eou=self.fallback_text_eou,
        )
        # The constructor does not take this. copy.copy on the base class keeps
        # an instance override; this rebuild must do the same.
        cloned.ignore_backchannels = self.ignore_backchannels
        return cloned

    def push_audio(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._pcm.append(chunk)
        self._pcm_bytes += len(chunk)
        self._pcm_end += len(chunk)
        while self._pcm_bytes > self._max_pcm_bytes and self._pcm:
            dropped = self._pcm.popleft()
            self._pcm_bytes -= len(dropped)

    def caller_turn_taken(self) -> None:
        """Score the next turn on its own audio, as Pipecat does.

        Smart Turn was trained on one utterance left-padded with silence. With the
        caller's previous line still in the window it reads a short finished reply
        as unfinished: "Do you open on Sundays?" scores 0.92 alone and 0.47 with
        the line before it 3s earlier, "Obriu els diumenges?" 0.51 and 0.08. Under
        0.5 the turn is held for 1.2s or more. A hold is not a taken turn, so a
        held fragment stays in the window with the words that finish it.
        """
        self._turn_start = self._pcm_end
        self._endpoint_score = None

    def _recent_pcm(self) -> bytes:
        """Mic audio of the caller's current turn: since the last take, at most the buffer."""
        if not self._pcm:
            return b""
        pcm = b"".join(self._pcm)
        skip = self._turn_start - (self._pcm_end - len(pcm))
        skip += skip & 1  # whole PCM16 samples, counted from the buffer's start
        return pcm[skip:] if skip > 0 else pcm

    async def score_recent_audio(self) -> float | None:
        """``P(complete)`` for the buffered mic window, or ``None``.

        The VAD endpointing fast path (:class:`~timbal.voice.endpointing.VadEndpointer`)
        calls this right after Silero detects speech-stop — before any STT
        commit exists. Returns ``None`` when there is no audio EOU model, not
        enough buffered signal (< ~0.5s), or inference fails; the endpointer
        then does nothing and the provider debounce commits as usual.
        """
        try:
            return await self._score_audio(endpoint=True)
        except Exception as e:
            logger.warning("audio_eou_predict_failed", error=str(e))
            return None

    async def _score_commit_audio(self) -> float | None:
        return await self._score_audio(endpoint=False)

    async def _score_audio(self, *, endpoint: bool) -> float | None:
        saved, self._endpoint_score = self._endpoint_score, None
        model = self.audio_eou
        if model is None:
            return None
        pcm = self._recent_pcm()
        if len(pcm) < self._sample_rate:  # < ~0.5s of PCM16
            return None

        # Only a concrete predictor can opt in. Wrappers may forward attributes and adjust the score.
        window = vars(type(model)).get("_smart_turn_window")
        if window is None or "predict_complete" in vars(model):
            return await model.predict_complete(pcm, sample_rate=self._sample_rate)

        start = self._turn_start
        previous = saved[1] if not endpoint and saved is not None and saved[0] is model else None
        result = await window(model, pcm, self._sample_rate, endpoint=endpoint, previous=previous)
        if endpoint and start == self._turn_start:
            self._endpoint_score = (model, result)
        return result[1]

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
        decision = await self._local_decision(text, state)
        # A provider final can end inside a word while the caller is still
        # speaking. Use the existing short hold as a floor, never shorten
        # an audio hold or let a streaming score release this fragment.
        if (
            decision.action in (CommitAction.NEW_TURN, CommitAction.HOLD)
            and not state.assistant_active
            and (_ends_in_cut_off_word(text) or (_has_cutoff_hold(state) and _is_contentless_single_token(text)))
        ):
            minimum = min(self.text_incomplete_hold_timeout_secs, self.hold_timeout_secs)
            if decision.action is CommitAction.HOLD and decision.hold_timeout_secs is None:
                return decision  # The session owns this timer.
            return CommitDecision(
                action=CommitAction.HOLD,
                text=decision.text or text,
                reason="cut_off_word",
                hold_timeout_secs=max(minimum, decision.hold_timeout_secs or 0.0),
            )
        return decision

    async def _local_decision(self, text: str, state: TurnState) -> CommitDecision:
        decision = await super().on_committed(text, state)
        if decision.action is CommitAction.IGNORE:
            return decision
        if decision.action is CommitAction.CONTINUE_TURN:
            return decision
        # Mid-reply barge-in the parent already classified as NEW_TURN (finished
        # active + fresh trailer past the crumb window). Do not rescore into HOLD
        # — session defers HOLD during TTS, which would mute the interrupt.
        if (
            decision.action is CommitAction.NEW_TURN
            and state.assistant_active
            and state.active_user_text
            and _looks_like_finished_utterance(state.active_user_text)
            and _looks_like_fresh_hold_utterance(text)
        ):
            return decision
        # Parent hold_merge of a self-contained commit → start the turn now
        # instead of re-holding, but keep the held fragment in the turn text
        # (never drop transcribed user speech; see parent hold_supersede).
        if (
            state.holding
            and decision.action is CommitAction.HOLD
            and decision.reason == "hold_merge"
            and _looks_like_fresh_hold_utterance(text)
        ):
            decision = CommitDecision(
                action=CommitAction.NEW_TURN,
                text=_join_held(state.active_user_text, text),
                reason="hold_supersede",
            )
        # The parent's continuation gates (<3s, <30 chars) are tuned for mid-turn
        # VAD splits. While HOLDing, the audio model has explicitly judged the
        # held fragment incomplete — a non-fresh follow-up is the rest of that
        # thought no matter its length or how long the user paused (the hold
        # window *is* the merge window). Merge and rescore the full utterance.
        if (
            state.holding
            and state.active_user_text
            and decision.reason == "hold_supersede"
            and self.audio_eou is not None
            and not _looks_like_fresh_hold_utterance(text)
        ):
            combined = _join_held(state.active_user_text.rstrip(", "), text)
            decision = CommitDecision(action=CommitAction.HOLD, text=combined, reason="hold_merge")
        # Distinct utterance already replaced the hold — start immediately even
        # if the audio EOU still scores the previous window as incomplete.
        if decision.reason == "hold_supersede":
            return decision
        if self.audio_eou is None:
            return decision
        # Score fresh turns and hold updates (parent may HOLD a refined fragment).
        if decision.action not in (CommitAction.NEW_TURN, CommitAction.HOLD):
            return decision
        candidate = decision.text or text
        try:
            p = await self._score_commit_audio()
        except Exception as e:
            logger.warning("audio_eou_predict_failed", error=str(e))
            return decision
        if p is None:  # < ~0.5s of audio — not enough signal
            # Parent HOLD stands; but don't let a NEW_TURN through unchecked —
            # score the text lexically so an incomplete fast commit still HOLDs.
            if decision.action is not CommitAction.NEW_TURN:
                return decision
            p_text = await self.effective_text_eou(candidate)
            if p_text >= self.completion_threshold:
                return decision
            return CommitDecision(
                action=CommitAction.HOLD,
                text=candidate,
                reason="audio_short_lexical_hold",
                hold_timeout_secs=self.hold_timeout_secs,
            )
        # INFO on purpose: the score is the whole point of "local" mode and
        # fires at most once per STT commit — without it there is no way to
        # tell "model said complete" apart from "hold expired" in server logs.
        logger.info(
            "audio_eou_score",
            p=round(p, 3),
            threshold=self.completion_threshold,
            complete=p >= self.completion_threshold,
            text_preview=candidate[:80],
        )
        if p >= self.completion_threshold:
            # Inverse tier (see TEXT_INCOMPLETE_HOLD_TIMEOUT_SECS): audio says
            # done but the transcript looks mid-thought — hold short so a
            # continuation can merge. Never overrule into IGNORE; just delay.
            try:
                p_text = await self.effective_text_eou(candidate)
            except Exception as e:
                logger.warning("text_eou_predict_failed", error=str(e))
                p_text = None
            if p_text is not None and p_text < self.TEXT_INCOMPLETE_TIER_THRESHOLD:
                # Mid-agent barge-in that looks incomplete still merges via
                # CONTINUE rather than parking a HOLD over the reply — but not
                # onto a finished active + fresh trailer (STT crumb / barge-in).
                if (
                    state.active_user_text
                    and state.assistant_active
                    and not (
                        _looks_like_finished_utterance(state.active_user_text)
                        and _looks_like_fresh_hold_utterance(text)
                    )
                ):
                    combined = state.active_user_text.rstrip(", ") + " " + text
                    return CommitDecision(
                        action=CommitAction.CONTINUE_TURN,
                        text=combined,
                        reason="audio_complete_text_incomplete_continue",
                    )
                return CommitDecision(
                    action=CommitAction.HOLD,
                    text=candidate,
                    reason="audio_complete_text_incomplete",
                    hold_timeout_secs=min(self.text_incomplete_hold_timeout_secs, self.hold_timeout_secs),
                )
            if _ends_with_correction_marker(candidate):
                # Both signals say finished and both are right about the sentence; the
                # marker says the speaker is not. Held on the short tier because a
                # correction follows within a few hundred ms by nature — measured at
                # ~300ms — so the long hold buys nothing and would cost 3s whenever
                # the marker misleads.
                return CommitDecision(
                    action=CommitAction.HOLD,
                    text=candidate,
                    reason="trailing_correction_marker",
                    hold_timeout_secs=min(self.text_incomplete_hold_timeout_secs, self.hold_timeout_secs),
                )
            return CommitDecision(
                action=CommitAction.NEW_TURN,
                text=candidate,
                reason="audio_complete" if state.holding else (decision.reason or "new_turn"),
            )
        # Incomplete: mid-agent-turn → merge+restart; else HOLD (session debounce).
        # Skip merge when the active turn already looks finished and the trailer
        # is a fresh utterance — Heuristic's trailing_crumb / NEW_TURN path.
        if (
            state.active_user_text
            and state.assistant_active
            and not (_looks_like_finished_utterance(state.active_user_text) and _looks_like_fresh_hold_utterance(text))
        ):
            combined = state.active_user_text.rstrip(", ") + " " + text
            return CommitDecision(
                action=CommitAction.CONTINUE_TURN,
                text=combined,
                reason="audio_continuation",
            )
        # Confidence tier (see TEXT_COMPLETE_HOLD_TIMEOUT_SECS): a transcript
        # that reads finished disagrees with the audio score — hold, but short.
        timeout = self.hold_timeout_secs
        reason = "audio_hold"
        try:
            p_text = await self.effective_text_eou(candidate)
        except Exception as e:
            logger.warning("text_eou_predict_failed", error=str(e))
            p_text = None
        if p_text is not None and p_text >= self.TEXT_COMPLETE_TIER_THRESHOLD:
            timeout = min(self.text_complete_hold_timeout_secs, self.hold_timeout_secs)
            reason = "audio_hold_text_complete"
        logger.debug(
            "audio_hold_tier",
            p_audio=round(p, 3),
            p_text=None if p_text is None else round(p_text, 3),
            timeout_secs=timeout,
            reason=reason,
            text_preview=candidate[:60],
        )
        return CommitDecision(
            action=CommitAction.HOLD,
            text=candidate,
            reason=reason,
            hold_timeout_secs=timeout,
        )


@dataclass
class _StreamingCommit:
    fired: float | None  # the score that ended this commit's pause, until read


_STREAMING_COMMIT: contextvars.ContextVar[_StreamingCommit | None] = contextvars.ContextVar(
    "timbal_streaming_commit", default=None
)


class StreamingAudioTurnDetector(LocalAudioTurnDetector):
    """turn-1-mini read while the pause grows, instead of Smart Turn scored once (``turn_detector="local_streaming"``).

    Prototype, off unless named. :class:`~timbal.voice.turn_mini.TurnMiniStream` hears every mic chunk and can be read
    at any time. The VAD endpointer (:meth:`~timbal.voice.endpointing.VadEndpointer.attach_anytime`) reads it every
    :attr:`anytime_poll_secs` once the caller stops, and commits at the first reading above
    :attr:`completion_threshold` once the pause has lasted :attr:`anytime_min_silence_secs`, or at
    :attr:`anytime_max_silence_secs` without one. The commit is then decided as in :class:`LocalAudioTurnDetector`, on
    the score that ended the pause, with two shorter holds. A hold the audio called unfinished, on a transcript that does
    not read mid-thought and is not a number being dictated, ends as soon as a later reading crosses the threshold
    (``CommitDecision.release_on_audio_eou``) while the caller stays quiet.

    Pauses the stream reads ignore the endpointer's delay map (``min_delay_secs`` / ``max_delay_secs``); its text and
    patience floors still apply. They are the endpointer's, for the commits it forces: a commit the provider made by
    itself is decided on the stream's reading when it arrives, as ``local`` decides it on Smart Turn's.

    Defaults were picked on LiveKit's eot-bench (English and Spanish) with Scribe live text, one setting for both
    languages: 4.7% / 4.8% of mid-turn pauses cut, mean wait 1094 / 881 ms, against 6.7% / 9.2% and 1291 / 882 ms for
    Smart Turn scored once as shipped. Without the model (no ``timbal[voice]``, a failed load) the detector decides on
    the text, like ``local`` without Smart Turn.
    """

    completion_threshold: float = 0.55
    DEFAULT_HOLD_TIMEOUT_SECS = 2.25
    TEXT_COMPLETE_HOLD_TIMEOUT_SECS = 0.8
    ANYTIME_MIN_SILENCE_SECS = 0.5
    """The endpointer forces no commit before this much silence, however sure the model is: 0.5s left 4.7% of
    eot-bench's English pauses cut; ending sooner is where the cut-offs come from. (A commit the provider makes by
    itself is decided when it arrives.)"""
    ANYTIME_MAX_SILENCE_SECS = 1.0
    """Commit anyway after this much silence; the hold tiers decide from there."""
    ANYTIME_POLL_SECS = 0.08
    """How often a pause is read (each read is one model step, about 2.4 ms of CPU)."""
    streams_audio_eou = True

    def __init__(
        self,
        audio_eou: AudioEouModel | None = None,
        *,
        anytime_min_silence_secs: float | None = None,
        anytime_max_silence_secs: float | None = None,
        anytime_poll_secs: float | None = None,
        **kwargs: Any,
    ) -> None:
        if audio_eou is not None and not callable(getattr(audio_eou, "stream", None)):
            raise TypeError(
                f"StreamingAudioTurnDetector needs a streaming model with .stream(sample_rate) (turn-1-mini), "
                f"not {type(audio_eou).__name__}; use LocalAudioTurnDetector for a window scorer"
            )
        super().__init__(audio_eou=audio_eou, **kwargs)
        # What the detector was built with. ``audio_eou`` is this instance's working copy: start() clears it when the
        # model cannot load, and that must not reach the sessions cloned from it later (warmup starts the configured
        # instance itself).
        self._configured_audio_eou = audio_eou
        self._text_memo: tuple[str, float] | None = None
        self.anytime_min_silence_secs = (
            anytime_min_silence_secs if anytime_min_silence_secs is not None else self.ANYTIME_MIN_SILENCE_SECS
        )
        self.anytime_max_silence_secs = (
            anytime_max_silence_secs if anytime_max_silence_secs is not None else self.ANYTIME_MAX_SILENCE_SECS
        )
        self.anytime_poll_secs = anytime_poll_secs if anytime_poll_secs is not None else self.ANYTIME_POLL_SECS
        self._stream: Any = None

    @property
    def anytime_threshold(self) -> float:
        return self.completion_threshold

    def clone(self) -> StreamingAudioTurnDetector:
        cloned = type(self)(
            audio_eou=self._configured_audio_eou,
            anytime_min_silence_secs=self.anytime_min_silence_secs,
            anytime_max_silence_secs=self.anytime_max_silence_secs,
            anytime_poll_secs=self.anytime_poll_secs,
            completion_threshold=self.completion_threshold,
            hold_timeout_secs=self.hold_timeout_secs,
            text_complete_hold_timeout_secs=self.text_complete_hold_timeout_secs,
            text_incomplete_hold_timeout_secs=self.text_incomplete_hold_timeout_secs,
            fallback_text_eou=self.fallback_text_eou,
        )
        cloned.ignore_backchannels = self.ignore_backchannels
        return cloned

    async def start(self, config: AudioInputConfig) -> None:
        model, self.audio_eou = self._configured_audio_eou, None
        # Audio settings and the text model, exactly as ``local`` (a text model that fails raises as it does there).
        await super().start(config)
        if model is None:
            return
        try:
            await model.start(sample_rate=self._sample_rate)
            stream = model.stream(self._sample_rate)
        except Exception as e:
            # A model that cannot load must not take the call down: decide on the text instead.
            logger.warning("turn_mini_unavailable", error=str(e))
            return
        self.audio_eou, self._stream = model, stream

    async def close(self) -> None:
        stream, self._stream = self._stream, None
        try:
            if stream is not None:
                await stream.close()
        finally:
            await super().close()

    async def effective_text_eou(self, text: str) -> float:
        # One entry: a commit's decision asks twice for the same transcript (the base tiers, then the release).
        memo = self._text_memo
        if memo is not None and memo[0] == text:
            return memo[1]
        p = await super().effective_text_eou(text)
        self._text_memo = (text, p)
        return p

    def push_audio(self, chunk: bytes) -> None:
        # Not the base class's window buffer: every score here comes from the stream.
        if self._stream is not None and chunk:
            self._stream.push(chunk)

    def caller_turn_taken(self) -> None:
        super().caller_turn_taken()
        self.anytime_clear()

    async def anytime_score(self) -> float | None:
        """The model's ``P(end of turn)`` now, or ``None`` when it is not running."""
        if self._stream is None:
            return None
        return await self._stream.score_now()

    def anytime_fired(self, p: float) -> None:
        """The endpointer ended a pause on ``p``: the commit it sent is decided on that score."""
        if self._stream is not None:
            self._stream.mark_fired(p)

    def anytime_clear(self) -> None:
        """The caller spoke again (or the turn was taken): a pending endpoint score no longer applies."""
        if self._stream is not None:
            self._stream.clear_fired()

    async def audio_says_done(self, silence_secs: float) -> bool:
        """Whether a hold the audio called unfinished may end now: a reading above the threshold, in a long enough pause."""
        if silence_secs < self.anytime_min_silence_secs:
            return False
        p = await self.anytime_score()
        return p is not None and p > self.completion_threshold

    async def score_recent_audio(self) -> float | None:
        if self._stream is None:
            return None
        return await self._stream.score_now()

    async def _score_commit_audio(self) -> float | None:
        if self._stream is None:
            return None
        commit = _STREAMING_COMMIT.get()
        fired = None
        if commit is not None:
            fired, commit.fired = commit.fired, None
        now = await self._stream.score_now()
        if fired is not None:
            # The endpointer applied the floors before it fired.
            return max(fired, now) if now is not None else fired
        return now

    async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
        # Whatever the decision, the score that ended this commit's pause is used here or not at all. Per commit (a
        # context variable, not the detector): two commits decided at once each read their own.
        # The score that ended a pause stands for the commit that answers its request: a commit the provider made
        # by itself meanwhile leaves it to that answer.
        fired = None
        if self._stream is not None and state.answers_commit_request is not False:
            # Not one fired before a request the transcriber answered with nothing: that pause got no commit.
            fired = self._stream.take_fired(answered_empty_at=state.empty_answer_at)
        token = _STREAMING_COMMIT.set(_StreamingCommit(fired=fired))
        try:
            decision = await super().on_committed(text, state)
        finally:
            _STREAMING_COMMIT.reset(token)
        if decision.action is not CommitAction.HOLD or decision.reason not in (
            "audio_hold",
            "audio_hold_text_complete",
        ):
            return decision
        held = decision.text or text
        from .entity_patience import ends_in_number, entity_capture

        # The release rules below read the words, and a trailing filler ("…447. Sorry, um.", "I would like to, um.")
        # is not one: each also reads them without it. (Only for the release: with confident audio the base decides
        # on the raw text, as ``local`` does.) They read the commit's own words too: a refinement can hold on to
        # longer words already held while the caller restarts ("I'd like to order the").
        texts: list[str] = []
        cores: list[str] = []
        own = (text or "").strip()
        for base in (held, *((own,) if own and own != held.strip() else ())):
            texts.append(base)
            core = _release_core(base)
            if core and core != base.strip():
                texts.append(core)
                cores.append(core)
        if any(_ends_with_correction_marker(t) for t in texts):
            # "Send it to account 447. Sorry.": the speaker announced a correction. With the audio at or above the
            # threshold the base holds it on the correction tier; below it, the same hold, never shorter, and not
            # released by the audio either.
            return CommitDecision(
                action=CommitAction.HOLD,
                text=held,
                reason="trailing_correction_marker",
                hold_timeout_secs=max(
                    decision.hold_timeout_secs or 0.0,
                    min(self.text_incomplete_hold_timeout_secs, self.hold_timeout_secs),
                ),
            )
        if any(entity_capture(t) is not None or ends_in_number(t) for t in texts):
            # A number, code or address being dictated (its first digit or letter too): its groups pause by
            # nature, and the stream reads a pause between them as done as readily as any other. The hold's full
            # wait is what keeps them together.
            return decision
        # Words that read mid-thought keep a hold without release, as they would if the audio had called them done
        # (``audio_complete_text_incomplete`` is not released either): otherwise a less confident audio score would
        # end the turn sooner. The text-complete tier may owe its score to a period alone ("I want to go to the.",
        # "Hold on."): its words are read for that. ``audio_hold`` covers every transcript below that tier, and the
        # text model reads them (the filler-less core too); on the text-complete tier it reads only that core.
        if any(_reads_unfinished(t) for t in texts):
            return decision
        for t in texts if decision.reason == "audio_hold" else cores:
            try:
                p_text = await self.effective_text_eou(t)
            except Exception as e:
                logger.warning("text_eou_predict_failed", error=str(e))
                return decision
            if p_text < self.TEXT_INCOMPLETE_TIER_THRESHOLD:
                return decision
        return decision.model_copy(update={"release_on_audio_eou": True})


def _default_audio_eou() -> AudioEouModel | None:
    """Smart Turn v3 when ``timbal[voice]`` is installed, else ``None``.

    A single shared instance: the ONNX session is stateless per call and the
    model load is expensive, so every ``"local"`` detector (and its per-session
    clones) reuses it.
    """
    global _DEFAULT_AUDIO_EOU
    if _DEFAULT_AUDIO_EOU is not _AUDIO_EOU_UNSET:
        return _DEFAULT_AUDIO_EOU
    try:
        from .smart_turn import SmartTurnEouModel
    except ImportError:
        logger.warning(
            "smart_turn_unavailable",
            hint="turn_detector='local' without timbal[voice]; degrading to heuristics. "
            "Install with: pip install 'timbal[voice]'",
        )
        _DEFAULT_AUDIO_EOU = None
        return None
    _DEFAULT_AUDIO_EOU = SmartTurnEouModel()
    return _DEFAULT_AUDIO_EOU


def _default_text_eou() -> TextEouPredictor:
    """Namo English DistilBERT when ``timbal[voice]`` is installed, else punctuation.

    Shared process-wide (same rationale as :func:`_default_audio_eou`).
    """
    global _DEFAULT_TEXT_EOU
    if _DEFAULT_TEXT_EOU is not _TEXT_EOU_UNSET:
        return _DEFAULT_TEXT_EOU
    try:
        from .namo import NamoTextEouPredictor
    except ImportError:
        logger.debug(
            "namo_text_eou_unavailable",
            hint="falling back to PunctuationEouPredictor; install timbal[voice] for Namo",
        )
        _DEFAULT_TEXT_EOU = PunctuationEouPredictor()
        return _DEFAULT_TEXT_EOU
    _DEFAULT_TEXT_EOU = NamoTextEouPredictor()
    return _DEFAULT_TEXT_EOU


def _default_streaming_eou() -> AudioEouModel | None:
    """turn-1-mini when ``timbal[voice]`` is installed, else ``None`` (shared, like :func:`_default_audio_eou`)."""
    global _DEFAULT_STREAMING_EOU
    if _DEFAULT_STREAMING_EOU is not _AUDIO_EOU_UNSET:
        return _DEFAULT_STREAMING_EOU
    try:
        import onnxruntime  # noqa: F401

        from .turn_mini import TurnMiniModel
    except ImportError:
        logger.warning("turn_mini_unavailable", hint="turn_detector='local_streaming' needs timbal[voice]")
        _DEFAULT_STREAMING_EOU = None
        return None
    _DEFAULT_STREAMING_EOU = TurnMiniModel()
    return _DEFAULT_STREAMING_EOU


_AUDIO_EOU_UNSET: Any = object()
_DEFAULT_STREAMING_EOU: AudioEouModel | None = _AUDIO_EOU_UNSET
_DEFAULT_AUDIO_EOU: AudioEouModel | None = _AUDIO_EOU_UNSET
_TEXT_EOU_UNSET: Any = object()
_DEFAULT_TEXT_EOU: TextEouPredictor | Any = _TEXT_EOU_UNSET


def _default_turn_detector() -> TurnDetector:
    """Smart Turn + Namo when ``timbal[voice]`` is present, else lexical.

    ``local`` without an audio EOU model collapses to the holdless heuristic
    decision path, so without the extra we pick ``lexical`` (can HOLD, no deps)
    rather than a degraded ``local``.
    """
    local = LocalAudioTurnDetector(
        audio_eou=_default_audio_eou(),
        fallback_text_eou=_default_text_eou(),
    )
    if getattr(local, "audio_eou", None) is not None:
        return local
    return LexicalTurnDetector(text_eou=_default_text_eou())


def resolve_turn_detector(spec: Any = None) -> TurnDetector:
    """Build a :class:`TurnDetector` from a name, instance, factory, or ``None``.

    Accepted names: ``local`` (default), ``provider``, ``lexical``, ``heuristic``,
    ``raw`` (debug: no silence/noise/echo filtering at all).
    ``None`` / ``""`` / ``"default"`` resolve to :func:`_default_turn_detector`
    (Smart Turn + Namo when ``timbal[voice]`` is installed, else lexical).
    ``local`` auto-loads Smart Turn (audio) + Namo (text) when the extra is
    installed (heuristic / punctuation degradation otherwise). Instances are
    returned unchanged — callers that reuse one spec across concurrent sessions
    (server ``voice_config``) must :meth:`~TurnDetector.clone` per session, or
    pass a zero-arg factory callable instead.
    """
    if spec is None:
        return _default_turn_detector()
    if isinstance(spec, TurnDetector):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("", "default"):
            return _default_turn_detector()
        if key == "heuristic":
            return HeuristicTurnDetector()
        if key in ("provider", "stt"):
            return ProviderTurnDetector()
        if key in ("local", "audio", "smart_turn"):
            return LocalAudioTurnDetector(
                audio_eou=_default_audio_eou(),
                fallback_text_eou=_default_text_eou(),
            )
        if key in ("local_streaming", "streaming"):
            return StreamingAudioTurnDetector(
                audio_eou=_default_streaming_eou(),
                fallback_text_eou=_default_text_eou(),
            )
        if key in ("lexical", "semantic", "punctuation"):
            return LexicalTurnDetector(text_eou=_default_text_eou())
        if key in ("raw", "none", "off"):
            return RawTurnDetector()
        raise ValueError(
            f"Unknown turn_detector {spec!r}; expected one of "
            "'local', 'local_streaming', 'provider', 'lexical', 'heuristic', 'raw', a TurnDetector "
            "instance, or a zero-arg factory returning one"
        )
    if callable(spec):
        built = spec()
        if not isinstance(built, TurnDetector):
            raise TypeError(f"turn_detector factory must return a TurnDetector, got {type(built)!r}")
        return built
    raise TypeError(f"turn_detector must be str | TurnDetector | callable | None, got {type(spec)!r}")
