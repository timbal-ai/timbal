"""Caller speech shared by the transcriber, turn detector and hold timer.

One instance lives for the call because captions can outlive the reply they belong to.
VoiceSession supplies microphone evidence and owns tasks, locks and all I/O.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .turn_detection import _is_same_user_utterance_refinement, _normalize_spoken

# Dropped as turns, but the caller is still speaking and needs the full wait again.
_RESTART_HOLD = frozenset({"hesitation", "contentless", "backchannel"})


def spoken_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _repeats(consumed: str, text: str) -> bool:
    """The same utterance or a revision, without any words beyond it."""
    if len(_normalize_spoken(text).split()) > len(_normalize_spoken(consumed).split()):
        return False
    return _is_same_user_utterance_refinement(consumed, text) or _is_same_user_utterance_refinement(text, consumed)


def _only_held_words(held: str, text: str) -> bool:
    """A repeat can also be just one segment of a merged hold."""
    words = _normalize_spoken(text).split()
    have = _normalize_spoken(held).split()
    n = len(words)
    return any(have[i : i + n] == words for i in range(len(have) - n + 1)) or _repeats(held, text)


@dataclass(slots=True)
class CallerTurn:
    """An arriving final can be dropped, held or accepted. Keep those clocks distinct.

    `arrived_at` advances before detection. `settled_at` closes a pending caption,
    including an ignored acknowledgement. Only caller speech advances `taken_at`.
    A later drop must leave the accepted provider segment intact for replay detection.
    """

    _stamp: float = 0.0
    arrived_at: float = 0.0
    empty_at: float = 0.0
    settled_at: float = 0.0
    taken_at: float = 0.0
    taken_segment: str = ""
    dropped_text: str = ""

    partial_count: int = 0
    partial_text: str = ""
    partial_at: float = 0.0
    words_at: float = 0.0
    checked_at: float = 0.0
    consumed: str = ""
    consumed_at: float = 0.0

    # Last non-replay final. Even a hesitation the detector ignores can extend a hold.
    commit_at: float = 0.0
    commit_text: str = ""
    held_text: str | None = None
    held_segment: str = ""
    hold_timeout: float | None = None
    deadline: float = 0.0
    anchor: float = 0.0
    vad_extension: float = 0.0
    release_for: str | None = None
    quiet_since: float = 0.0
    partial_since: float = 0.0
    more_words: bool = False

    def stamp(self) -> float:
        """Order events even on coarse clocks where speech and a hangup can share a tick."""
        self._stamp = max(time.monotonic(), self._stamp + 1e-6)
        return self._stamp

    @property
    def pending_partial(self) -> bool:
        return self.partial_at > self.settled_at

    def check_partial(self) -> str:
        """Reserve this caption before asking STT to commit it, at most once per partial."""
        self.checked_at = self.stamp()
        return self.partial_text

    def repeats_consumed(self, text: str, window: float = 3.0) -> bool:
        """Provider finals and trailing captions have different replay windows."""
        if not self.consumed or not (text or "").strip() or time.monotonic() - self.consumed_at > window:
            return False
        return _repeats(self.consumed, text)

    def note_partial(self, text: str, replay_window: float) -> bool:
        """Return whether this caption starts fresh speech. A replay only updates the display.

        An unchanged Flux caption refreshes the watchdog, but the latency clock
        starts at the last change of words.
        """
        # Empty and suppressed captions still count as detector observations.
        self.partial_count += 1
        if not text:
            return False
        starts_speech = False
        if not self.repeats_consumed(text, replay_window):
            self.consumed = ""
            stamp = self.stamp()
            starts_speech = not self.pending_partial
            if starts_speech or (text != self.partial_text and spoken_words(text) != spoken_words(self.partial_text)):
                self.words_at = stamp
            self.partial_at = stamp
            self._note_hold_words(text)
        self.partial_text = text
        return starts_speech

    def commit_arrived(self) -> float:
        self.arrived_at = self.stamp()
        return self.arrived_at

    def note_commit(self, text: str, arrived_at: float) -> None:
        self.commit_at, self.commit_text = arrived_at, text
        self._note_hold_words(text)

    def take(self, segment: str = "") -> None:
        """Accept a turn or hold. Only a provider segment that reached a user row can replay."""
        self.settled_at = self.taken_at = self.stamp()
        self.taken_segment = segment

    def consume(self, text: str) -> None:
        """Settle an ignored commit so the watchdog cannot start a turn on its caption."""
        self.dropped_text = self.consumed = (text or "").strip()
        self.consumed_at = time.monotonic()
        self.checked_at = max(self.checked_at, self.consumed_at)
        self.settled_at = max(self.settled_at, self.stamp())

    def _note_hold_words(self, text: str) -> None:
        # Remember a continuation even if a repeat replaces it before the next audio poll.
        held = self.release_for
        if held and self.held_text == held and not self.more_words and not _only_held_words(held, text):
            self.more_words = True

    def can_release(self, since: float) -> bool:
        """Early release still applies to these words and no newer words arrived."""
        held = self.release_for or ""
        return (
            self.held_text == self.release_for
            and not self.more_words
            and (self.partial_at <= since or _only_held_words(held, self.partial_text))
            and (self.commit_at <= since or _only_held_words(held, self.commit_text))
        )

    def release_anchors(self, text: str, quiet_since: float, words_since: float) -> tuple[float, float]:
        """A refinement keeping the same words keeps the original quiet and caption clocks."""
        if (
            self.held_text is not None
            and self.partial_since > 0
            and _normalize_spoken(text) == _normalize_spoken(self.held_text)
        ):
            return self.quiet_since, self.partial_since
        return quiet_since, words_since

    def rearm(self, reason: str, default_timeout: float) -> float:
        """A dropped final leaves the held words in place, including the original provider segment."""
        assert self.held_text is not None
        return self.hold(
            self.held_text,
            self.hold_timeout if self.hold_timeout is not None else default_timeout,
            segment=self.held_segment,
            release_on_audio=self.release_for == self.held_text,
            quiet_since=self.quiet_since,
            partial_since=self.partial_since,
            continues=reason not in _RESTART_HOLD and self.deadline > 0,
        )

    def hold(
        self,
        text: str,
        timeout: float,
        *,
        segment: str,
        release_on_audio: bool,
        quiet_since: float | None,
        partial_since: float | None,
        continues: bool = False,
    ) -> float:
        """Return the wait for this timer. A noise drop keeps the deadline and VAD budget."""
        now = time.monotonic()
        self.held_text = text
        self.held_segment = segment
        self.hold_timeout = timeout
        self.release_for = text if release_on_audio else None
        if continues:
            self.deadline = max(now, min(self.deadline, now + timeout))
            timeout = self.deadline - now
        else:
            self.deadline = now + timeout
        self.take()
        self.quiet_since = quiet_since if quiet_since is not None else self.arrived_at or time.monotonic()
        # Trailing refinements before this commit must not stretch its expiry.
        if not continues or self.anchor <= 0:
            self.anchor = self.arrived_at or time.monotonic()
            self.vad_extension = 0.0
        since = self.anchor if partial_since is None else partial_since
        if since != self.partial_since:
            self.more_words = False
        self.partial_since = since
        return timeout

    def revise_hold(self, text: str) -> None:
        """An eager retraction changes what the live timer will deliver."""
        if self.held_text != text:
            self.held_text = text
            self.held_segment = ""

    def clear_hold(self) -> None:
        self.held_text = None
        self.held_segment = ""
        self.hold_timeout = None
