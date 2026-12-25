"""``VoiceSession.end_call`` — the agent hangs up after its goodbye has been heard."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from types import SimpleNamespace

import pytest
import timbal.voice.session as voice_session_module
from timbal.core.tool import Tool
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message
from timbal.voice import (
    AudioInputConfig,
    CommitAction,
    CommitDecision,
    FillerConfig,
    HeuristicTurnDetector,
    SessionInterrupted,
    SessionStarted,
    TranscriptEntry,
    TranscriptEvent,
    TurnState,
    VoiceSession,
    VoiceSessionEvent,
    current_voice_session,
)
from timbal.voice.playback import map_played_bytes_to_text
from timbal.voice.session import _caller_ends_call, _hangup_farewell_phrase, _hangup_utterance_kind

from .test_session import FakePlaybackTracker, MockTTS, _FakeEndpointer
from .test_voice_events import _Model, _session, _texts, _tool_call, _until

GOODBYE = "Perfecto, hasta luego."

# Windows' ``time.monotonic()`` before Python 3.13 ticks every 15.6 ms; a slow runner then puts the caller's
# next words in the same tick as the hangup decision. 100 ms makes that certain on any machine.
COARSE_TICK = 0.1


@pytest.fixture(autouse=True, params=["clock", "coarse_clock"])
def _session_clock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test also runs with the session's clock in coarse ticks, as on Windows with Python 3.11/3.12: a
    caller event in the same tick as the hangup decision must still count as after it (the old strict
    timestamp comparison hung up on that caller). The caller and session share the coarse clock. Asyncio's
    timers are untouched."""
    if request.param == "coarse_clock":
        coarse = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("_")})
        coarse.monotonic = lambda: time.monotonic() // COARSE_TICK * COARSE_TICK
        monkeypatch.setattr(voice_session_module, "time", coarse)
        monkeypatch.setattr("timbal.voice._caller_turn.time", coarse)


def _session_now() -> float:
    """The session's clock: coarse in the ``coarse_clock`` run."""
    return voice_session_module.time.monotonic()


class _SpeechThatEnded:
    """VAD history holding ``secs`` of speech that ended at ``ended_at`` on the session's clock.

    A window sees it only if it reaches back to ``ended_at``. A fake keyed on the window's length alone ("speech in
    any window of 0.45 s or more") never ages: when the event loop runs late, the session's window grows long
    enough to reach it, while real speech from before the window stays before it.
    """

    def __init__(self, secs: float, *, ended_at: float) -> None:
        self.secs = secs
        self.ended_at = ended_at

    def speech_secs_in_window(self, window_secs: float) -> float:
        return self.secs if _session_now() - window_secs <= self.ended_at else 0.0


def _quiet_secs(session, grace_secs: float) -> float:
    """The least real time from the goodbye's playback ending to the hangup, with a ``grace_secs`` window.

    The playback tail is an asyncio sleep, which can end up to one clock resolution early (15.6 ms on Windows before
    Python 3.13), and the test measures with that same clock. The window is timed on the session's clock, which in
    the coarse run reads up to one tick early, so the window can close that much sooner in real time. A stall only
    adds to both.
    """
    resolution = time.get_clock_info("monotonic").resolution
    return session.END_CALL_TAIL_SECS + grace_secs - COARSE_TICK - 2 * resolution


def _turn_over(session) -> bool:
    """Nothing of the agent's turn is still running, so only playback or the caller can be holding the line."""
    turn = session._current_turn_task
    return (turn is None or turn.done()) and not session._is_speaking and not session._speech.tasks


class _Hangup:
    """The session's hangup task, as decisions a test can wait for instead of sleeping.

    Checking that the call stays up used to mean sleeping past the moment a broken session would have hung up. That
    was most of this file's run time, and a guess that a stalled runner can get wrong. ``last_hold`` is when (real
    clock) the task last found the line busy after the agent's turn was over, which keeps the call up for another
    poll. ``window_opened`` is the open confirmation window's own start, the ``since`` it checks the caller's speech
    against, on the session's clock. ``heard_in_window`` is set when a window ended on the caller speaking: a check
    after the window can catch the same speech, so a test of the window itself asserts this. ``closing_at`` is when
    (real clock) ``close()`` was first called, before any of its cleanup.
    """

    def __init__(self, session) -> None:
        self.session = session
        self.last_hold: float | None = None
        self.window_opened: float | None = None
        self.heard_in_window = False
        self.closing_at: float | None = None
        self._in_window = False
        busy, grace, speech, close = (
            session._end_call_busy,
            session._end_call_grace,
            session._hangup_grace_speech,
            session.close,
        )

        def _busy(commit_at: float) -> bool:
            held = busy(commit_at)
            if held and _turn_over(session):
                self.last_hold = time.monotonic()
            return held

        def _speech(commit_at: float, *, since: float) -> bool:
            # Only the window calls this, first before it awaits, so the start is known as soon as the window is open.
            if self._in_window and self.window_opened is None:
                self.window_opened = since
            return speech(commit_at, since=since)

        async def _grace(commit_at: float) -> bool:
            self._in_window = True
            try:
                heard = await grace(commit_at)
            finally:
                self._in_window = False
                self.window_opened = None
            self.heard_in_window = self.heard_in_window or heard
            return heard

        async def _close() -> None:
            if self.closing_at is None:
                self.closing_at = time.monotonic()
            await close()

        session._end_call_busy = _busy
        session._end_call_grace = _grace
        session._hangup_grace_speech = _speech
        session.close = _close

    async def held(self, message: str, for_secs: float = 0.3) -> None:
        """The task still finds the line busy ``for_secs`` from now, so whatever holds it lasted that long.

        A hold that lapses sooner fails: the session hangs up, or its task ends. 0.3 s is more than the sleeps this
        replaced proved (tail + 0.3 s from the goodbye catches a hold that lapses within about 0.2 s). The task's own
        cap, ``END_CALL_MAX_WAIT_SECS`` (20 s), is far beyond these waits.
        """
        session, since = self.session, time.monotonic()
        await _until(
            lambda: (
                session.closed
                or session._end_call_task is None
                or (self.last_hold is not None and self.last_hold - since >= for_secs)
            )
        )
        assert not session.closed, message
        assert session._end_call_task is not None, "the hangup task ended while the line was meant to be held"

    async def inside_the_window(self) -> None:
        """The confirmation window is open, and the session's clock has moved past its start.

        A caller event from now on is inside the window, even on the coarse clock, where one in the window's own tick
        reads as no later than its start.
        """
        await _until(
            lambda: self.session.closed or (self.window_opened is not None and _session_now() > self.window_opened)
        )
        assert not self.session.closed, "hung up before the test saw the confirmation window open"

    def closed_after(self, start: float) -> float:
        """Real seconds from ``start`` to the moment ``close()`` was called."""
        assert self.closing_at is not None, "close() was never called"
        return self.closing_at - start

    async def dropped(self) -> None:
        """The task ended without hanging up, so nothing is left that could."""
        await _until(lambda: self.session._end_call_task is None)
        assert not self.session.closed


async def end_call() -> str:
    session = current_voice_session()
    assert session is not None
    session.end_call()
    return "ok"


def _hangs_up_with(reply: str, *later: str) -> _Model:
    return _Model(
        Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        ),
        reply,
        *later,
    )


async def _call(session, events: list[VoiceSessionEvent]) -> asyncio.Task[None]:
    """Run ``session`` in the background; the STT stream stays open, as on a live line."""

    async def _no_audio() -> AsyncIterator[bytes]:
        return
        yield  # noqa: RET504 — make it an async generator

    async def _go() -> None:
        async with aclosing(session.run(_no_audio())) as stream:
            async for event in stream:
                events.append(event)

    task = asyncio.create_task(_go())
    await _until(lambda: any(isinstance(e, SessionStarted) for e in events))
    return task


class TestEndCall:
    async def test_hangs_up_once_the_goodbye_has_played(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(_hangs_up_with(GOODBYE), tools=[end_call], tracker=tracker)
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        await hangup.held("hung up over its own goodbye")

        tracker.playing = False
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    async def test_the_caller_speaking_again_keeps_the_call_up(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(_hangs_up_with(GOODBYE, "Dime."), tools=[end_call], tracker=tracker)
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: "Dime." in _texts(events))
        tracker.playing = False
        await hangup.dropped()

        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_partial_barge_in_during_goodbye_holds_hangup_until_commit_cancels_it(self) -> None:
        class FlushingTracker(FakePlaybackTracker):
            """The goodbye plays from its first audio chunk until a barge-in flushes it. Playback follows
            the audio, not the test's polling: set once the goodbye's text showed up, a slow runner could
            already be past the hangup's 0.1 s poll + END_CALL_TAIL_SECS by then."""

            armed = True

            def on_audio_emitted(self, num_bytes: int) -> None:
                super().on_audio_emitted(num_bytes)
                if self.armed:
                    self.playing = True

            def on_interrupted(self) -> None:
                super().on_interrupted()
                if self.playing:  # the caller's own first commit interrupts too, before any audio
                    self.playing = self.armed = False

        tracker = FlushingTracker()
        session, stt, _tts = _session(_hangs_up_with(GOODBYE, "Dime."), tools=[end_call], tracker=tracker)
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        assert tracker.playing and not session.closed, "the goodbye must still be playing when the caller cuts in"
        # Partial barge-in interrupts immediately and flushes playback before the commit lands.
        await stt.inject(TranscriptEvent(type="partial", text="Espera, una cosa"))
        await _until(lambda: not tracker.playing)
        await hangup.held("hung up while caller was mid-utterance after barge-in")

        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: "Dime." in _texts(events))
        await hangup.dropped()
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_local_vad_speech_holds_hangup(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(_hangs_up_with(GOODBYE), tools=[end_call], tracker=tracker)
        hangup = _Hangup(session)
        endpointer = _FakeEndpointer(speech_secs=0.4)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        session._endpointer = endpointer  # type: ignore[assignment]

        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        await hangup.held("hung up while local VAD heard caller speech")

        endpointer.speech_secs = 0.0
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    async def test_committed_utterance_awaiting_turn_detector_holds_hangup(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        class GatedDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if "Wait" in text or "noise" in text:
                    entered.set()
                    await asyncio.wait_for(release.wait(), timeout=5.0)
                if "noise" in text:
                    return CommitDecision(action=CommitAction.IGNORE, reason="noise")
                return await super().on_committed(text, state)

        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE, "Dime.", GOODBYE),
            tools=[end_call],
            tracker=tracker,
        )
        session.turn_detector = GatedDetector()
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        await stt.inject(TranscriptEvent(type="partial", text="Wait, one more question"))
        await stt.inject(TranscriptEvent(type="committed", text="Wait, one more question"))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        tracker.playing = False

        # With the goodbye played out, an in-flight detector decision still blocks hang-up, past the event-turn quiet
        # window too: a hold that lapses with it fails.
        await hangup.held(
            "hung up while committed utterance was awaiting turn_detector.on_committed",
            for_secs=session.EVENT_TURN_QUIET_SECS + 0.3,
        )

        # Accepted speech cancels the hang-up.
        release.set()
        await _until(lambda: "Dime." in _texts(events))
        await hangup.dropped()

        # Now request end_call again, and send an utterance that the detector ignores as noise.
        entered.clear()
        release.clear()
        session.end_call()
        await stt.inject(TranscriptEvent(type="partial", text="noise"))
        await stt.inject(TranscriptEvent(type="committed", text="noise"))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        await hangup.held("hung up before detector finished evaluating noise")

        release.set()
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    async def test_end_call_in_a_later_turn_after_barge_in_hangs_up(self) -> None:
        tracker = FakePlaybackTracker()
        model = _Model(
            Message(
                role="assistant",
                content=[ToolUseContent(id="c1", name="end_call", input={})],
                stop_reason="tool_use",
            ),
            GOODBYE,
            Message(
                role="assistant",
                content=[ToolUseContent(id="c2", name="end_call", input={})],
                stop_reason="tool_use",
            ),
            "Ahora sí, adiós.",
        )
        session, stt, _tts = _session(model, tools=[end_call], tracker=tracker)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        # Caller speaks again and immediately asks to end the call before the first task's sleep wakes.
        await stt.inject(TranscriptEvent(type="committed", text="Nada, cuelga ya."))
        await _until(lambda: "Ahora sí, adiós." in _texts(events))
        tracker.playing = False
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    async def test_hangs_up_anyway_if_the_goodbye_never_finishes(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(_hangs_up_with(GOODBYE), tools=[end_call], tracker=tracker)
        session.END_CALL_MAX_WAIT_SECS = 0.3
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    async def test_after_the_call_ended_it_does_nothing(self) -> None:
        session, _stt, _tts = _session(_Model())
        await session.close()
        session.end_call()
        assert session._end_call_task is None

    async def test_grace_off_hangs_up_as_soon_as_the_goodbye_is_heard(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await asyncio.wait_for(call, timeout=session.END_CALL_TAIL_SECS + 1.2)
        assert session.closed

    async def test_grace_silence_then_hangup(self) -> None:
        tracker = FakePlaybackTracker()
        grace = 0.45
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=grace,
        )
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        heard = time.monotonic()
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert hangup.closed_after(heard) >= _quiet_secs(session, grace), "hung up before hangup_grace_secs elapsed"

    async def test_commit_during_grace_cancels_hangup(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE, "Dime."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.0,
        )
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await hangup.inside_the_window()
        await stt.inject(TranscriptEvent(type="committed", text="espera"))
        await _until(lambda: "Dime." in _texts(events))
        await hangup.dropped()
        assert hangup.heard_in_window
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_partial_during_grace_cancels_without_a_phrase_list(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.2,
        )
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Goodbye."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await hangup.inside_the_window()
        # Not a configured retraction word — any non-echo speech cancels.
        await stt.inject(TranscriptEvent(type="partial", text="hold on"))
        await hangup.dropped()
        assert hangup.heard_in_window
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_echo_of_the_goodbye_during_grace_still_hangs_up(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            # Long enough that a stalled runner still finds it open.
            hangup_grace_secs=1.0,
        )
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await hangup.inside_the_window()
        await stt.inject(TranscriptEvent(type="partial", text="hasta luego"))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert not hangup.heard_in_window, "the goodbye's echo counted as the caller"

    async def test_vad_speech_during_grace_cancels_even_after_it_stops(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.2,
        )
        hangup = _Hangup(session)
        endpointer = _FakeEndpointer(speech_secs=0.0)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        session._endpointer = endpointer  # type: ignore[assignment]

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await hangup.inside_the_window()
        endpointer.speech_secs = 0.4
        # The hangup task ends on the speech, so the caller going quiet again cannot bring the hangup back.
        await hangup.dropped()
        assert hangup.heard_in_window
        endpointer.speech_secs = 0.0
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_tool_grace_overrides_a_session_that_hangs_up_immediately(self) -> None:
        async def end_call_later() -> str:
            session = current_voice_session()
            assert session is not None
            session.end_call(grace_secs=0.8)
            return "ok"

        tracker = FakePlaybackTracker()
        model = _Model(
            Message(
                role="assistant",
                content=[ToolUseContent(id="c1", name="end_call_later", input={})],
                stop_reason="tool_use",
            ),
            GOODBYE,
        )
        session, stt, _tts = _session(model, tools=[end_call_later], tracker=tracker)
        assert session.hangup_grace_secs == 0
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        heard = time.monotonic()
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert hangup.closed_after(heard) >= _quiet_secs(session, 0.8), "the tool's grace_secs did not apply"

    async def test_tool_can_hang_up_immediately_when_the_session_waits(self) -> None:
        async def end_call_now() -> str:
            session = current_voice_session()
            assert session is not None
            session.end_call(grace_secs=0)
            return "ok"

        tracker = FakePlaybackTracker()
        model = _Model(
            Message(
                role="assistant",
                content=[ToolUseContent(id="c1", name="end_call_now", input={})],
                stop_reason="tool_use",
            ),
            GOODBYE,
        )
        session, stt, _tts = _session(
            model,
            tools=[end_call_now],
            tracker=tracker,
            hangup_grace_secs=2.0,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await asyncio.wait_for(call, timeout=session.END_CALL_TAIL_SECS + 1.2)
        assert session.closed

    async def test_vad_in_the_unanchored_lookback_does_not_abort_grace(self) -> None:
        """Energy the 0.5s lookback already holds must not skip the window.

        A short follow-up only fills the anchored window once it has been open
        for a moment. Aborting on the first unanchored sample used to drop it.
        """
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        session._end_call_grace_secs = 1.0

        class LengthGated:
            def speech_secs_in_window(self, window_secs: float) -> float:
                return 0.2 if window_secs >= 0.12 else 0.0

        session._endpointer = LengthGated()  # type: ignore[assignment]
        assert await session._end_call_grace(0.0)
        assert not session.closed

    async def test_pre_grace_vad_still_waits_out_the_window(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.3)
        session._end_call_grace_secs = 0.3
        # Speech that ended just before the window opens: the 0.5 s lookback holds it, the window never does.
        session._endpointer = _SpeechThatEnded(0.4, ended_at=_session_now() - 0.05)  # type: ignore[assignment]
        started = _session_now()
        assert not await session._end_call_grace(0.0)
        assert _session_now() - started >= 0.25
        assert not session.closed

    def _arm_grace(self, session) -> None:
        session._end_call_grace_secs = session.hangup_grace_secs

    def test_vad_during_the_playback_tail_is_not_a_retraction(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        self._arm_grace(session)
        session._endpointer = _FakeEndpointer(speech_secs=0.4)  # type: ignore[assignment]
        # 0.2s into the 0.4s tail: this energy is leftover goodbye, not a new turn.
        assert not session._cancel_hangup_for_speech(0.0, time.monotonic() - 0.2)

    def test_vad_that_continues_past_the_tail_cancels(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        self._arm_grace(session)
        session._endpointer = _FakeEndpointer(speech_secs=0.4)  # type: ignore[assignment]
        since = time.monotonic() - (session.END_CALL_TAIL_SECS + 0.2)
        assert session._cancel_hangup_for_speech(0.0, since)

    def test_echo_that_aged_out_of_the_tail_does_not_cancel(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        self._arm_grace(session)
        since = _session_now() - (session.END_CALL_TAIL_SECS + 0.05)
        # Speech that ended 0.1 s into the tail: still inside a 0.5 s lookback, gone from a window that starts at
        # the tail's end.
        session._endpointer = _SpeechThatEnded(0.4, ended_at=since + 0.1)  # type: ignore[assignment]
        assert not session._cancel_hangup_for_speech(0.0, since)

    def test_a_partial_during_the_tail_still_cancels(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        self._arm_grace(session)
        session._transcript.append(TranscriptEntry(role="assistant", text=GOODBYE))
        session._endpointer = _FakeEndpointer(speech_secs=0.4)  # type: ignore[assignment]
        session._caller.partial_text = "hold on"
        session._caller.partial_at = time.monotonic()
        assert session._cancel_hangup_for_speech(0.0, time.monotonic() - 0.2)
        session._caller.partial_text = "hasta luego"
        session._caller.partial_at = time.monotonic()
        assert not session._cancel_hangup_for_speech(0.0, time.monotonic() - 0.2)

    async def test_vad_after_the_goodbye_cancels_without_a_commit(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.2,
        )

        class LengthGated:
            def speech_secs_in_window(self, window_secs: float) -> float:
                return 0.25 if window_secs >= 0.15 else 0.0

            def push(self, _chunk: bytes) -> None:
                pass

            def notify_committed(self) -> None:
                pass

            async def close(self) -> None:
                pass

        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        session._endpointer = LengthGated()  # type: ignore[assignment]
        await _until(lambda: session._end_call_task is None)
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    def test_bad_grace_does_not_start_a_hangup(self) -> None:
        session, _stt, _tts = _session(_Model())
        with pytest.raises(ValueError):
            session.end_call(grace_secs=-1)
        assert session._end_call_task is None
        with pytest.raises((TypeError, ValueError)):
            session.end_call(grace_secs=True)  # type: ignore[arg-type]
        assert session._end_call_task is None


class TestCommitHangup:
    async def test_caller_speech_skips_the_tool_side_effect(self) -> None:
        committed: list[bool] = []
        waiting = asyncio.Event()
        finished = asyncio.Event()

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            # Set just before commit_hangup runs to its first wait: the test wakes once it waits.
            waiting.set()
            try:
                ok = await session.commit_hangup()
            finally:
                finished.set()
            committed.append(ok)
            return "ended" if ok else "cancelled"

        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE, "Dime."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.2,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Cuelga la llamada."))
        await asyncio.wait_for(waiting.wait(), timeout=2.0)
        # The goodbye is still playing, so commit_hangup is still waiting: a False now would owe nothing to the caller.
        assert not finished.is_set(), "commit_hangup returned before the caller spoke again"
        # A new commit interrupts the turn that is still inside commit_hangup.
        # The handler must not reach the hangup, either because the wait
        # returns false or because the interruption cancels it first.
        await stt.inject(TranscriptEvent(type="committed", text="No, espera, todavía necesito ayuda."))
        tracker.playing = False
        await asyncio.wait_for(finished.wait(), timeout=3.0)
        assert committed == [] or committed == [False]
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_quiet_window_then_requests_hangup(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.2)
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is True
        assert session._end_call_task is not None

    async def test_no_goodbye_yet_speaks_a_farewell_and_needs_no_second_window(self) -> None:
        """The tool ran before anything was said: the session says the goodbye, and its window is the only one."""
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.2)
        session._caller.settled_at = time.monotonic()
        assert session._turn_first_audio_at is None
        assert await session.commit_hangup() is True
        assert session._hangup_farewell_text
        assert session._end_call_task is not None
        assert session._end_call_grace_secs == 0

    async def test_a_goodbye_heard_before_the_window_closes_without_a_second_one(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.2)
        session._caller.settled_at = time.monotonic()
        session._turn_first_audio_at = time.monotonic()  # the goodbye of this turn has gone out
        assert await session.commit_hangup() is True
        assert session._end_call_task is not None
        assert session._end_call_grace_secs == 0

    async def test_repeated_alright_does_not_cancel_the_grace_window(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.35)
        session._active_turn_user_text = "Adiós."

        async def again() -> None:
            await asyncio.sleep(0.05)
            session._caller.partial_text = "Alright. Alright."
            session._caller.partial_at = time.monotonic()

        session._caller.settled_at = time.monotonic()
        asyncio.create_task(again())
        assert await session.commit_hangup() is True
        assert session._end_call_task is not None

    @pytest.mark.parametrize(
        ("text", "asked", "hangs_up"),
        [
            ("Can you hang up?", "", True),
            ("Bye, thank you.", "", True),
            ("Yes, please hang up.", "", True),
            ("¿Puedes colgar?", "", True),
            ("Yes.", "Shall I end the call?", True),
            ("Sí.", "¿Quiere que cuelgue?", True),
            ("Cuelga, por favor.", "", True),
            ("Okay you can hang up now, thanks.", "", True),
            ("Yes.", "Anything else?", False),
            ("Don't hang up yet.", "", False),
            ("No cuelgues.", "", False),
            ("Wait, one more thing. Bye.", "", False),
            # Mentions of hanging up that are not a request.
            ("I don't want to hang up.", "", False),
            ("I don't want you to hang up.", "", False),
            ("No quiero colgar.", "", False),
            ("Did you hang up on me?", "", False),
            ("No me cuelgues.", "", False),
            # A yes that does not answer "shall I end the call?".
            ("Yes.", "I won't hang up until you confirm the address.", False),
            ("Vale.", "Puedo colgar o revisar el pedido.", False),
            ("Sí.", "¿Cuelgo o reviso el pedido?", False),
            ("Thanks.", "Shall I hang up?", False),
            ("Yes.", "Shall I hang up if you're done?", False),
            ("Sí.", "¿Quiere que cuelgue si ya terminó?", False),
            ("Please end the call when I say so.", "", False),
            ("Can you hang up and call me back?", "", False),
            # Requests the trailing "the call" or an inner "please" must not hide.
            ("End the call.", "", True),
            ("End this call, please.", "", True),
            ("Can you please hang up?", "", True),
            ("¿Puedes colgar, por favor?", "", True),
            ("Sí.", "Perfecto. ¿Quiere que cuelgue?", True),
            ("Yes.", "Anything else? Shall I hang up?", True),
            # An accented "sí" in the question is not the conditional "si".
            ("Sí.", "¿Cuelgo, sí?", True),
            ("Sí.", "¿Sí? ¿Quiere que cuelgue?", True),
            ("Sí.", "Vols que pengi, si us plau?", True),
            ("Sí, por favor.", "¿Quiere que cuelgue?", True),
            ("Please.", "Shall I hang up?", True),
            ("Sí.", "¿Quiere que cuelgue después de confirmar?", False),
        ],
    )
    async def test_a_hangup_request_is_not_only_a_goodbye_phrase(self, text: str, asked: str, hangs_up: bool) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.05)
        if asked:
            session._transcript.append(TranscriptEntry(role="assistant", text=asked))
        session._active_turn_user_text = text
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is hangs_up

    @pytest.mark.parametrize(
        ("text", "hangs_up"),
        [
            # Refused before: only listed acknowledgements could precede the goodbye, so the
            # agent said goodbye and then "don't hang up, I'm still here".
            ("Eso era todo, gracias. Hasta luego.", True),
            ("Perfecto, muchas gracias. Hasta luego.", True),
            ("Vale, pues nada, gracias, hasta luego.", True),
            ("Muchas gracias por la ayuda, que tengas buen día. Adiós.", True),
            ("Muchas gracias hasta luego", True),
            ("That's everything, thank you. Goodbye.", True),
            ("Eso es todo para hoy. Adiós.", True),
            ("Para mí está bien, gracias. Nos vemos.", True),
            ("Para Yago, adiós.", True),
            ("Lo dejo para después. Adiós.", True),
            ("Es para un segundo pedido. Hasta luego.", True),
            ("Solo era para un segundo. Adiós.", True),
            ("Te llamaba solo para un instante, hasta luego.", True),
            ("Me queda saldo para un minuto adiós", True),
            ("Era para un momento. Adiós.", True),
            ("Era para un… momento. Adiós.", True),
            ("Lo guardo para de camino a casa. Adiós.", True),
            ("Lo programé para de hoy en ocho, hasta luego.", True),
            ("Son las cifras para de ayer a hoy. Adiós.", True),
            ("Gracias, nos vemos.", True),
            ("Thanks, see you later.", True),
            ("See you soon!", True),
            ("See you later, thanks.", True),
            ("Para, adiós.", False),
            ("Para. Un segundo pedido. Adiós.", False),
            ("Para ya. Hasta luego.", False),
            ("Para un momento, adiós.", False),
            ("Por favor para de hablar. Adiós.", False),
            ("Oye para por favor, hasta luego.", False),
            ("Para un segundo adiós", False),
            ("Por favor para un instante. Adiós.", False),
            ("Oye para un minuto, adiós.", False),
            ("Vale para un segundo adiós", False),
            ("Te lo pido por favor para un segundo. Adiós.", False),
            ("Por favor para un momento. Hasta luego.", False),
            ("Para un momento que te pregunto. Adiós.", False),
            ("A ver para un segundo, adiós.", False),
            ("Un momento. Adiós.", False),
            ("Un, momento. Adiós.", False),
            ("Era para un momento. Un… momento, adiós.", False),
            ("Para de una vez. Adiós.", False),
            ("Me estás interrumpiendo para de hablar. Adiós.", False),
            ("Oye para de repetírmelo, adiós.", False),
            ("Solo era para un minuto. Para un segundo, adiós.", False),
            ("Era para un momento. Un momento, adiós.", False),
            ("He said see you later.", False),
            ("The note should read see you later.", False),
            ("Quería saber si nos vemos.", False),
            ("I don't want to see you later.", False),
            ("See you soon. Wait!", False),
            ("¿Nos vemos?", False),
            ("See you later?", False),
            ("Nos vemos mañana para la cita.", False),
            ("Perfect, thank you so much. Bye bye.", True),
            # A farewell phrase with when they will talk again.
            ("Thanks, see you later.", True),
            ("Vale, gracias. Nos vemos.", True),
            ("Perfecto, hasta mañana.", True),
            ("I want to see you later.", False),
            # Done or thanks without a goodbye still does not end the call.
            ("Eso era todo, gracias.", False),
            ("No, nada más, gracias.", False),
            # A goodbye inside a sentence is a mention.
            ("Me dijo adiós y no me arregló nada.", False),
            ("He just said bye.", False),
            # A retract or a request around the goodbye keeps the call up.
            ("Gracias, espera. Adiós.", False),
            ("Hasta luego, y cancela el pedido.", False),
        ],
    )
    async def test_a_turn_that_closes_on_a_goodbye_hangs_up(self, text: str, hangs_up: bool) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.05)
        session._active_turn_user_text = text
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is hangs_up

    @pytest.mark.parametrize(
        ("text", "asked", "hangs_up"),
        [
            # A farewell phrase answering the agent's question is the answer, and the call goes on. Each hung up.
            ("Hasta el viernes.", "Claro. ¿Hasta qué día necesita la reserva?", False),
            ("Sí, hasta el lunes.", "¿La necesita hasta el lunes?", False),
            ("Entonces hasta el viernes.", "¿Hasta cuándo se queda?", False),
            ("Fins demà.", "Perfecte. Quan li va bé?", False),
            ("Yes, see you tomorrow.", "Are you coming in tomorrow?", False),
            # Missed, and safe: the call stays up, and the agent answers.
            ("Hasta mañana.", "¿Algo más?", False),
            # Thanks does not make it a goodbye: it also closes an answer ("Hasta el viernes, gracias.").
            ("Hasta el viernes, gracias.", "Claro. ¿Hasta qué día necesita la reserva?", False),
            ("No, gracias, hasta mañana.", "¿Algo más?", False),
            ("Gracias, nos vemos.", "¿Algo más?", False),
            ("No, that's it, thanks, see you.", "Anything else?", False),
            # A question cut by the caller still asks: a Spanish one opened and not closed.
            ("Hasta el viernes.", "Claro. ¿Hasta qué día necesita la", False),
            # A farewell word in the line still parts after a question.
            ("Adiós.", "¿Algo más?", True),
            ("No, hasta luego.", "¿Algo más?", True),
            ("No thanks, bye.", "Anything else?", True),
            ("Hasta el viernes, adiós.", "Claro. ¿Hasta qué día necesita la reserva?", True),
            # After a statement, the phrase parts.
            ("Hasta el viernes.", "Perfecto, queda anotado.", True),
            ("Fins demà.", "Perfecte, queda anotat.", True),
        ],
    )
    async def test_a_farewell_phrase_answering_the_agents_question_is_not_a_goodbye(
        self, text: str, asked: str, hangs_up: bool
    ) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.05)
        session._transcript.append(TranscriptEntry(role="assistant", text=asked))
        session._transcript.append(TranscriptEntry(role="user", text=text))
        # A filler said while the turn ran is not what the caller answered.
        session._transcript.append(TranscriptEntry(role="assistant", text="Un momento.", filler=True))
        session._active_turn_user_text = text
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is hangs_up

    @pytest.mark.parametrize(
        ("text", "said"),
        [
            # An acknowledgement is not a goodbye, also of the agent's: the agent says goodbye with the tool, and the
            # caller's goodbye or a yes to the agent asking whether to hang up ends the call. Missed, it is a turn
            # and the call stays up, which the caller's next goodbye ends.
            ("Vale.", "¡Gracias a usted, hasta luego!"),
            ("Gracias.", "Perfecto, que vaya bien. Adiós."),
            ("Okay, thanks.", "Great, see you on Monday then. Bye!"),
            ("Vale.", "Un moment, que ho consulto. Fins ara."),
            ("Okay.", "Back in a sec. Bye!"),
            ("Vale.", "¿Algo más?"),
            ("Vale.", "Perfecto, queda anotado."),
            ("Vale, espera.", "¡Hasta luego!"),
        ],
    )
    async def test_an_acknowledgement_of_the_agents_goodbye_does_not_end_the_call(self, text: str, said: str) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.05)
        session._transcript.append(TranscriptEntry(role="assistant", text=said))
        session._transcript.append(TranscriptEntry(role="user", text=text))
        session._active_turn_user_text = text
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is False

    @pytest.mark.parametrize("text", ["Thank you so much.", "Vamos, vámonos.", "Gracias."])
    async def test_thanks_and_vamos_do_not_start_a_hangup(self, text: str) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.2)
        session._active_turn_user_text = text
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is False
        assert session._end_call_task is None

    async def test_a_later_commit_does_not_request_hangup(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)
        session._caller.settled_at = time.monotonic()

        async def retract() -> None:
            await asyncio.sleep(0.05)
            session._caller.settled_at = time.monotonic()

        asyncio.create_task(retract())
        assert await session.commit_hangup() is False
        assert session._end_call_task is None


def _tool_only(name: str = "end_call", call_id: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=[ToolUseContent(id=call_id, name=name, input={})],
        stop_reason="tool_use",
    )


_HANGUP_FILLER = {
    "enabled": True,
    "soft_timeout_secs": 0.05,
    "message": "One moment.",
    "delay_secs": 0.0,
}


class TestHangupUtterance:
    @pytest.mark.parametrize("gap", [", ", "…", "... ", ", … "])
    @pytest.mark.parametrize(
        ("utterance", "kind"),
        [
            ("Por favor un{}momento. Adiós.", "retract"),
            ("Para un{}momento, hasta luego.", "retract"),
            ("Te lo agradezco. Para un{}segundo adiós", "retract"),
            ("Oye para de{}hablar. Adiós.", "retract"),
            ("Era solo para un{}momento. Adiós.", "goodbye"),
            ("Es para un{}segundo pedido. Adiós.", "goodbye"),
            ("Lo guardo para de{}camino a casa. Adiós.", "goodbye"),
        ],
    )
    def test_hesitation_within_a_phrase_preserves_its_meaning(self, utterance: str, gap: str, kind: str) -> None:
        assert _hangup_utterance_kind(utterance.format(gap)) == kind

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("Alright.", "ack"),
            ("Okay.", "ack"),
            ("Yeah.", "ack"),
            ("Vale.", "ack"),
            ("Bye.", "goodbye"),
            ("Goodbye.", "goodbye"),
            ("Adiós.", "goodbye"),
            ("Never mind. Bye.", "goodbye"),
            ("Please hang up.", "goodbye"),
            ("Cuelga la llamada.", "goodbye"),
            ("Wait. One more thing.", "retract"),
            ("Espera, una cosa más.", "retract"),
            ("No, espera, todavía necesito ayuda.", "retract"),
            ("What's my order?", "retract"),
            ("Alright. Alright.", "ack"),
            ("Alright. Alright. Alright.", "ack"),
            ("Yeah. Okay.", "ack"),
            ("Thank you.", "ack"),
            ("Thank you so much.", "retract"),
            ("Vamos, vámonos.", "retract"),
            ("No, I meant how antibiotics work.", "retract"),
            ("Vale, gracias. Adiós.", "goodbye"),
            ("vale gracias ad", "pending"),
            ("ok thanks b", "pending"),
            ("vale gracias espera", "retract"),
            ("Ok, thanks, bye.", "goodbye"),
            ("Thank you. Goodbye.", "goodbye"),
            ("Vale, gracias.", "ack"),
            ("Gracias, espera. Adiós.", "retract"),
            # A turn that closes on a goodbye is one, whatever came before it.
            ("Thank you so much, bye.", "goodbye"),
            ("Eso era todo, gracias. Hasta luego.", "goodbye"),
            ("Perfecto, muchas gracias. Hasta luego.", "goodbye"),
            ("Muchas gracias hasta luego", "goodbye"),
            ("Venga, hasta luego.", "goodbye"),
            ("No, nada más. Adiós.", "goodbye"),
            ("Perfecto, hasta luego, gracias.", "goodbye"),
            ("Great, thanks a lot. Bye.", "goodbye"),
            ("Have a good day, bye.", "goodbye"),
            ("Moltes gràcies, adéu.", "goodbye"),
            # A goodbye that is mentioned, or followed by a request, is not.
            ("Vino el técnico, me dijo adiós.", "retract"),
            ("No me digas adiós.", "retract"),
            ("Don't say goodbye.", "retract"),
            ("Adiós. Ah, y mándame la factura.", "retract"),
            ("Quiero cambiar la nota, nada más.", "retract"),
        ],
    )
    def test_kind(self, text: str, kind: str) -> None:
        assert _hangup_utterance_kind(text) == kind

    def test_farewell_follows_the_configured_language(self) -> None:
        assert _hangup_farewell_phrase("en") == "Goodbye."
        assert _hangup_farewell_phrase("es-ES") == "Adiós."
        assert _hangup_farewell_phrase(None) == "Goodbye."

    @pytest.mark.parametrize("text", ["Al", "All", "Alri", "Oka", "By", "B", "va", "ye"])
    def test_unfinished_ack_partial_is_pending(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "pending"

    @pytest.mark.parametrize(
        "text",
        ["Wa", "Wait", "Act", "Actually", "one", "whats the status", "Alright, wait", "no"],
    )
    def test_retract_partial_is_not_pending(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"

    @pytest.mark.parametrize(
        "text",
        [
            # A farewell phrase with when the two will talk again. Each one kept the call up: only a bare
            # "see you" / "see ya" closed a turn, and "nos vemos" only as the whole utterance.
            "see you later",
            "Thanks, see you later.",
            "see you soon",
            "bye, see you later",
            "see you tomorrow",
            "talk to you later",
            "Okay, thank you. Talk to you soon.",
            "See you then.",
            "See you on Monday.",
            "Catch you later.",
            "Talk soon.",
            "Thanks a lot, I'll see you tomorrow.",
            "Perfect see you later",
            "hasta mañana",
            "Vale, gracias, hasta mañana.",
            "Muchas gracias hasta mañana",
            "Hasta la próxima.",
            "Gracias, nos vemos.",
            "Chao, nos vemos.",
            "Nos vemos mañana.",
            "Vale, nos vemos el lunes.",
            "Gràcies, fins demà.",
            # Already goodbyes, and still: a bare "see you", and a closing before it.
            "see you",
            "Thanks, see you.",
            "Perfect see you",
            "Thank you so much see you",
            "Have a good day see you",
            "Muchas gracias hasta luego",
        ],
    )
    def test_a_farewell_phrase_closes_the_turn(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "goodbye"
        assert _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # "see you" / "hasta" / "nos vemos" inside a sentence, asked, or followed by a request: not a goodbye
            # before, and not now that "see you later" and "hasta mañana" are.
            "see you at the store?",
            "See you at the store.",
            "I'll see you're right",
            "I want to see you later.",
            "Can I see you tomorrow",
            "The doctor will see you tomorrow.",
            "See you in court.",
            "see you later?",
            "See you later, wait.",
            "Hasta luego, espera.",
            "Tengo hasta mañana.",
            "El plazo es hasta mañana.",
            "No abren hasta el lunes.",
            "Si quieres nos vemos mañana.",
            "Te lo doy si nos vemos mañana.",
            "Nos vemos en la tienda.",
            "Ya no nos vemos.",
        ],
    )
    def test_a_farewell_phrase_inside_a_sentence_is_not_a_goodbye(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"

    @pytest.mark.parametrize(
        ("text", "ends"),
        [
            # Not a goodbye before either: the farewell is someone else's, or a mention.
            ("I want to see you later.", False),
            ("Tengo hasta mañana.", False),
            ("The doctor will see you tomorrow.", False),
            ("Nos vemos en la tienda.", False),
            # A rising "Bye?" was always accepted by the hangup gate, and still is.
            ("Bye?", True),
            ("¿Adiós?", True),
            ("¿Hasta luego?", True),
            ("Okay, bye?", True),
            # A farewell phrase asked is a proposal or a check, which the agent answers: "See you later?" was pinned
            # True here, and these all passed the gate.
            ("See you later?", False),
            ("See you tomorrow?", False),
            ("Okay, see you Monday?", False),
            ("Talk tomorrow?", False),
            ("¿Hasta el lunes?", False),
            ("¿Hasta mañana?", False),
            ("¿Hablamos mañana?", False),
            ("¿Nos vemos el lunes?", False),
            # A bare "see you" says no time, so it proposes nothing and checks nothing: asked, it is a goodbye said
            # rising, as "Bye?" is.
            ("See you?", True),
            ("See ya?", True),
            ("Okay, see you?", True),
            # "¿Nos vemos?" is also the plain verb, "shall we meet?": asked alone, it proposes a meeting.
            ("¿Nos vemos?", False),
            # An explicit request asked stays one.
            ("Can you hang up?", True),
        ],
    )
    def test_the_hangup_gate_on_farewell_phrases(self, text: str, ends: bool) -> None:
        assert _caller_ends_call(text) is ends

    @pytest.mark.parametrize(
        "text",
        # Bare "see you" after words that make it the object of a sentence was a goodbye.
        ["I want to see you", "Nice to see you.", "Can I see you", "Let me see you"],
    )
    def test_see_you_tied_into_a_sentence_is_not_a_goodbye(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # "hasta" / "fins" are prepositions: after a word of the sentence they say until when, and each of these
            # was a goodbye that ended the call.
            "Pero no puedo hacer nada hasta el lunes.",
            "No me llega nada hasta el lunes.",
            "No tengo nada hasta mañana.",
            "No pasa nada hasta mañana.",
            "La tienda está cerrada de noche hasta mañana.",
            "Estoy todo el día hasta mañana.",
            "Lo tengo todo hasta el lunes.",
            # "fins ara" is also "so far".
            "Molt bé fins ara.",
            # "speak again" / "talk again" ask the agent to say it again.
            "Please speak again.",
            "Sorry, speak again.",
            "Okay, speak again.",
            "Please talk again.",
            "Okay, we'll talk again.",
        ],
    )
    def test_a_farewell_phrase_that_runs_on_in_a_sentence_does_not_end_the_call(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # Guards: a preposition farewell opening its clause or after an acknowledgement, thanks or a farewell
            # word; "fins ara" as a clause of its own; "see you again".
            "Hasta mañana.",
            "Gracias hasta mañana",
            "Vale hasta el lunes",
            "Adiós hasta mañana",
            "Gràcies fins demà",
            "Moltes gràcies fins aviat",
            "Molt bé fins demà.",
            "Fins ara.",
            "Molt bé, fins ara.",
            "Thanks, see you again.",
            "Okay talk to you later",
        ],
    )
    def test_a_preposition_farewell_after_a_closing_ends_the_call(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "goodbye"
        assert _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # An unpunctuated bare "see you" after a closing that is not a listed lead kept the call up.
            "Thanks mate see you",
            "cheers see you",
            "thank you for calling see you",
            "nice talking to you see you",
            "thanks for your patience see you",
            "okay I'm done see you",
            "super see you",
            "great stuff see you",
            # The same with a when.
            "Thanks mate see you later",
            "Thanks and see you later",
        ],
    )
    def test_see_you_after_any_closing_ends_the_call(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "goodbye"
        assert _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # Guards: a word that makes "see you" the object of a sentence, its subject, or a mention.
            "I'd love to see you.",
            "Glad to see you.",
            "She will see you tomorrow.",
            "They'll see you Monday.",
            "Come and see you tomorrow",
            "I'll come by and see you tomorrow",
            "My boss wants to see you tomorrow.",
            "He said see you later.",
            "I'll never see you again.",
        ],
    )
    def test_see_you_in_a_sentence_stays_up(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # Anything but closing words in a farewell phrase's clause makes it part of a sentence. Each of these
            # ended the call: the word right before the phrase was an acknowledgement ("vale" in "la oferta vale"),
            # or not one of the words listed as tying "see you" into a sentence ("probably", "only", "down and").
            "La oferta vale hasta el lunes.",
            "El presupuesto vale hasta la semana que viene.",
            "Esto no vale hasta el lunes.",
            "My wife will probably see you tomorrow.",
            "My son can only see you on Monday.",
            "She can maybe see you next week.",
            "He'll definitely see you tomorrow.",
            "Can I come in and see you tomorrow",
            "Can I come down and see you tomorrow",
            "Can I come back and see you tomorrow",
            "The kids see you on Monday.",
            # A subject and a modal are not closing words either.
            "I'll probably see you tomorrow",
            # Nor what follows the phrase, a join left open included.
            "Okay see you tomorrow at the clinic with my son",
            "Vale hasta mañana tengo que llamar al banco",
            "See you tomorrow and",
        ],
    )
    def test_a_farewell_phrase_with_more_than_closing_words_in_its_clause_does_not_end_the_call(
        self, text: str
    ) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # Closing words before and after a farewell in its clause, or after it in clauses of their own. Each was
            # a retract: one with words after the farewell ended the call at the gate, yet took back a hangup
            # already open.
            "Hasta mañana gracias",
            "Vale hasta mañana gracias",
            "Hasta luego gracias",
            "Bye thanks",
            "Bye, and thanks",
            "Bye for now.",
            "Ok bye then.",
            "Adéu, gràcies.",
            "Fins ara, gràcies.",
            "See you tomorrow, take care.",
            "Bueno hasta mañana",
            "Sí hasta mañana",
            "Pues nada hasta mañana",
            "Gracias por todo hasta mañana",
            "Bueno, pues hasta mañana.",
            "Venga hasta mañana.",
            "Gràcies i fins demà",
            # Guards: closing words before it, as before.
            "Thanks mate see you",
            "cheers see you",
            "Thanks and see you later",
            "I'll see you tomorrow then, bye",
            "I'll see you tomorrow then.",
            "Okay that's it see you",
        ],
    )
    def test_a_farewell_with_closing_words_around_it_ends_the_call(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "goodbye"
        assert _caller_ends_call(text)

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            # Partials of a farewell phrase are still growing into a goodbye.
            ("see you la", "pending"),
            ("thanks see you to", "pending"),
            ("vale hasta ma", "pending"),
            # As before: a bare growing word, an acknowledgement, a word that is no farewell.
            ("see", "pending"),
            ("Al", "pending"),
            ("see you at", "retract"),
            ("no", "retract"),
        ],
    )
    def test_farewell_phrase_partials(self, text: str, kind: str) -> None:
        assert _hangup_utterance_kind(text) == kind

    @pytest.mark.parametrize(
        ("text", "answers"),
        [
            ("Alright.", True),
            ("Bye.", True),
            # A final that is still a partial of an ack answers the goodbye the same way.
            ("Al", True),
            ("Oka", True),
            ("vale gracias ad", True),
            # Closing words after the farewell in its clause answer it too; a sentence around a farewell does not.
            ("Hasta mañana gracias", True),
            ("Bye thanks", True),
            ("La oferta vale hasta el lunes.", False),
            ("Wait.", False),
            ("No.", False),
            ("What's my order?", False),
            ("", False),
        ],
    )
    def test_what_answers_a_farewell(self, text: str, answers: bool) -> None:
        assert voice_session_module._answers_farewell(text) is answers

    @pytest.mark.parametrize(
        "text",
        [
            # A bare "hablamos" is also "we talked" and "let's talk": it parts with nothing, as at 75fc71d7. Each ended
            # the call: "Sí, ya hablamos." answering "¿Ya habló con su gestor?" hung up on the caller.
            "Sí, ya hablamos.",
            "Ya hablamos.",
            "Bueno, ya hablamos.",
            "El lunes hablamos.",
            "Mañana hablamos.",
            "Pues nada, hablamos.",
            "Venga, hablamos.",
        ],
    )
    def test_a_bare_hablamos_does_not_end_the_call(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            # Still growing into "hablamos luego": it neither ends the call nor takes back an open hangup.
            ("Hablamos.", "pending"),
            ("Sí, hablamos.", "pending"),
            ("Gracias, hablamos.", "pending"),
            # Guards: "hablamos" with a time after it still parts.
            ("Hablamos luego.", "goodbye"),
            ("Vale, hablamos mañana.", "goodbye"),
        ],
    )
    def test_hablamos_with_a_time_after_it_parts(self, text: str, kind: str) -> None:
        assert _hangup_utterance_kind(text) == kind
        assert _caller_ends_call(text) is (kind == "goodbye")

    @pytest.mark.parametrize(
        ("heard", "said", "line"),
        [
            # The sentence the caller cut into, as it went on.
            (
                "Claro. ¿Hasta qué día",
                "Claro. ¿Hasta qué día necesita la reserva? Así lo anoto.",
                "Claro. ¿Hasta qué día necesita la reserva?",
            ),
            ("Great. Are you coming in", "Great. Are you coming in tomorrow?", "Great. Are you coming in tomorrow?"),
            ("Perfecto, lo", "Perfecto, lo anoto. ¿Algo más?", "Perfecto, lo anoto."),
            # Heard as segments joined without their space.
            ("Sure.Are you", "Sure. Are you coming in tomorrow?", "Sure. Are you coming in tomorrow?"),
            # Not what was said: what was heard.
            ("Something else", "Sure. Are you coming in tomorrow?", "Something else"),
            # Cut right at a sentence's end: that sentence, not the next one, which nobody heard. A question heard to
            # its end stays the question (read on, "Hasta el viernes." would part) ...
            (
                "Claro. ¿Hasta qué día necesita la reserva?",
                "Claro. ¿Hasta qué día necesita la reserva? Así lo anoto.",
                "Claro. ¿Hasta qué día necesita la reserva?",
            ),
            (
                "Perfecto, queda reservado.",
                "Perfecto, queda reservado. ¡Hasta luego!",
                "Perfecto, queda reservado.",
            ),
            # ... and an unheard question is not asked (a farewell phrase would be read as the answer to it).
            ("Perfecto, lo anoto.", "Perfecto, lo anoto. ¿Hasta qué día la necesita?", "Perfecto, lo anoto."),
        ],
    )
    def test_a_cut_line_runs_to_the_end_of_the_sentence_it_was_cut_in(self, heard: str, said: str, line: str) -> None:
        assert voice_session_module._line_as_cut(heard, said) == line

    @pytest.mark.parametrize(
        ("attempt", "commit", "alike"),
        [
            ("okay but", "Okay, bye.", True),
            ("o k by", "Okay, bye.", True),
            ("thanks but", "Thanks, bye.", True),
            ("si a dios", "Sí, adiós.", True),
            # Past a sound before the first word.
            ("um okay", "Okay, bye.", True),
            ("eh vale", "Vale, adiós.", True),
            ("uh thanks", "Thanks, bye.", True),
            ("eh gracias", "Gracias, adiós.", True),
            ("oh okay", "Okay, bye.", True),
            ("ah perfecto", "Perfecto, gracias, adiós.", True),
            # Another word, or the same one spelled otherwise: the reply waits for its own final, up to the cap.
            ("okay so", "Vale, adiós.", False),
            ("okay so", "Bye.", False),
            ("ciao", "Chao.", False),
            ("pues", "Pos, adiós.", False),
            ("thank you", "Thanks, bye.", False),
            ("um", "Um.", False),
        ],
    )
    def test_two_transcripts_of_one_utterance_start_with_the_same_word(
        self, attempt: str, commit: str, alike: bool
    ) -> None:
        first = voice_session_module._first_spoken_word
        assert (bool(first(attempt)) and first(attempt) == first(commit)) is alike

    @pytest.mark.parametrize(
        ("text", "asked", "answers"),
        [
            # The goodbye the agent is hanging up on ends on a question: a farewell phrase said to it is the answer.
            ("Hasta el viernes.", "Perfecto. ¿Hasta qué día la necesita?", False),
            ("Sí, hasta el lunes.", "¿La necesita hasta el lunes?", False),
            ("See you on Monday.", "When can you come in?", False),
            # Thanks does not change that; a question cut before its "?" (a Spanish one opened) still asks.
            ("Gracias, hasta el lunes.", "¿La necesita hasta el lunes?", False),
            ("Hasta el viernes.", "Perfecto. ¿Hasta qué día la", False),
            # A farewell word still answers the goodbye; so does an acknowledgement.
            ("Hasta el viernes, adiós.", "Perfecto. ¿Hasta qué día la necesita?", True),
            # A question closed earlier in the line is not what it ends on.
            ("Hasta el viernes.", "¿Algo más? Perfecto, lo dejo anotado", True),
            ("Bye.", "Anything else?", True),
            ("Alright.", "Anything else?", True),
            # After a statement, the phrase answers it.
            ("Hasta el viernes.", "Perfecto, queda anotado. Adiós.", True),
        ],
    )
    def test_a_farewell_phrase_answering_a_question_does_not_answer_the_goodbye(
        self, text: str, asked: str, answers: bool
    ) -> None:
        assert voice_session_module._answers_farewell(text, asked) is answers

    @pytest.mark.parametrize(
        "text",
        [
            # "para" is "for" in a sentence, "stop" and "actually" everyday words: each kept the call up.
            "Vale, gracias, eso era todo para hoy. Adiós.",
            "Pues nada, era para eso. Gracias, adiós.",
            "Perfecto, gracias por llamar para avisar. Hasta luego.",
            "Para mañana está bien, gracias, adiós.",
            "Thanks, I'll stop by tomorrow. Bye.",
            "That's actually all, thanks, bye.",
            # "otra cosa" / "una cosa" negated: nothing else.
            "No, ninguna otra cosa, gracias. Adiós.",
            "Nada más, ninguna otra cosa. Hasta luego.",
            "Ni una cosa más, adiós.",
            # "Actually," opening a closing is a discourse marker: each kept the call up.
            "Actually, that's all. Bye.",
            "Actually, no, that's all. Bye.",
            "No, actually, that's it. Bye.",
            "Actually, I'm good. Bye.",
            "Actually, never mind. Bye.",
            "Oh, actually, that's all, thanks. Bye.",
            # "no thanks" and "no thank you" are closings: "no" and "thanks" were passed over before they were looked
            # for. Also in the clause of "actually".
            "Actually, no thanks. Bye.",
            "Actually no thank you, bye.",
            # Negated by a verb's "no" or a "no" after it, not only by "ninguna" / "ni" right before: each kept the
            # call up.
            "Otra cosa no, gracias. Adiós.",
            "No, no hay otra cosa. Adiós.",
            "No tengo otra cosa, gracias. Adiós.",
            "Nada, otra cosa no. Gracias, adiós.",
            "I don't have one more question, bye.",
            "There isn't another thing. Bye.",
            "I don't need one more thing, bye.",
            "No me queda otra cosa, gracias. Adiós.",
        ],
    )
    def test_a_retract_word_used_as_an_everyday_word_does_not_keep_the_call_up(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "goodbye"
        assert _caller_ends_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            # Said as a command, or a request not negated: a retract before, and still.
            "Para.",
            "Para, para, espera.",
            "Para. Una cosa más.",
            "Vale, para. Adiós.",
            "No, para.",
            "Para, adiós.",
            "Adiós, para.",
            "Gracias, pero para. Adiós.",
            "Stop. Bye.",
            "Ok stop, bye.",
            "Actually.",
            "Actually, wait. Bye.",
            "Bye, actually.",
            "No, una cosa más.",
            "Adiós, una cosa más.",
            "Gracias, otra cosa. Adiós.",
            # "Actually" that opens no closing, or a closing then a request.
            "Actually, I need to change my address. Bye.",
            "Actually, never mind, one more thing.",
            "Actually no, wait.",
            "Actually, that's all. Wait.",
            # Only "actually" opens a closing; "stop" and "para" stay commands.
            "Stop, that's all. Bye.",
            "Para, eso es todo. Adiós.",
            # A "no" that is not a verb's: the interjection with its comma lost, or before something else.
            "No una cosa más, adiós.",
            "Oh no one more thing bye",
            "No I have one more question bye",
            "Una cosa no entiendo, adiós.",
            "Una cosa nada más, gracias. Adiós.",
            # A negation of another verb, further back in the clause: each ended the call.
            "Never mind one more thing bye",
            "No quiero molestar pero tengo otra cosa, adiós.",
            "I don't know one more thing bye",
            "No entiendo una cosa, adiós.",
        ],
    )
    def test_a_retract_said_as_one_still_keeps_the_call_up(self, text: str) -> None:
        assert _hangup_utterance_kind(text) == "retract"
        assert not _caller_ends_call(text)


class TestHangupCutsToolBeats:
    """A tool beat is the pause before the next step's speech. A turn that hangs up has no next step, and the
    hangup waits on the turn's TTS tasks as on its goodbye: once the hangup begins, no beat holds the line."""

    async def test_a_hangup_after_a_filler_does_not_wait_out_its_beat(self) -> None:
        async def lookup() -> str:
            # Back once the phrase has been said and only its beat is left, waiting.
            await _until(lambda: "One moment." in tts.synthesized_texts and session._speech.tasks == {session._speech.tail})
            return "Order 1002 ships tomorrow."

        model = _Model(_tool_only("lookup"), _tool_only("end_call", "c2"))
        session, stt, tts = _session(
            model,
            tools=[lookup, Tool(name="end_call", handler=_committing_end_call)],
            filler=FillerConfig(phrases=["One moment."], delay_secs=0.0),
            tool_beat_secs=60,
            hangup_grace_secs=0.05,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="That's all, bye."))
        await asyncio.wait_for(call, timeout=5.0)
        assert session.closed
        assert tts.synthesized_texts == ["One moment.", "Goodbye."]

    async def test_a_goodbye_said_with_the_hangup_tool_gets_no_beat(self) -> None:
        goodbye = Message(
            role="assistant",
            content=[TextContent(text="Goodbye."), ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        )
        session, stt, tts = _session(
            _Model(goodbye),
            tools=[Tool(name="end_call", handler=_committing_end_call)],
            tool_beat_secs=60,
            hangup_grace_secs=0.05,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="That's all, bye."))
        await asyncio.wait_for(call, timeout=5.0)
        assert session.closed
        assert tts.synthesized_texts == ["Goodbye."]

    async def test_a_hangup_the_gate_refuses_keeps_its_beat(self) -> None:
        # The caller only said "Thanks.": commit_hangup refuses, so the turn does not end the call and the step after
        # the tool waits its beat. Naming the tool end_call ended the beat before its handler ran.
        beat = 0.5
        said: dict[str, float] = {}
        results: list[bool] = []

        class TimedTTS(MockTTS):
            async def synthesize(self, text):
                said.setdefault("next" if "anything else" in text else "first", time.monotonic())
                async for chunk in super().synthesize(text):
                    yield chunk

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller did not say goodbye. Do not hang up."

        first = Message(
            role="assistant",
            content=[TextContent(text="Glad I could help."), ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        )
        session, stt, _tts = _session(
            _Model(first, "Is there anything else I can do?"),
            tts=TimedTTS(),
            tools=[Tool(name="end_call", handler=end_call)],
            tool_beat_secs=beat,
            hangup_grace_secs=0.05,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Thanks."))
        await _until(lambda: "next" in said)
        assert results == [False]
        assert said["next"] - said["first"] >= beat - COARSE_TICK
        assert not session._turn_call_ending.is_set()
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    @pytest.mark.parametrize("ending", ["commit_hangup", "transfer_call"])
    async def test_a_call_ending_the_caller_takes_back_gives_the_beat_back(self, ending: str) -> None:
        # A lookup and a hangup past its gate (or a transfer) in one batch: the call ending cut the beat after "Glad
        # I could help.", and the caller's "wait" takes it back while the lookup runs. The step after the lookup
        # followed the line at once, and a transfer taken back left the turn ending the call.
        beat = 0.5
        said: dict[str, float] = {}
        results: list[str] = []
        lookup_done = asyncio.Event()

        class TimedTTS(MockTTS):
            async def synthesize(self, text):
                said.setdefault("next" if "anything else" in text else "first", time.monotonic())
                async for chunk in super().synthesize(text):
                    yield chunk

        async def lookup() -> str:
            await asyncio.wait_for(lookup_done.wait(), timeout=5.0)
            return "Found it."

        async def end_call() -> str:
            results.append(await _committing_end_call())
            return results[-1]

        async def transfer() -> str:
            session = current_voice_session()
            assert session is not None
            session.transfer_call("+34931234567")
            return "Transferring."

        second = (
            Tool(name="end_call", handler=end_call)
            if ending == "commit_hangup"
            else Tool(name="transfer", handler=transfer)
        )
        first = Message(
            role="assistant",
            content=[
                TextContent(text="Glad I could help."),
                ToolUseContent(id="c0", name="lookup", input={}),
                ToolUseContent(id="c1", name=second.name, input={}),
            ],
            stop_reason="tool_use",
        )
        session, stt, _tts = _session(
            _Model(first, "Is there anything else I can do?"),
            tts=TimedTTS(),
            tools=[Tool(name="lookup", handler=lookup), second],
            tool_beat_secs=beat,
            hangup_grace_secs=1.0,
        )

        dialled: list[str] = []

        async def transferer(to: str) -> None:
            dialled.append(to)

        session.call_transferer = transferer
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Okay, bye."))
        if ending == "commit_hangup":
            await _until(lambda: session._turn_call_ending.is_set())
        else:
            await _until(lambda: session._end_call_task is not None)
        # Over "Glad I could help." still playing, the "wait" would barge in and cancel the turn, lookup and all.
        await _until(lambda: not session._assistant_audio_playing)
        await stt.inject(TranscriptEvent(type="partial", text="wait one more"))
        if ending == "commit_hangup":
            await _until(lambda: bool(results))
            assert results == ["Do not hang up. Keep helping."]
        else:
            await _until(lambda: session._end_call_task is None)
        assert not session._turn_call_ending.is_set()
        lookup_done.set()
        await _until(lambda: "next" in said)
        assert said["next"] - said["first"] >= beat - COARSE_TICK
        assert not session.closed and dialled == []
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    @pytest.mark.parametrize("filler_tools", [None, ["other"]])
    async def test_a_tool_that_is_not_a_hangup_keeps_its_beat(self, filler_tools: list[str] | None) -> None:
        # Guard: the beat before the result stays, also for a tool left out of ``filler.tools`` (its filler is
        # blocked the way a hangup's is).
        beat = 0.5
        said: dict[str, float] = {}

        class TimedTTS(MockTTS):
            async def synthesize(self, text):
                # The step after a tool may open with a hesitation sound.
                said["result" if "ships" in text else "checking"] = time.monotonic()
                async for chunk in super().synthesize(text):
                    yield chunk

        async def lookup() -> str:
            return "Order 1002 ships tomorrow."

        checking = Message(
            role="assistant",
            content=[TextContent(text="Let me check."), ToolUseContent(id="c1", name="lookup", input={})],
            stop_reason="tool_use",
        )
        session, stt, tts = _session(
            _Model(checking, "It ships tomorrow."),
            tts=TimedTTS(),
            tools=[lookup],
            filler=FillerConfig(phrases=["One moment."], delay_secs=0.0, tools=filler_tools),
            tool_beat_secs=beat,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Where is my order?"))
        await _until(lambda: "result" in said)
        assert said["result"] - said["checking"] >= beat - COARSE_TICK
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)


class TestHangupFillerAndRearm:
    @pytest.mark.parametrize(("reply", "spoken", "expected"), [("ca", None, "Adéu."), ("follow", "en", "Goodbye.")])
    async def test_fallback_farewell_uses_the_reply_language(self, reply, spoken, expected) -> None:
        session, _, tts = _session(
            _Model(), tracker=FakePlaybackTracker(), audio_input=AudioInputConfig(language="es"), reply_language=reply
        )
        if spoken:
            session.set_spoken_language(spoken)
        session._active_turn_user_text = "Adéu."
        assert await session.commit_hangup()
        assert tts.synthesized_texts == [expected]
        await session.close()

    @pytest.mark.parametrize(("heard", "expected"), [("es", "Adiós."), ("ca", "Adéu."), (None, "Goodbye.")])
    async def test_fallback_farewell_with_a_transcriber_that_detects_the_language(self, heard, expected) -> None:
        """``language="multi"`` names no language: the farewell is in the one the transcriber reported."""

        async def hang_up() -> bool:
            return await current_voice_session().commit_hangup()

        session, stt, tts = _session(
            _Model("Claro.", _tool_call("hang_up"), ""), tools=[hang_up], audio_input=AudioInputConfig(language="multi")
        )
        call = await _call(session, [])
        await stt.inject(TranscriptEvent(type="committed", text="Quiero cambiar mi cita, por favor.", language=heard))
        await _until(lambda: "Claro." in tts.synthesized_texts and not session._assistant_active)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await asyncio.wait_for(call, timeout=5.0)
        assert tts.synthesized_texts == ["Claro.", expected]

    async def test_a_goodbye_the_caller_takes_back_is_one_line(self) -> None:
        async def hang_up() -> bool:
            return await current_voice_session().commit_hangup()

        session, stt, tts = _session(_Model(_tool_call("hang_up"), "Go on."), tools=[hang_up], hangup_grace_secs=0.5)
        call = await _call(session, [])
        await stt.inject(TranscriptEvent(type="committed", text="No, that's all, thanks. Bye."))
        await _until(lambda: tts.synthesized_texts == ["Goodbye."])
        await asyncio.sleep(0.1)
        await stt.inject(TranscriptEvent(type="committed", text="Wait, I have another question."))
        await _until(lambda: "Go on." in tts.synthesized_texts and _turn_over(session))
        assert [e.text for e in session.transcript].count("Goodbye.") == 1
        await stt.finish()
        await asyncio.wait_for(call, timeout=5.0)

    async def test_hangup_stops_a_filler_beat_already_waiting(self, monkeypatch) -> None:
        session, _, _ = _session(_Model(), tracker=FakePlaybackTracker(), tool_beat_secs=5.0, hangup_grace_secs=0.05)
        waiting = asyncio.Event()
        wait_for_beat = session._await_tool_beat

        async def beat() -> None:
            waiting.set()
            await wait_for_beat()

        monkeypatch.setattr(session, "_await_tool_beat", beat)
        session._turn_tool_seen_at = time.monotonic()
        await session._speak_filler("One moment.", "lookup")
        await asyncio.wait_for(waiting.wait(), timeout=2.0)
        session._active_turn_user_text = "Goodbye."
        try:
            assert await asyncio.wait_for(session.commit_hangup(), timeout=2.0)
        finally:
            await session.close()

    async def test_ack_partial_does_not_cancel_commit(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.35)

        async def ack() -> None:
            await asyncio.sleep(0.05)
            session._caller.partial_text = "Alright."
            session._caller.partial_at = time.monotonic()

        session._caller.settled_at = time.monotonic()
        asyncio.create_task(ack())
        assert await session.commit_hangup() is True
        assert session._end_call_task is not None

    @pytest.mark.parametrize(
        "text", ["Wait. One more thing.", "Por favor para de hablar. Adiós.", "Un… momento. Adiós."]
    )
    async def test_wait_partial_cancels_commit(self, text: str) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=1.0)

        async def retract() -> None:
            await asyncio.sleep(0.05)
            session._caller.partial_text = text
            session._caller.partial_at = time.monotonic()

        session._caller.settled_at = time.monotonic()
        asyncio.create_task(retract())
        assert await session.commit_hangup() is False
        assert session._end_call_task is None
        assert session._hangup_retracted

    async def test_no_filler_and_framework_farewell_when_the_model_skips_text(self) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only()),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.2,
            filler=_HANGUP_FILLER,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert "Goodbye." in tts.synthesized_texts
        assert "One moment." not in tts.synthesized_texts
        assert not any(entry.filler for entry in session.transcript)

    async def test_custom_hangup_tool_name_also_skips_filler(self) -> None:
        async def finish_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "cancelled"
            return "ended"

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only("finish_call")),
            tools=[finish_call],
            tracker=tracker,
            hangup_grace_secs=0.25,
            filler={**_HANGUP_FILLER, "soft_timeout_secs": 0.08},
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        # A deadline, not a measure: the call ends in about 0.8 s (0.25 s window, 0.4 s tail), also under load. A
        # refused hangup would never end it (the model calls the tool again until ``max_iter``), and a goodbye
        # that never drained ends it at the 20 s cap: both still fail here.
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert "One moment." not in tts.synthesized_texts
        assert "Goodbye." in tts.synthesized_texts

    async def test_model_goodbye_before_the_tool_is_left_alone(self) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            assert await session.commit_hangup()
            return "Ending the call."

        spoken = Message(
            role="assistant",
            content=[
                TextContent(text="Talk soon."),
                ToolUseContent(id="c1", name="end_call", input={}),
            ],
            stop_reason="tool_use",
        )
        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(spoken),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.15,
            filler=_HANGUP_FILLER,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert "Talk soon." in tts.synthesized_texts
        assert "Goodbye." not in tts.synthesized_texts
        assert "One moment." not in tts.synthesized_texts

    async def test_spanish_farewell(self) -> None:
        session, _stt, tts = _session(_Model(), hangup_grace_secs=0.05)
        session.audio_input.language = "es"
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is True
        assert "Adiós." in tts.synthesized_texts

    @pytest.mark.parametrize(
        ("reply_language", "hint", "spoken", "farewell"),
        [
            # The reply is pinned to Spanish; the speech hint says English. The caller hears Spanish.
            ("es", "en", None, "Adiós."),
            # The reply follows the caller, who speaks Catalan.
            ("follow", "en", "ca", "Adéu."),
            # The reply follows the caller, and nothing says what they speak: the hint, as before.
            ("follow", "es", None, "Adiós."),
            # Unset: the reply is pinned to the hint, whatever the caller was heard speaking.
            (None, "en", "es", "Goodbye."),
        ],
    )
    async def test_the_farewell_is_said_in_the_reply_language(
        self, reply_language: str | None, hint: str, spoken: str | None, farewell: str
    ) -> None:
        session, _stt, tts = _session(_Model(), hangup_grace_secs=0.05, reply_language=reply_language)
        session.audio_input.language = hint
        if spoken is not None:
            session.set_spoken_language(spoken)
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is True
        assert tts.synthesized_texts == [farewell]

    async def test_ack_during_hangup_still_drops_without_another_model_turn(self) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        model = _Model(_tool_only(), "Goodbye.")
        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            model,
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.45,
            filler=_HANGUP_FILLER,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Alright."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert "One moment." not in tts.synthesized_texts
        assert "Goodbye." in tts.synthesized_texts
        last_users = [m.collect_text() for call_messages in model.calls for m in call_messages if m.role == "user"]
        assert all("Alright" not in text for text in last_users)

    @pytest.mark.parametrize("prefix", ["Al", "Alri", "Oka"])
    async def test_a_final_unfinished_ack_does_not_start_a_turn_while_hanging_up(self, prefix: str) -> None:
        # The hangup wait reads a final "Al" as no retract, so the turn running commit_hangup must not be cut for a
        # new turn on it either.
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        model = _Model(_tool_only(), "Still here.")
        session, stt, tts = _session(model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=1.5)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: session._hangup_open)
        # Past the window where a two-word commit right after the last is dropped as a trailing crumb: the detector
        # takes this one as a turn.
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        assert session._hangup_open and not session.closed
        await stt.inject(TranscriptEvent(type="committed", text=prefix))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert results == [True]
        assert len(model.calls) == 1
        assert "Still here." not in tts.synthesized_texts

    async def test_a_held_unfinished_ack_that_expires_does_not_start_a_turn_while_hanging_up(self) -> None:
        held = asyncio.Event()

        class HoldingDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if text == "Oka":
                    held.set()
                    return CommitDecision(action=CommitAction.HOLD, text=text, reason="test", hold_timeout_secs=0.1)
                return await super().on_committed(text, state)

        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        model = _Model(_tool_only(), "Still here.")
        session, stt, tts = _session(model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=1.5)
        session.turn_detector = HoldingDetector()
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Oka"))
        await asyncio.wait_for(held.wait(), timeout=2.0)
        await asyncio.wait_for(call, timeout=4.0)
        assert session.closed
        assert results == [True]
        assert len(model.calls) == 1
        assert "Still here." not in tts.synthesized_texts

    async def test_cancel_then_retract_stays_up_and_a_later_goodbye_rearms(self) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        model = _Model(_tool_only(), "Sure, what else?", "It is packed.", "Goodbye.")
        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            model,
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.8,
            filler=_HANGUP_FILLER,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)

        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Wait. One more thing."))
        await _until(lambda: "Sure, what else?" in _texts(events))
        await asyncio.sleep(0.3)
        assert not session.closed
        assert session._end_call_task is None or session._end_call_task.done()
        assert "One moment." not in tts.synthesized_texts

        await stt.inject(TranscriptEvent(type="committed", text="What's my order?"))
        await _until(lambda: "It is packed." in _texts(events))
        await asyncio.sleep(0.2)
        assert not session.closed

        await stt.inject(TranscriptEvent(type="committed", text="Bye."))
        await _until(lambda: "Goodbye." in _texts(events))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed

    @pytest.mark.parametrize(
        "line",
        [
            "Pero no puedo hacer nada hasta el lunes.",
            "Molt bé fins ara.",
            "Please speak again.",
            "La oferta vale hasta el lunes.",
            "My wife will probably see you tomorrow.",
        ],
    )
    async def test_a_statement_ending_on_a_farewell_phrase_cancels_an_open_hangup(self, line: str) -> None:
        # A preposition farewell after a word of the sentence ("nada hasta el lunes") answered the goodbye: the call
        # ended on the caller.
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        model = _Model(_tool_only(), "Entiendo, lo miro.")
        session, stt, _tts = _session(model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=1.5)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Vale, gracias, adiós."))
        await _until(lambda: session._hangup_open)
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        await stt.inject(TranscriptEvent(type="committed", text=line))
        await _until(lambda: session.closed or "Entiendo, lo miro." in _texts(events), timeout=4.0)
        # The caller's line cut the turn that was hanging up, and the next one answers it.
        assert not session.closed
        assert True not in results
        await stt.finish()
        await asyncio.wait_for(call, timeout=5.0)

    async def test_a_statement_ending_on_a_farewell_phrase_does_not_rearm_a_retracted_hangup(self) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        model = _Model(_tool_only(), "Claro, dígame.", "Lo siento mucho, voy a revisarlo.")
        session, stt, _tts = _session(
            model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=0.8, filler=_HANGUP_FILLER
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: "Claro, dígame." in _texts(events))
        assert session._hangup_attempted and not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="No me llega nada hasta el lunes."))
        # The turn's rearm check runs before its reply is done.
        await _until(lambda: "Lo siento mucho, voy a revisarlo." in _texts(events))
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=5.0)

    @pytest.mark.parametrize(
        ("question", "line", "hangs_up"),
        [
            # The caller answers the agent's question with the words of a farewell phrase: the hangup they took back
            # came back on the answer, and the call ended mid-booking.
            ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes.", False),
            ("Claro. ¿La necesita hasta el lunes?", "Sí, hasta el lunes.", False),
            ("Claro. ¿Ya habló con su gestor?", "Sí, ya hablamos.", False),
            # Guards: a farewell word in the answer still ends the call, and so does the phrase after a statement.
            ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes, adiós.", True),
            ("Claro, queda anotado.", "Hasta el viernes.", True),
        ],
    )
    async def test_a_farewell_phrase_answering_a_question_does_not_rearm_a_retracted_hangup(
        self, question: str, line: str, hangs_up: bool
    ) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        model = _Model(_tool_only(), question, "Perfecto, queda anotado.")
        session, stt, _tts = _session(
            model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=0.8, filler=_HANGUP_FILLER
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: question in _texts(events))
        assert session._hangup_attempted and not session.closed
        # Heard to its end: a line said over the turn still finishing would cut it, and this tracker plays nothing,
        # so the question would leave the transcript as unheard.
        await _until(lambda: not session._assistant_active)
        await stt.inject(TranscriptEvent(type="committed", text=line))
        if hangs_up:
            await asyncio.wait_for(call, timeout=5.0)
            assert session.closed
            return
        # The turn's rearm check runs before its reply is done.
        await _until(lambda: "Perfecto, queda anotado." in _texts(events))
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=5.0)

    @pytest.mark.parametrize(
        ("question", "line", "hangs_up"),
        [
            # The caller cuts into the agent's question to answer it. What played of it stops before its "?": the
            # hangup they took back came back on the answer.
            ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes.", False),
            ("Sure. Are you coming in tomorrow?", "Yes, see you tomorrow.", False),
            # Guard: a statement cut the same way leaves the phrase a goodbye.
            ("Claro, queda anotado para el viernes.", "Hasta el viernes.", True),
        ],
    )
    async def test_a_farewell_phrase_cutting_into_a_question_does_not_rearm_a_retracted_hangup(
        self, question: str, line: str, hangs_up: bool
    ) -> None:
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        model = _Model(_tool_only(), question, "Perfecto, queda anotado.")
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            model, tools=[end_call], tracker=tracker, hangup_grace_secs=0.8, filler=_HANGUP_FILLER
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: question in _texts(events))
        await _until(lambda: not session._is_speaking)
        # Three quarters of the question has played when the caller answers over it.
        tracker.played = sum(size for _, size in session._heard_segments()) * 3 // 4
        tracker.playing = True
        cuts = sum(isinstance(e, SessionInterrupted) for e in events)
        await stt.inject(TranscriptEvent(type="committed", text=line))
        await _until(lambda: sum(isinstance(e, SessionInterrupted) for e in events) > cuts)
        tracker.playing = False
        if hangs_up:
            await asyncio.wait_for(call, timeout=10.0)
            assert session.closed
            return
        await _until(lambda: "Perfecto, queda anotado." in _texts(events))
        heard = [e.text for e in session.transcript if e.role == "assistant" and not e.filler]
        assert question not in heard
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @staticmethod
    async def _refused_goodbye(*replies: str | Message, said: str = "¡Gracias a usted, hasta luego!", **kwargs):
        """ "¿Algo más?" → "Gracias, nos vemos." is let through as an answer: the model says ``said`` and calls the
        tool, and the gate refuses it. ``replies`` follow."""
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "Do not hang up. Keep helping."

        farewell = Message(
            role="assistant",
            content=[TextContent(text=said), ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        )
        model = _Model("Hecho. ¿Algo más?", farewell, "", *replies)
        tracker = FakePlaybackTracker()
        tools = [end_call, *kwargs.pop("tools", [])]
        session, stt, _tts = _session(model, tools=tools, tracker=tracker, hangup_grace_secs=0.3, **kwargs)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Quería reservar una mesa."))
        await _until(lambda: "Hecho. ¿Algo más?" in _texts(events))
        await _until(lambda: not session._assistant_active)
        await stt.inject(TranscriptEvent(type="committed", text="Gracias, nos vemos."))
        await _until(lambda: said in _texts(events))
        await _until(lambda: not session._assistant_active)
        assert results == [False]
        assert not session.closed
        return session, stt, tracker, model, events, call, results

    @staticmethod
    async def _past_backchannel_window(session: VoiceSession) -> None:
        grace = voice_session_module._BACKCHANNEL_GRACE_SECS
        await _until(lambda: _session_now() - session._last_assistant_active_at > grace)

    @pytest.mark.parametrize(
        ("line", "next_reply", "hangs_up"),
        [
            # The agent said goodbye on a hangup the gate refused: the caller's goodbye ends the call, whether the
            # model calls the tool again or only says goodbye ...
            ("Adiós.", "tool", True),
            ("Adiós.", "¡Adiós!", True),
            # ... and a plain acknowledgement of that goodbye is missed, safely: a turn like any other, whose call to
            # the tool the gate refuses and which the rearm does not end. The caller's next goodbye ends the call.
            ("Vale.", "tool", False),
            ("Vale.", "De nada.", False),
            # Guard: anything else keeps the call up.
            ("Espera, una cosa más.", "Claro, dígame.", False),
        ],
    )
    async def test_a_hangup_refused_for_answering_a_question_still_ends_on_the_next_goodbye(
        self, line: str, next_reply: str, hangs_up: bool
    ) -> None:
        session, stt, _tracker, _model, events, call, results = await self._refused_goodbye(
            _tool_only(call_id="c2") if next_reply == "tool" else next_reply
        )
        # Past the backchannel window: an acknowledgement is a turn.
        await self._past_backchannel_window(session)
        await stt.inject(TranscriptEvent(type="committed", text=line))
        if hangs_up:
            await asyncio.wait_for(call, timeout=10.0)
            assert session.closed
            assert results == ([False, True] if next_reply == "tool" else [False])
            return
        if next_reply == "tool":
            await _until(lambda: results == [False, False])
            await _until(lambda: not session._assistant_active and session._turn_finalized_ok)
        else:
            await _until(lambda: next_reply in _texts(events))
        assert any(e.role == "user" and e.text == line for e in session.transcript)
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize(
        "heard",
        [
            "Perfecto,",
            # Cut right at the end of the sentence before the goodbye (read as the whole line, it ended the call).
            "Perfecto, queda reservado.",
            "Perfecto, queda reservado. ¡Hasta",
        ],
    )
    async def test_an_acknowledgement_over_a_refused_goodbye_is_a_backchannel(self, heard: str) -> None:
        # Said while the agent's goodbye plays, "Vale." is a backchannel wherever it falls: dropped, and the reply
        # plays on. It cut the reply and was a turn, and ended the call once the goodbye had started.
        said = "Perfecto, queda reservado. ¡Hasta luego!"
        session, stt, tracker, model, events, call, results = await self._refused_goodbye(
            _tool_only(call_id="c2"), said=said
        )
        # The reply is still playing, up to ``heard``.
        segments = session._heard_segments()
        total = sum(size for _, size in segments)
        tracker.played = next(n for n in range(total + 1) if map_played_bytes_to_text(segments, n) == heard)
        tracker.playing = True
        cuts = sum(isinstance(e, SessionInterrupted) for e in events)
        calls = len(model.calls)
        await stt.inject(TranscriptEvent(type="committed", text="Vale."))
        await _until(
            lambda: (
                session._caller.consumed == "Vale."
                or sum(isinstance(e, SessionInterrupted) for e in events) > cuts
                or session._end_call_task is not None
            )
        )
        assert session._caller.consumed == "Vale."
        assert sum(isinstance(e, SessionInterrupted) for e in events) == cuts
        assert len(model.calls) == calls
        assert not any(e.role == "user" and e.text == "Vale." for e in session.transcript)
        assert session._end_call_task is None and not session.closed and results == [False]
        tracker.playing = False
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize("filler", [False, True])
    @pytest.mark.parametrize("moment", ["playing", "past_the_window"])
    async def test_an_acknowledgement_during_a_lookup_after_a_refused_goodbye_cuts_nothing(
        self, filler: bool, moment: str
    ) -> None:
        # After the refused goodbye the caller asks something, and the agent looks it up: a hold line said before
        # the tool, or the session's filler while it runs. "Vale." to it is a backchannel, as on any other lookup.
        # It cut the turn and cancelled the lookup, and after the filler it ended the call.
        lookups: list[str] = []
        release = asyncio.Event()

        async def lookup() -> str:
            lookups.append("start")
            try:
                await asyncio.wait_for(release.wait(), timeout=10.0)
            except BaseException as e:
                lookups.append(type(e).__name__)
                raise
            lookups.append("done")
            return "Reserva 4411."

        hold = "Un momento, que lo consulto."
        first = (
            _tool_only("lookup", "L1")
            if filler
            else Message(
                role="assistant",
                content=[TextContent(text=hold), ToolUseContent(id="L1", name="lookup", input={})],
                stop_reason="tool_use",
            )
        )
        extra = {"filler": {**_HANGUP_FILLER, "message": "Un momento, lo compruebo."}} if filler else {}
        session, stt, tracker, model, events, call, results = await self._refused_goodbye(
            first, "Su número de reserva es el 4411.", tools=[Tool(name="lookup", handler=lookup)], **extra
        )
        await self._past_backchannel_window(session)
        await stt.inject(TranscriptEvent(type="committed", text="Espera, ¿me dices el número de reserva?"))
        await _until(lambda: lookups == ["start"])
        line = "Un momento, lo compruebo." if filler else hold
        await _until(lambda: line in session._spoken_assistant_text() and bool(session._turn_tts_segment_records))
        tracker.played = tracker.emitted_bytes
        tracker.playing = moment == "playing"
        if moment == "past_the_window":
            await self._past_backchannel_window(session)
        # Not a crumb of the question's commit.
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        calls = len(model.calls)
        await stt.inject(TranscriptEvent(type="committed", text="Vale."))
        await _until(
            lambda: session._caller.consumed == "Vale." or lookups != ["start"] or session._end_call_task is not None
        )
        assert session._caller.consumed == "Vale."
        assert lookups == ["start"] and len(model.calls) == calls
        tracker.playing = False
        release.set()
        await _until(lambda: any("Su número de reserva es el 4411." in text for text in _texts(events)))
        assert lookups == ["start", "done"]
        assert session._end_call_task is None and not session.closed and results == [False]
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    async def test_an_acknowledgement_after_a_retracted_hangup_keeps_the_call(self) -> None:
        # The caller's speech took the hangup back ("pero"), and the final is "Vale.": an acknowledgement of a
        # hangup no longer open ends nothing. It ended the call on the goodbye said with that hangup.
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "Do not hang up. Keep helping."

        farewell = Message(
            role="assistant",
            content=[
                TextContent(text="¡Gracias a usted, hasta luego!"),
                ToolUseContent(id="c1", name="end_call", input={}),
            ],
            stop_reason="tool_use",
        )
        model = _Model(farewell, "", "De nada.")
        session, stt, _tts = _session(model, tools=[end_call], tracker=FakePlaybackTracker(), hangup_grace_secs=1.5)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Vale, gracias, adiós."))
        await _until(lambda: session._hangup_open)
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        await stt.inject(TranscriptEvent(type="partial", text="pero"))
        await _until(lambda: results == [False] and not session._assistant_active and session._turn_finalized_ok)
        await stt.inject(TranscriptEvent(type="committed", text="Vale."))
        # Dropped as a backchannel, or a turn whose rearm has run once its reply is out.
        await _until(
            lambda: (
                session._caller.consumed == "Vale."
                or session._end_call_task is not None
                or "De nada." in _texts(events)
            )
        )
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize("in_window", [True, False])
    @pytest.mark.parametrize(
        "hold",
        [
            "Un moment, que ho consulto. Fins ara.",
            "Ok, I'm putting you on hold. Bye for now.",
            "Back in a sec. Bye!",
            "Hang on, I'll be back in a moment. See you soon.",
            "Fins aviat.",
        ],
    )
    async def test_an_acknowledgement_after_a_retracted_hangup_takes_no_later_line_for_a_goodbye(
        self, hold: str, in_window: bool
    ) -> None:
        # The caller took a hangup back; later the agent says a line that ends like a farewell, and the caller says
        # "Vale." to it. An acknowledgement is no goodbye: the call stays up, as it did before. It ended on the hold
        # line, whether "Vale." came within the backchannel window (dropped, not made a turn) or after it (a turn,
        # which the rearm does not end).
        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            return "Ending the call." if ok else "Do not hang up. Keep helping."

        model = _Model(_tool_only(), "Claro, dígame.", hold, "Su saldo es de 100 euros.")
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(model, tools=[end_call], tracker=tracker, hangup_grace_secs=0.8)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Espera, una cosa más."))
        await _until(lambda: "Claro, dígame." in _texts(events))
        await _until(lambda: not session._assistant_active)
        assert session._hangup_attempted and not session._hangup_open
        await stt.inject(TranscriptEvent(type="committed", text="¿Cuál es mi saldo?"))
        await _until(lambda: hold in _texts(events))
        await _until(lambda: not session._assistant_active)
        if not in_window:
            grace = voice_session_module._BACKCHANNEL_GRACE_SECS
            await _until(lambda: _session_now() - session._last_assistant_active_at > grace)
        await stt.inject(TranscriptEvent(type="committed", text="Vale."))
        # Dropped, or a turn whose rearm has run once its reply is out.
        await _until(
            lambda: (
                session._caller.consumed == "Vale."
                or session._end_call_task is not None
                or "Su saldo es de 100 euros." in _texts(events)
            )
        )
        assert session._end_call_task is None
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize(
        ("line", "cut", "hangs_up"),
        [
            ("Hasta el viernes.", False, False),
            # Cut while the question plays: the window reads the line the agent was saying.
            ("Hasta el viernes.", True, False),
            ("Hasta el viernes, adiós.", False, True),
        ],
    )
    async def test_a_farewell_phrase_answering_the_goodbyes_question_cancels_an_open_hangup(
        self, line: str, cut: bool, hangs_up: bool
    ) -> None:
        # The line the agent hung up on ends on a question: a farewell phrase said to it is the caller's answer, not
        # a goodbye. It answered the goodbye, and the call ended on it.
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        asking = Message(
            role="assistant",
            content=[
                TextContent(text="Perfecto. ¿Hasta qué día la necesita?"),
                ToolUseContent(id="c1", name="end_call", input={}),
            ],
            stop_reason="tool_use",
        )
        model = _Model(asking, "Entiendo, lo miro.")
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(model, tools=[end_call], tracker=tracker, hangup_grace_secs=1.5)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Vale, gracias, adiós."))
        await _until(lambda: session._hangup_open)
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        cuts = sum(isinstance(e, SessionInterrupted) for e in events)
        if cut:
            tracker.played = sum(size for _, size in session._heard_segments()) * 3 // 4
            tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text=line))
        if cut:
            await _until(lambda: sum(isinstance(e, SessionInterrupted) for e in events) > cuts)
            tracker.playing = False
        if hangs_up:
            await asyncio.wait_for(call, timeout=5.0)
            assert session.closed and results == [True]
            return
        await _until(lambda: session.closed or "Entiendo, lo miro." in _texts(events), timeout=4.0)
        assert not session.closed
        assert True not in results
        await stt.finish()
        await asyncio.wait_for(call, timeout=5.0)

    async def test_evolving_ack_partials_do_not_cancel(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.45)
        session._caller.settled_at = time.monotonic()

        async def partials() -> None:
            await asyncio.sleep(0.02)
            for piece in ("Al", "All", "Alri", "Alright.", "Oka", "Okay.", "By", "Bye bye"):
                session._caller.partial_text = piece
                session._caller.partial_at = time.monotonic()
                await asyncio.sleep(0.03)

        asyncio.create_task(partials())
        assert await session.commit_hangup() is True
        assert session._end_call_task is not None

    async def test_ack_partial_that_turns_into_a_retract_cancels(self) -> None:
        # The window is long so that returning before it ends proves the cancel, with room for a stalled runner.
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=10.0)
        session._caller.settled_at = time.monotonic()
        started = time.monotonic()

        async def partials() -> None:
            await asyncio.sleep(0.02)
            for piece in ("Al", "Alright", "Alright, wait, one more thing"):
                session._caller.partial_text = piece
                session._caller.partial_at = time.monotonic()
                await asyncio.sleep(0.03)

        asyncio.create_task(partials())
        assert await session.commit_hangup() is False
        assert time.monotonic() - started < 5.0
        assert session._end_call_task is None

    async def test_retract_partial_cancels_before_the_commit(self) -> None:
        # The window is long so that returning before it ends proves the cancel, with room for a stalled runner.
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=10.0)
        session._caller.settled_at = time.monotonic()
        started = time.monotonic()

        async def partials() -> None:
            await asyncio.sleep(0.04)
            session._caller.partial_text = "Act"
            session._caller.partial_at = time.monotonic()

        asyncio.create_task(partials())
        assert await session.commit_hangup() is False
        assert time.monotonic() - started < 5.0

    async def test_post_tool_goodbye_is_not_spoken_again(self) -> None:
        class _SlowAfterFirst(MockTTS):
            async def synthesize(self, text: str):
                self.synthesized_texts.append(text)
                if len(self.synthesized_texts) > 1:
                    await asyncio.sleep(3.0)
                yield self._chunk

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only(), "Goodbye."),
            tools=[end_call],
            tts=_SlowAfterFirst(),
            tracker=tracker,
            hangup_grace_secs=0.12,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await asyncio.wait_for(call, timeout=1.5)
        assert session.closed
        assert tts.synthesized_texts.count("Goodbye.") == 1
        assert sum(1 for entry in session.transcript if entry.role == "assistant" and "Goodbye" in entry.text) == 1

    async def test_later_goodbye_rearms_without_calling_the_tool_again(self) -> None:
        used = 0

        async def end_call() -> str:
            nonlocal used
            used += 1
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        # The bye turn is text only. The tool must not run again.
        model = _Model(_tool_only(), "Sure, what else?", "Goodbye.")
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            model,
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.35,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: session._hangup_open)
        await stt.inject(TranscriptEvent(type="committed", text="Wait. One more thing."))
        await _until(lambda: "Sure, what else?" in _texts(events))
        # The reply is over as the caller hears it. Until then a "Bye." within 0.4 s of the last commit is a ghost
        # crumb of that commit (on Windows' coarse timers the turn's cleanup can still be running here).
        await _until(lambda: not session._assistant_active and not session._active_turn_user_text)
        assert used == 1
        assert not session.closed

        # The reply is over as the caller hears it. Until then a "Bye." within 0.4 s of the last commit is a ghost
        # crumb of that commit (on Windows' coarse timers the turn's cleanup can still be running here).
        await _until(lambda: not session._assistant_active and not session._active_turn_user_text)
        # And past the detector's crumb window after that commit, as the detector reads it: the crumb rule cannot
        # apply then, whatever the session reports of the reply.
        crumb = HeuristicTurnDetector.TRAILING_CRUMB_WINDOW_SECS
        await _until(lambda: session._turn_state().seconds_since_last_commit > crumb)
        await stt.inject(TranscriptEvent(type="committed", text="Bye."))
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert used == 1
        bye_users = [m.collect_text() for m in model.calls[-1] if m.role == "user"]
        assert any("Bye" in text for text in bye_users)


class TestHangupEventSequences:
    """Provider-shaped sequences. Partials arrive on the STT queue, not by poking fields.

    The 870c51aa tests that Albert's Flux run falsified only ever applied the
    finished word "Alright." (or a single already-complete partial). TestModel
    also returns a whole message, so a second "Goodbye." was either absent or
    only checked with ``in``, which stays true when the line is spoken twice.
    """

    async def test_flux_partials_during_grace_then_alright_commit_still_hangs_up(self) -> None:
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only(), "Still here."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.2,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        started = time.monotonic()
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: "Goodbye." in tts.synthesized_texts and session._hangup_open)
        # Past the 0.4s trailing-crumb window, still inside the 1.2s grace.
        await asyncio.sleep(0.55)
        for piece in ("Al", "All", "Alri", "Alright"):
            await stt.inject(TranscriptEvent(type="partial", text=piece))
            await asyncio.sleep(0.05)
        await stt.inject(TranscriptEvent(type="committed", text="Alright."))
        await asyncio.wait_for(call, timeout=3.0)
        elapsed = time.monotonic() - started
        assert results == [True], results
        assert session.closed
        assert not session._hangup_retracted
        assert tts.synthesized_texts.count("Goodbye.") == 1
        assert "Still here." not in tts.synthesized_texts
        assert elapsed < 3.0

    async def test_ack_partials_during_farewell_playback_do_not_cancel(self) -> None:
        results: list[bool] = []

        class _HoldDrain(MockTTS):
            async def synthesize(self, text: str):
                self.synthesized_texts.append(text)
                tracker.playing = True
                yield self._chunk

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "cancelled"

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only()),
            tools=[end_call],
            tts=_HoldDrain(),
            tracker=tracker,
            hangup_grace_secs=0.3,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: tracker.playing and session._hangup_open)
        for piece in ("Al", "All", "Alri"):
            await stt.inject(TranscriptEvent(type="partial", text=piece))
            await asyncio.sleep(0.04)
        await asyncio.sleep(0.15)
        assert results == []
        assert not session._hangup_retracted
        tracker.playing = False
        await asyncio.wait_for(call, timeout=3.0)
        assert results == [True]
        assert session.closed
        assert tts.synthesized_texts == ["Goodbye."]

    async def test_retract_partial_during_farewell_drain_cancels_immediately(self) -> None:
        results: list[bool] = []

        class _HoldDrain(MockTTS):
            async def synthesize(self, text: str):
                self.synthesized_texts.append(text)
                tracker.playing = True
                yield self._chunk

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only(), "Sure, go ahead."),
            tools=[end_call],
            tts=_HoldDrain(),
            tracker=tracker,
            hangup_grace_secs=1.0,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: tracker.playing and session._hangup_open)
        await stt.inject(TranscriptEvent(type="partial", text="Wait"))
        # The goodbye keeps playing until the test lets it end, so only the "Wait" can end the wait within
        # ``_until``'s 5 s (the playback cap is END_CALL_MAX_WAIT_SECS, 20 s): no wall-clock bound needed.
        await _until(lambda: results == [False] or "Sure, go ahead." in _texts(events))
        assert results == [False]
        tracker.playing = False
        await _until(lambda: "Sure, go ahead." in _texts(events))
        assert not session.closed
        assert "Goodbye." in tts.synthesized_texts
        assert tts.synthesized_texts.count("Goodbye.") == 1
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_a_goodbye_after_the_caller_cut_the_hangup_wait_ends_the_call(self) -> None:
        # Live Flux run: the caller's "Wait" barged in on the goodbye while commit_hangup waited for it to play, so
        # the turn running the tool was cancelled and the tool never returned. The hangup it had opened stayed open:
        # every later "bye" was taken for an answer to it, so no turn started and nothing hung up. A silent line.
        results: list[bool] = []
        held = [True]

        class _HoldFirstDrain(MockTTS):
            async def synthesize(self, text: str):
                self.synthesized_texts.append(text)
                tracker.playing = held[0]
                yield self._chunk

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _Model(_tool_only(), "Goodbye."),
            tools=[end_call],
            tts=_HoldFirstDrain(),
            tracker=tracker,
            hangup_grace_secs=0.3,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: tracker.playing and session._hangup_open)
        # What a barge-in partial does once the detector says so: the turn running the tool is cut mid-wait.
        await asyncio.wait_for(session.interrupt(), 1.0)
        held[0] = tracker.playing = False
        await _until(lambda: not session._assistant_active)
        assert results == []
        assert not session._hangup_open
        await stt.inject(TranscriptEvent(type="committed", text="Bye bye."))
        await asyncio.wait_for(call, timeout=5.0)
        assert session.closed

    async def test_a_goodbye_after_a_speculative_retract_of_a_committed_hangup_ends_the_call(self) -> None:
        # The same silent line from the teardown side: commit_hangup committed, the caller's "wait" cancelled the
        # teardown, and the turn that took the "wait" was a speculative one (Flux's eager end of turn, the default),
        # which leaves the hangup state alone. Nothing closed it, so the later "bye" was swallowed as an answer.
        results: list[bool] = []

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            if ok:
                # The goodbye is still on the wire: the teardown waits for it, so the caller can still take it back.
                tracker.playing = True
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only(), "Sure, go ahead.", "Goodbye."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.3,
            speculative_generation=True,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: results == [True] and session._end_call_task is not None)
        # As on Flux: the "Wait" partial takes the hangup back and barges in on the goodbye, then the eager end of
        # turn starts the reply speculatively and the final confirms it.
        await stt.inject(TranscriptEvent(type="partial", text="Wait"))
        await _until(lambda: session._end_call_task is None)
        await asyncio.wait_for(session.interrupt(), 1.0)
        tracker.playing = False
        await stt.inject(TranscriptEvent(type="eager", text="Wait, one more thing.", confidence=0.9))
        await _until(lambda: session.speculative_generations_started == 1)
        await stt.inject(TranscriptEvent(type="committed", text="Wait, one more thing."))
        await _until(lambda: "Sure, go ahead." in _texts(events))
        await _until(lambda: not session._assistant_active)
        assert not session.closed
        assert not session._hangup_open
        await stt.inject(TranscriptEvent(type="committed", text="Bye bye."))
        await asyncio.wait_for(call, timeout=5.0)
        assert session.closed

    async def test_an_ack_does_not_take_back_a_committed_hangup_kept_on_a_bare_teardown(self) -> None:
        # One batch calls a tool that only asks ``end_call()`` and the commit_hangup tool. The bare teardown was
        # running first, so commit_hangup's own request kept it. "Alright." answers the goodbye: it is swallowed as
        # no turn, and that teardown read it as the caller speaking again and gave up. No turn, no hangup.
        results: list[bool] = []

        async def plain_end() -> str:
            session = current_voice_session()
            assert session is not None
            session.end_call()
            return "Ending the call."

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            ok = await session.commit_hangup()
            results.append(ok)
            if ok:
                # The goodbye is still on the wire, so the teardown is still waiting when the caller answers it.
                tracker.playing = True
            return "Ending the call." if ok else "The caller spoke again. Do not hang up. Keep helping."

        batch = Message(
            role="assistant",
            content=[
                ToolUseContent(id="c0", name="plain_end", input={}),
                ToolUseContent(id="c1", name="end_call", input={}),
            ],
            stop_reason="tool_use",
        )
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _Model(batch, "Still here."), tools=[plain_end, end_call], tracker=tracker, hangup_grace_secs=0.3
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: results == [True] and session._end_call_task is not None)
        await stt.inject(TranscriptEvent(type="committed", text="Alright."))
        await _until(lambda: session._caller.consumed == "Alright.")
        tracker.playing = False
        await asyncio.wait_for(call, timeout=5.0)
        assert session.closed
        assert "Still here." not in _texts(events)

    async def test_grace_expires_on_an_unfinished_ack_partial(self) -> None:
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.28)
        session._caller.settled_at = time.monotonic()
        started = time.monotonic()

        # "Al" stays on the line for 3 s: a window it held open would end only after that, so the bound below
        # tells the two apart with room for a stalled runner.
        async def hold_prefix() -> None:
            while time.monotonic() - started < 3.0:
                session._caller.partial_text = "Al"
                session._caller.partial_at = time.monotonic()
                await asyncio.sleep(0.02)

        holding = asyncio.create_task(hold_prefix())
        try:
            assert await session.commit_hangup() is True
            elapsed = time.monotonic() - started
        finally:
            holding.cancel()
        assert 0.2 < elapsed < 2.5

    async def test_a_hangup_the_caller_retracts_no_longer_ends_the_turn(self) -> None:
        # commit_hangup passed the gate, so the turn was ending the call; the caller's "wait" takes that back, and a
        # later tool in the turn keeps its beat.
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.3)
        # Stamped the way the session stamps caller events: the "Wait" can come in the same clock tick as the
        # commit (Windows' 15.6 ms before Python 3.13), and a raw ``time.monotonic()`` would then read as not newer.
        session._caller.settled_at = session._caller.stamp()

        async def retract() -> None:
            await _until(lambda: session._turn_call_ending.is_set())
            session._caller.partial_text = "Wait"
            session._caller.partial_at = session._caller.stamp()

        retracting = asyncio.create_task(retract())
        assert await session.commit_hangup() is False
        await asyncio.wait_for(retracting, timeout=2.0)
        assert not session._turn_call_ending.is_set()

    async def test_a_committed_hangup_ends_the_turn(self) -> None:
        # Guard: a hangup that goes through ends the turn.
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=0.05)
        session._caller.settled_at = time.monotonic()
        assert await session.commit_hangup() is True
        assert session._turn_call_ending.is_set()

    async def test_retract_in_the_last_moment_of_grace_still_cancels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The session's clock moves only when the test moves it, so the window is 10 ms from its end when the
        # "Wait" comes, on any runner. On wall time a stalled runner (0.8 s on Windows CI) could carry the window
        # past its end before the "Wait" was written. (This replaces the coarse clock too: both runs are the same.)
        now = [time.monotonic()]
        manual = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("_")})
        manual.monotonic = lambda: now[0]
        monkeypatch.setattr(voice_session_module, "time", manual)
        monkeypatch.setattr("timbal.voice._caller_turn.time", manual)
        grace = 0.3
        # Playback never plays here, so the farewell is pending only while its TTS task runs: that changes in a
        # done-callback, never between two reads in one step. The real tracker's playback ends on its own clock,
        # which could end it between the audio wait's read and ``counted``'s, counting a look before the window.
        session, _stt, _tts = _session(_Model(), hangup_grace_secs=grace, tracker=FakePlaybackTracker())
        session._caller.settled_at = session._caller.stamp()
        looks = 0
        retracted_since = session._caller_retracted_since

        def counted(commit_at: float) -> bool:
            nonlocal looks
            # Before the window the session asks only while the farewell is still going out.
            if not session._hangup_audio_pending():
                looks += 1
            return retracted_since(commit_at)

        session._caller_retracted_since = counted
        committing = asyncio.create_task(session.commit_hangup())
        await _until(lambda: looks > 0)
        now[0] += grace - 0.01
        # At its last moment the window is still open: the session looks again and keeps waiting. (It looks once
        # more after the window too, so a "Wait" written before this look would cancel even a window that had
        # closed early.)
        looked = looks
        await _until(lambda: looks > looked)
        assert not committing.done()
        session._caller.partial_text = "Wait"
        session._caller.partial_at = session._caller.stamp()
        assert await asyncio.wait_for(committing, timeout=5.0) is False

    async def test_streamed_second_goodbye_does_not_play_or_delay_disconnect(self) -> None:
        from timbal.types.events.delta import DeltaEvent, TextDelta
        from timbal.types.events.output import OutputEvent

        async def end_call() -> str:
            session = current_voice_session()
            assert session is not None
            if not await session.commit_hangup():
                return "The caller spoke again. Do not hang up. Keep helping."
            return "Ending the call."

        tracker = FakePlaybackTracker()
        session, stt, tts = _session(
            _Model(_tool_only(), "Goodbye."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=0.12,
        )
        inner = session.agent

        class _StreamLateGoodbye:
            def __getattr__(self, name: str):
                return getattr(inner, name)

            def __call__(self, **kwargs):
                source = inner(**kwargs)

                async def events():
                    saw_tool = False
                    async with aclosing(source):
                        async for event in source:
                            content = getattr(getattr(event, "output", None), "content", None)
                            is_tool = bool(content) and any(isinstance(block, ToolUseContent) for block in content)
                            if is_tool:
                                saw_tool = True
                            text = ""
                            if (
                                saw_tool
                                and not is_tool
                                and isinstance(event, OutputEvent)
                                and getattr(event, "output", None) is not None
                                and hasattr(event.output, "collect_text")
                            ):
                                text = event.output.collect_text() or ""
                            if text.strip():
                                await asyncio.sleep(6.0)
                                for piece in (text[:4], text[4:]):
                                    if piece:
                                        yield DeltaEvent(
                                            run_id=event.run_id,
                                            path=event.path,
                                            call_id=event.call_id,
                                            item=TextDelta(id="g", text_delta=piece),
                                        )
                            yield event

                return events()

        session.agent = _StreamLateGoodbye()
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        started = time.monotonic()
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await asyncio.wait_for(call, timeout=5.0)
        elapsed = time.monotonic() - started
        assert session.closed
        # The late goodbye would come at 6 s: the call ends well before it, with room for a stalled runner.
        assert elapsed < 4.0, elapsed
        assert tts.synthesized_texts.count("Goodbye.") == 1

    async def test_bare_end_call_still_cancels_when_the_caller_says_alright(self) -> None:
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            _hangs_up_with(GOODBYE, "Dime."),
            tools=[end_call],
            tracker=tracker,
            hangup_grace_secs=1.0,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, vamos a terminar."))
        await _until(lambda: GOODBYE in _texts(events))
        tracker.playing = False
        await asyncio.sleep(session.END_CALL_TAIL_SECS + 0.25)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="Alright."))
        await _until(lambda: "Dime." in _texts(events))
        await asyncio.sleep(0.4)
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)


async def _committing_end_call() -> str:
    session = current_voice_session()
    assert session is not None
    if not await session.commit_hangup():
        return "Do not hang up. Keep helping."
    return "Ending the call."


def _tool_results(messages: list[Message]) -> dict[str, str]:
    return {
        block.id: " ".join(c.text for c in block.content if isinstance(c, TextContent))
        for message in messages
        for block in message.content
        if isinstance(block, ToolResultContent)
    }


def _stream_tool_calls_under_item_ids(session) -> None:
    """Announce each tool call as a ToolUse delta under another id, before its final message.

    OpenAI Responses streams ``fc_…`` and finishes with ``call_…``. Anthropic streams
    a block index. TestModel streams nothing, so it never showed the mismatch.
    """
    from timbal.types.events.delta import DeltaEvent, ToolUse
    from timbal.types.events.output import OutputEvent

    inner = session.agent

    class _Streaming:
        def __getattr__(self, name: str):
            return getattr(inner, name)

        def __call__(self, **kwargs):
            source = inner(**kwargs)

            async def events():
                async with aclosing(source):
                    async for event in source:
                        if isinstance(event, OutputEvent) and event.path.endswith(".llm"):
                            for block in getattr(event.output, "content", None) or []:
                                if isinstance(block, ToolUseContent):
                                    yield DeltaEvent(
                                        run_id=event.run_id,
                                        path=event.path,
                                        call_id=event.call_id,
                                        item=ToolUse(id=f"fc_{block.id}", name=block.name, input=""),
                                    )
                        yield event

            return events()

    session.agent = _Streaming()


class TestCommittedHangupEndsTheTurn:
    """Once ``commit_hangup`` is True the model is not asked for another step."""

    async def test_a_call_streamed_under_another_id_is_counted_once(self) -> None:
        model = _Model(_tool_only(), "Goodbye.")
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        _stream_tool_calls_under_item_ids(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert len(model.calls) == 1
        assert session._turn_tool_batch_inflight == 0

    async def test_no_llm_call_after_the_hangup_tool_returns(self) -> None:
        model = _Model(_tool_only(), "Goodbye.")
        session, stt, tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert len(model.calls) == 1
        assert tts.synthesized_texts.count("Goodbye.") == 1

    async def test_a_refused_hangup_still_asks_the_model(self) -> None:
        model = _Model(_tool_only(), "Claro, dígame.")
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Vamos, vámonos."))
        await _until(lambda: "Claro, dígame." in _texts(events))
        assert not session.closed
        assert len(model.calls) == 2
        assert _tool_results(model.calls[1]) == {"c1": "Do not hang up. Keep helping."}
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_a_goodbye_after_an_initial_refusal_needs_no_second_tool(self) -> None:
        model = _Model(_tool_only(), "Anything else?", "Goodbye.")
        session, stt, _ = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], tracker=FakePlaybackTracker()
        )
        events = []
        call = await _call(session, events)
        try:
            await stt.inject(TranscriptEvent(type="committed", text="Thank you so much."))
            await _until(lambda: "Anything else?" in _texts(events) and _turn_over(session))
            assert session._end_call_task is None
            await stt.inject(TranscriptEvent(type="committed", text="Bye."))
            await _until(lambda: "Goodbye." in _texts(events) and _turn_over(session))
            assert session.closed or session._end_call_task is not None
            await asyncio.wait_for(call, timeout=3.0)
            assert session.closed
        finally:
            await stt.finish()
            await call

    async def test_committed_hangup_waits_for_a_final_without_a_partial(self) -> None:
        from .test_speculative_settling import _gate_decisions

        session, stt, _ = _session(
            _Model(_tool_only(), "Go ahead."),
            tools=[Tool(name="end_call", handler=_committing_end_call)],
            tracker=FakePlaybackTracker(),
        )
        hangup = _Hangup(session)
        events = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Please hang up."))
        await _until(lambda: "Goodbye." in _texts(events) and _turn_over(session))
        deciding, release = _gate_decisions(session)
        try:
            await stt.inject(TranscriptEvent(type="committed", text="Wait, one more question."))
            await asyncio.wait_for(deciding.wait(), timeout=2.0)
            await hangup.held("closed before the turn detector decided", for_secs=session.END_CALL_TAIL_SECS + 0.1)
            release.set()
            await _until(lambda: "Go ahead." in _texts(events))
            await hangup.dropped()
        finally:
            release.set()
            await stt.finish()
            await asyncio.wait_for(call, timeout=3.0)

    async def test_a_parallel_tool_finishes_before_the_turn_stops(self) -> None:
        saved: list[str] = []

        async def apply_pending() -> str:
            # Longer than the disconnect tail. A shorter save can win the race with teardown.
            await asyncio.sleep(1.0)
            saved.append("ticket")
            return "Saved."

        both = Message(
            role="assistant",
            content=[
                ToolUseContent(id="c1", name="end_call", input={}),
                ToolUseContent(id="c2", name="apply_pending", input={}),
            ],
            stop_reason="tool_use",
        )
        model = _Model(both, "Goodbye.")
        session, stt, _tts = _session(
            model,
            tools=[Tool(name="end_call", handler=_committing_end_call), apply_pending],
            hangup_grace_secs=0.05,
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert saved == ["ticket"]
        assert len(model.calls) == 1

    async def test_a_late_ack_after_the_commit_still_hangs_up(self) -> None:
        # The quiet window already passed. Flux can deliver an "Alright." spoken
        # during the farewell after that, in the last moment before teardown.
        model = _Model(_tool_only(), "Adiós.")
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await _until(lambda: session._end_call_task is not None)
        await stt.inject(TranscriptEvent(type="committed", text="Alright. Alright."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert len(model.calls) == 1

    async def test_an_ack_does_not_start_a_speculative_reply_while_hanging_up(self) -> None:
        session, _stt, _tts = _session(_Model(), speculative_generation=True)
        session._hangup_open = True
        await session._maybe_start_speculative("Alright. Alright.", source="eager_eot")
        assert session.speculative_generations_started == 0
        await session._maybe_start_speculative("Espera, una cosa más.", source="eager_eot")
        assert session.speculative_generations_started == 1
        await session._discard_speculative(reason="test")

    @pytest.mark.parametrize("prefix", ["Al", "Alri", "Oka"])
    async def test_an_unfinished_ack_does_not_start_a_speculative_reply_while_hanging_up(self, prefix: str) -> None:
        session, _stt, _tts = _session(_Model(), speculative_generation=True)
        session._hangup_open = True
        await session._maybe_start_speculative(prefix, source="eager_eot")
        assert session.speculative_generations_started == 0

    @pytest.mark.parametrize(
        ("final", "hangs_up"),
        [
            # The partial was an ack; the final the turn detector is still deciding on takes the goodbye back.
            ("Alright, wait, one more thing.", False),
            # The same wait for a final that only answers the goodbye: the call then ends.
            ("Alright. Alright. Thanks.", True),
        ],
    )
    async def test_a_commit_in_the_turn_detector_holds_a_committed_hangup(self, final: str, hangs_up: bool) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        class GatedDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if text == final:
                    entered.set()
                    await asyncio.wait_for(release.wait(), timeout=5.0)
                return await super().on_committed(text, state)

        model = _Model(_tool_only(), "Sure, what else?")
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        session.turn_detector = GatedDetector()
        hangup = _Hangup(session)
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Bye."))
        await _until(lambda: session._hangup_committed and session._end_call_task is not None)
        await stt.inject(TranscriptEvent(type="partial", text="Alright"))
        await stt.inject(TranscriptEvent(type="committed", text=final))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        await hangup.held("hung up while the caller's commit was still in the turn detector")

        release.set()
        if hangs_up:
            await asyncio.wait_for(call, timeout=3.0)
            assert session.closed
            assert len(model.calls) == 1
            return
        await _until(lambda: "Sure, what else?" in _texts(events))
        await hangup.dropped()
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)

    async def test_a_held_fragment_finished_by_a_goodbye_does_not_hold_the_teardown(self) -> None:
        # A fragment held while the goodbye played, then finished by "bye" after the hangup committed: the merged
        # line answers the goodbye and is swallowed. Its hold was left set, so the teardown waited for it until
        # END_CALL_MAX_WAIT_SECS.
        held = asyncio.Event()

        class MergingDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if text == "Thanks and":
                    held.set()
                    return CommitDecision(
                        action=CommitAction.HOLD, text=text, reason="unfinished", hold_timeout_secs=30.0
                    )
                if text == "bye" and state.holding:
                    return CommitDecision(action=CommitAction.NEW_TURN, text="Thanks and bye", reason="hold_supersede")
                return await super().on_committed(text, state)

        session_ref: list[VoiceSession] = []

        async def end_call() -> str:
            await _until(lambda: session_ref[0]._caller.held_text is not None)
            return await _committing_end_call()

        goodbye = Message(
            role="assistant",
            content=[TextContent(text="Goodbye."), ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        )
        model = _Model(goodbye)
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=end_call)], hangup_grace_secs=0, tracker=tracker
        )
        session_ref.append(session)
        session.turn_detector = MergingDetector()
        session.END_CALL_MAX_WAIT_SECS = 10.0
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="That's all, bye."))
        await _until(lambda: session._turn_tool_seen.is_set())
        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Thanks and"))
        await asyncio.wait_for(held.wait(), timeout=2.0)
        await _until(lambda: session._hangup_committed and session._end_call_task is not None)
        tracker.playing = False
        await stt.inject(TranscriptEvent(type="committed", text="bye"))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert session._caller.held_text is None
        assert len(model.calls) == 1

    @pytest.mark.parametrize("merge", [CommitAction.NEW_TURN, CommitAction.HOLD])
    async def test_a_held_number_finished_by_a_goodbye_does_not_hold_the_teardown(self, merge: CommitAction) -> None:
        # The review's case: entity patience holds "My number is 6 5 5" while the goodbye plays, and "Adiós." after the
        # commit is folded into it, as a new turn (a supersede) or a longer hold (a merge); either is swallowed.
        class EntityDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if text == "Adiós." and state.holding:
                    return CommitDecision(action=merge, text=f"{state.active_user_text} {text}", reason="test_merge")
                return await super().on_committed(text, state)

        session_ref: list[VoiceSession] = []

        async def end_call() -> str:
            await _until(lambda: session_ref[0]._caller.held_text is not None)
            return await _committing_end_call()

        goodbye = Message(
            role="assistant",
            content=[TextContent(text="Goodbye."), ToolUseContent(id="c1", name="end_call", input={})],
            stop_reason="tool_use",
        )
        model = _Model(goodbye)
        tracker = FakePlaybackTracker()
        session, stt, _tts = _session(
            model,
            tools=[Tool(name="end_call", handler=end_call)],
            hangup_grace_secs=0,
            tracker=tracker,
            entity_patience=True,
        )
        session_ref.append(session)
        detector = EntityDetector()
        # Past this window the number is a turn of its own, which entity patience holds, not a continuation.
        detector.CONTINUATION_WINDOW_SECS = 0.2
        session.turn_detector = detector
        session.END_CALL_MAX_WAIT_SECS = 10.0
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="That's all, bye."))
        await _until(lambda: session._turn_tool_seen.is_set())
        tracker.playing = True
        await _until(lambda: session._turn_state().seconds_since_last_commit > detector.CONTINUATION_WINDOW_SECS)
        await stt.inject(TranscriptEvent(type="committed", text="My number is 6 5 5"))
        await _until(lambda: session._hangup_committed and session._end_call_task is not None)
        assert session._caller.held_text == "My number is 6 5 5"
        tracker.playing = False
        await stt.inject(TranscriptEvent(type="committed", text="Adiós."))
        await asyncio.wait_for(call, timeout=3.0)
        assert session.closed
        assert session._caller.held_text is None
        assert len(model.calls) == 1

    async def test_a_held_ack_folded_into_an_ack_over_the_reply_is_dropped(self) -> None:
        # The other early return after the hold timer is cancelled: an ack the reply keeps playing over. The held
        # fragment the detector folded into it was left set, so the next line would have carried it again.
        class FoldingDetector(HeuristicTurnDetector):
            async def on_committed(self, text: str, state: TurnState) -> CommitDecision:
                if text == "Okay." and state.holding:
                    return CommitDecision(action=CommitAction.NEW_TURN, text="Yeah. Okay.", reason="hold_supersede")
                return await super().on_committed(text, state)

        session, _stt, _tts = _session(_Model())
        session.turn_detector = FoldingDetector()
        session._caller.held_text = "Yeah."
        session._caller.hold_timeout = 30.0
        session._is_speaking = True
        assert session._pure_ack_keeps_the_reply("Yeah. Okay.")
        await session._handle_committed("Okay.")
        assert session._current_turn_task is None
        assert session._caller.held_text is None
        assert session._caller.hold_timeout is None
        assert not session._caller_commit_undecided()

    async def test_a_retract_after_the_commit_continues_from_the_tool_result(self) -> None:
        model = _Model(_tool_only(), "Sure, what else?")
        session, stt, _tts = _session(
            model, tools=[Tool(name="end_call", handler=_committing_end_call)], hangup_grace_secs=0.05
        )
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        await stt.inject(TranscriptEvent(type="committed", text="Bye."))
        await _until(lambda: session._end_call_task is not None)
        await stt.inject(TranscriptEvent(type="committed", text="Wait. One more thing."))
        await _until(lambda: "Sure, what else?" in _texts(events))
        await asyncio.sleep(0.6)
        assert not session.closed
        assert len(model.calls) == 2
        history = model.calls[1]
        assert _tool_results(history) == {"c1": "Ending the call."}
        assert history[-1].role == "user" and "One more thing" in history[-1].collect_text()
        await stt.finish()
        await asyncio.wait_for(call, timeout=3.0)


class _Speaking:
    """Local VAD hearing the caller while ``speaking``, on the session's clock: no partials, no final yet."""

    def __init__(self) -> None:
        self.speaking = True
        self.ended_at: float | None = None

    def stop(self) -> None:
        self.speaking = False
        self.ended_at = _session_now()

    def last_speech_at(self) -> float | None:
        return _session_now() if self.speaking else self.ended_at

    def speech_secs_in_window(self, window_secs: float) -> float:
        if self.speaking:
            return window_secs
        return 0.4 if self.ended_at is not None and _session_now() - window_secs <= self.ended_at else 0.0

    def push(self, chunk: bytes) -> None:
        pass

    def notify_committed(self) -> None:
        pass

    async def close(self) -> None:
        pass


class TestAReplyLeftWhileTheCallEnds:
    """A committed hangup's teardown waits, Smart Turn starts a reply on the caller's partial, and the session drops
    the final as an answer to the goodbye. ``_closes_utterance`` does not tie that final to the reply, so the reply
    is left to its own utterance. It may hold the teardown while that utterance goes on (partials, VAD speech, its
    own final), and a short bound past the last of them: with nothing more, the final was this one respelled."""

    # What the reply started on the partial says, never heard; and what the turn on the request's final says.
    UNHEARD = "Unheard reply."
    REPLY = "Claro, dígame."

    # A transfer instead of a hangup: what the agent says putting the caller through, and where.
    HANDOFF = "Le paso con ventas."
    TRANSFER_TO = "+34930000000"

    # ``CALL_ENDING_LEFT_REPLY_SECS`` (1.5 s) for the cases that only wait the bound out. Still well past an ending
    # that does not wait for it (about 0.3 s with the tail below): ``HOLD_BOUND`` where the case tells the two apart.
    SHORT_BOUND = 0.5
    HOLD_BOUND = 1.0
    # An idle prompt, then the idle hangup, end a call a reply held for good: soon, and the prompt first, about 0.8 s
    # before the hangup. At 0.7 s that was 0.15 s to 0.4 s, which a slow runner's late timers can take.
    USER_IDLE = {"timeout_secs": 0.3, "text": "¿Sigue ahí?", "max_count": 1, "hangup_after_secs": 1.2}

    async def _ending(
        self,
        ending: str,
        *,
        speculative: bool = True,
        request: str | None = None,
        before: str | None = None,
        held_at: int | None = None,
        bound: float | None = None,
        default_timing: bool = False,
        **config,
    ):
        """The call ends (``"hangup"``: a committed goodbye) or is put through (``"transfer"``) on the caller's
        ``request`` (``before`` its last partial), and the teardown waits for the agent's last line, which still
        plays once the turn that said it is over. With ``held_at``, that model call is the session's agent's
        ``_UnwindsSlowly`` one; ``bound`` is the session's ``CALL_ENDING_LEFT_REPLY_SECS``."""
        tracker = FakePlaybackTracker()
        replies = (self.UNHEARD, self.REPLY) if speculative else (self.REPLY,)
        if ending == "transfer":

            async def transfer() -> str:
                session = current_voice_session()
                assert session is not None
                session.transfer_call(self.TRANSFER_TO)
                return "ok"

            model, tool = (
                _Model(_tool_only("transfer"), self.HANDOFF, *replies),
                Tool(name="transfer", handler=transfer),
            )
        else:
            model, tool = _Model(_tool_only(), *replies), Tool(name="end_call", handler=_committing_end_call)
        if held_at is not None:
            from .test_speculative_settling import _UnwindsSlowly

            model.model = _UnwindsSlowly(handler=model._reply, at=held_at)
        if not default_timing:
            config["hangup_grace_secs"] = 0.2
        session, stt, _tts = _session(
            model, tools=[tool], tracker=tracker, speculative_generation=speculative, **config
        )
        if ending == "transfer":

            async def line(_to: str) -> None:
                pass

            session.call_transferer = line
        if not default_timing:
            session.END_CALL_MAX_WAIT_SECS = 8.0
            session.END_CALL_TAIL_SECS = 0.1
        if bound is not None:
            session.CALL_ENDING_LEFT_REPLY_SECS = bound
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        if before is not None:
            await stt.inject(TranscriptEvent(type="partial", text=before))
        if ending == "transfer":
            await stt.inject(TranscriptEvent(type="committed", text=request or "Pásame con ventas."))
            await _until(lambda: session._transfer_to is not None and session._end_call_task is not None)
        else:
            await stt.inject(TranscriptEvent(type="committed", text=request or "Vale, gracias, adiós."))
            await _until(lambda: session._hangup_committed and session._end_call_task is not None)
        tracker.playing = True
        await _until(lambda: not session._is_speaking and not session._active_turn_user_text)
        return session, stt, events, call, tracker

    async def _left(self, attempt: str, final: str, *, ending: str = "hangup", dropped_as: str | None = None, **config):
        from .test_speculative_settling import _gate_decisions

        session, stt, events, call, tracker = await self._ending(ending, **config)
        if dropped_as is not None:

            async def drop(text: str, _state: TurnState) -> CommitDecision:
                return CommitDecision(action=CommitAction.IGNORE, text=text, reason=dropped_as)

            session.turn_detector.on_committed = drop  # type: ignore[method-assign]
        # The final is in the turn detector (the teardown waits for its decision) while Smart Turn starts a reply
        # on the partial before it.
        deciding, release = _gate_decisions(session)
        await stt.inject(TranscriptEvent(type="committed", text=final))
        await asyncio.wait_for(deciding.wait(), timeout=5.0)
        tracker.playing = False
        await session._maybe_start_speculative(attempt, source="smart_turn")
        await _until(lambda: session._speculative_attempt is not None and session._is_speaking)
        return session, stt, events, call, release

    async def _dropped(self, partial: str, final: str, *, ending: str, **config):
        """No reply was started on ``partial`` (Smart Turn off, or it did not fire), and the session drops ``final``
        after it. Returns when ``final`` was dropped, and when it was sent."""
        session, stt, events, call, tracker = await self._ending(ending, speculative=False, **config)
        # The partial alone takes the call's end back (the caller is speaking a request), so both come between two
        # of the teardown's looks, 0.1 s apart: as the final comes on the heels of its partial.
        looked = asyncio.Event()
        release_left_reply = session._release_left_reply

        async def look() -> None:
            looked.set()
            await release_left_reply()

        session._release_left_reply = look  # type: ignore[method-assign]
        await asyncio.wait_for(looked.wait(), timeout=5.0)
        sent = time.monotonic()
        await stt.inject(TranscriptEvent(type="partial", text=partial))
        await stt.inject(TranscriptEvent(type="committed", text=final))
        await _until(lambda: session._caller.dropped_text == final and not session._caller_commit_undecided())
        tracker.playing = False
        return session, stt, events, call, sent

    @pytest.mark.parametrize(
        ("attempt", "final"),
        [
            # Respelled past what ``_closes_utterance`` catches: the reply held the teardown to its cap.
            ("okay but", "Okay, bye."),
            ("thanks but", "Thanks, bye."),
            ("o k by", "Okay, bye."),
            # A sound before the first word that one transcript keeps and the other drops.
            ("um okay", "Okay, bye."),
            ("uh thanks", "Thanks, bye."),
            ("oh okay", "Okay, bye."),
            ("eh gracias", "Gracias, adiós."),
            ("eh bueno", "Bueno, adiós."),
            ("ah perfecto", "Perfecto, gracias, adiós."),
            # The reply's words go on past the goodbye's: the goodbye may be another utterance than the one the reply
            # was started on, so the reply waits the bound too. ("okay bye bye" starts none: it answers the goodbye.)
            ("okay bye but", "Okay, bye."),
            # Caught: the reply goes with the goodbye at once.
            ("si a dios", "Sí, adiós."),
        ],
    )
    async def test_a_reply_on_the_goodbye_respelled_lets_the_call_end(self, attempt: str, final: str) -> None:
        session, _stt, events, call, release = await self._left(attempt, final, bound=self.SHORT_BOUND)
        started = time.monotonic()
        release.set()
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        # The bound and the playback tail, not the 8 s cap.
        assert time.monotonic() - started < 5.0
        assert self.UNHEARD not in _texts(events)

    @pytest.mark.parametrize("reason", ["early_duplicate", "refinement"])
    async def test_a_reply_left_by_a_twin_of_the_last_commit_lets_the_call_end(self, reason: str) -> None:
        # The detector drops the final as a twin of the caller's goodbye, which settles nothing about the reply.
        session, _stt, events, call, release = await self._left(
            "si a dios", "Sí, adiós.", dropped_as=reason, bound=self.SHORT_BOUND
        )
        started = time.monotonic()
        release.set()
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert time.monotonic() - started < 5.0
        assert self.UNHEARD not in _texts(events)

    @pytest.mark.parametrize(
        ("final", "late_secs"),
        [
            ("Vale, adiós.", 0.8),
            # Later than the bound: the dropped final does not start the way the request does, so it is not that
            # utterance respelled, and the request keeps the call until its own final, up to the cap. The bound
            # hung up on it.
            ("Vale, adiós.", 2.0),
            ("Bye.", 2.0),
        ],
    )
    async def test_a_late_goodbye_leaves_the_request_its_reply_was_started_on(
        self, final: str, late_secs: float
    ) -> None:
        # «okay so» was the start of a request; ``final`` the final of the goodbye before it, arriving late. The
        # request's own final comes ``late_secs`` later: the call is still up, and it is a turn.
        session, stt, events, call, release = await self._left("okay so", final)
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        dropped = time.monotonic()
        await _until(lambda: time.monotonic() - dropped >= late_secs, timeout=late_secs + 5.0)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="Okay so one more thing."))
        await _until(lambda: self.REPLY in _texts(events))
        assert any(e.role == "user" and e.text == "Okay so one more thing." for e in session.transcript)
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize("gap", [0.35, 0.5, 0.7])
    # Filtered, the acknowledgement is a backchannel the detector drops; else the session drops it, as an answer to
    # the goodbye or as a backchannel over the agent's line.
    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_an_acknowledgement_a_request_starts_with_leaves_the_request_its_reply(
        self, gap: float, filtered: bool, ending: str
    ) -> None:
        # «Okay.» answers the agent's last line (or is a late final), and «okay so» is the start of a request: it starts
        # with the acknowledgement's words and goes on past them. The request's partials come ``gap`` apart, its final
        # the bound after the acknowledgement: the call is still up, and the final is a turn. Taken for the request's
        # own final, the acknowledgement took the reply with it, and the call ended about 0.5 s later (0.3 s here).
        session, stt, events, call, release = await self._left(
            "okay so", "Okay.", ending=ending, ignore_backchannels=filtered, bound=self.HOLD_BOUND
        )
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        dropped = time.monotonic()
        partials = iter(("okay so one", "okay so one more", "okay so one more thing"))
        at = gap
        while at < self.HOLD_BOUND:
            await _until(lambda at=at: time.monotonic() - dropped >= at, timeout=at + 5.0)
            assert not session.closed
            await stt.inject(TranscriptEvent(type="partial", text=next(partials)))
            at += gap
        await _until(lambda: time.monotonic() - dropped >= self.HOLD_BOUND, timeout=6.5)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="Okay so one more thing."))
        await _until(lambda: self.REPLY in _texts(events))
        assert any(e.role == "user" and e.text == "Okay so one more thing." for e in session.transcript)
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_an_acknowledgement_a_request_starts_with_holds_the_call_only_the_bound(
        self, filtered: bool, ending: str
    ) -> None:
        # Nothing more of «okay so» after the «Okay.»: it may have been that utterance's final, trimmed. The reply goes
        # at the bound and the call with it (about 1.9 s on), before a request final 3 s on would come: the price of
        # not holding a call that is over to the cap.
        session, _stt, events, call, release = await self._left(
            "okay so", "Okay.", ending=ending, ignore_backchannels=filtered, bound=self.HOLD_BOUND
        )
        started = time.monotonic()
        release.set()
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        # The coarse clock reads up to a tick early.
        assert session.CALL_ENDING_LEFT_REPLY_SECS - COARSE_TICK <= time.monotonic() - started < 5.0
        assert self.UNHEARD not in _texts(events)

    @pytest.mark.parametrize(
        ("attempt", "final"),
        [
            # Only a hesitation past the acknowledgement's words: the acknowledgement is the reply's final.
            ("okay um", "Okay."),
            ("vale eh", "Vale."),
            # Words before the acknowledgement's: it is no start of the reply's utterance, which it ends («pues
            # vale» → «Vale.»). Left, the reply waited out the cap, as no bound runs for a commit that starts
            # otherwise.
            ("pues vale", "Vale."),
            ("muy bien gracias", "Gracias."),
        ],
    )
    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_an_acknowledgement_the_reply_does_not_go_on_past_takes_it_at_once(
        self, attempt: str, final: str, filtered: bool, ending: str
    ) -> None:
        session, _stt, events, call, release = await self._left(
            attempt, final, ending=ending, ignore_backchannels=filtered
        )
        started = time.monotonic()
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        assert session._speculative_attempt is None
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert time.monotonic() - started < 5.0
        assert self.UNHEARD not in _texts(events)

    @pytest.mark.parametrize(("attempt", "final"), [("um okay", "Um."), ("eh vale", "Eh.")])
    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_a_hesitation_the_reply_starts_with_takes_it_at_once(
        self, attempt: str, final: str, filtered: bool, ending: str
    ) -> None:
        # «Um.» is all of «um okay» but its sound: no words the reply goes on past, so the reply goes with it. Left, no
        # bound ran for it (no first word to match), the hesitation took the hangup back, and the turn held the line
        # for good: no idle prompt, no idle hangup.
        session, stt, events, call, release = await self._left(
            attempt,
            final,
            ending=ending,
            ignore_backchannels=filtered,
            user_idle=self.USER_IDLE,
        )
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        assert session._speculative_attempt is None
        # The call ends: the hangup or transfer goes through, or, taken back, the idle hangup ends it.
        await asyncio.wait_for(call, timeout=15.0)
        assert session.closed
        assert self.UNHEARD not in _texts(events)

    async def _bare_left(self, filtered: bool, *, held: bool = False, **config):
        """A bare ``end_call()`` waits for the goodbye, Smart Turn starts a reply on the partial «okay so», and the
        caller's «Okay.» comes: a commit, dropped, which takes a bare ``end_call()`` back. Returns once it has.
        ``held``: the reply's model call is the session's agent's ``_UnwindsSlowly`` one."""
        tracker = FakePlaybackTracker()
        model = _hangs_up_with(GOODBYE, self.UNHEARD, self.REPLY)
        if held:
            from .test_speculative_settling import _UnwindsSlowly

            model.model = _UnwindsSlowly(handler=model._reply, at=2)
        session, stt, _tts = _session(
            model,
            tools=[Tool(name="end_call", handler=end_call)],
            tracker=tracker,
            speculative_generation=True,
            ignore_backchannels=filtered,
            **config,
        )
        session.END_CALL_TAIL_SECS = 0.1  # as in ``_ending``
        events: list[VoiceSessionEvent] = []
        call = await _call(session, events)
        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Vale, gracias, adiós."))
        await _until(lambda: session._end_call_task is not None and GOODBYE in _texts(events))
        await _until(lambda: not session._is_speaking and not session._active_turn_user_text)
        await stt.inject(TranscriptEvent(type="partial", text="okay so"))
        await _until(lambda: session._caller.partial_text == "okay so")
        tracker.playing = False
        await session._maybe_start_speculative("okay so", source="smart_turn")
        await _until(lambda: session._speculative_attempt is not None and session._is_speaking)
        # Over the goodbye's last audio: a backchannel however long the reply took to start (past the backchannel
        # window after the goodbye, «Okay.» is a turn).
        tracker.playing = True
        await stt.inject(TranscriptEvent(type="committed", text="Okay."))
        await _until(lambda: session._caller.dropped_text == "Okay." and not session._caller_commit_undecided())
        tracker.playing = False
        await _until(lambda: session._end_call_task is None)
        return session, stt, events, call

    @pytest.mark.parametrize("filtered", [False, True])
    async def test_a_reply_left_while_the_call_ended_goes_when_the_call_goes_on(self, filtered: bool) -> None:
        # The reply on «okay so» was left to its utterance because the call was ending; once it goes on, nothing would
        # release it, and the turn held the line for good: no idle prompt, no idle hangup. It goes as it would have
        # with the call going on.
        session, _stt, events, call = await self._bare_left(filtered, user_idle=self.USER_IDLE)
        await _until(lambda: session._speculative_attempt is None)
        await asyncio.wait_for(call, timeout=15.0)
        assert session.closed
        assert "¿Sigue ahí?" in _texts(events)
        assert self.UNHEARD not in _texts(events)

    @pytest.mark.parametrize("filtered", [False, True])
    async def test_the_request_whose_reply_went_as_the_call_went_on_is_answered(self, filtered: bool) -> None:
        # The reply on «okay so» went with the call's end taken back. The request's own final after it, the words the
        # reply was started on, is a turn: the reply is generated again, and the call stays up.
        from .test_speculative_settling import _record_decisions

        session, stt, events, call = await self._bare_left(filtered, held=True)
        held = session.agent.model
        try:
            # The final comes while the reply's task is still unwinding. Until that had ended the detector read the
            # reply's words as the caller's turn, and dropped «Okay so.» as a refinement of them.
            await asyncio.wait_for(held.cancelled.wait(), timeout=5.0)
            assert session._speculative_attempt is None
            decisions = _record_decisions(session)
            await stt.inject(TranscriptEvent(type="committed", text="Okay so."))
            await _until(lambda: decisions)
            held.unwound.set()
            await _until(lambda: self.REPLY in _texts(events))
            assert any(e.role == "user" and e.text == "Okay so." for e in session.transcript)
            assert self.UNHEARD not in _texts(events)
            assert not session.closed
        finally:
            held.unwound.set()
            await stt.finish()
            await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize(
        ("ending", "attempt", "final", "said"),
        [
            ("hangup", "okay but", "Okay, bye.", "Okay, but one more thing."),
            ("transfer", "okay so", "Okay.", "Okay so one more thing."),
        ],
    )
    async def test_the_request_whose_reply_went_at_the_bound_is_answered(
        self, ending: str, attempt: str, final: str, said: str
    ) -> None:
        # The bound took the reply on ``attempt`` for one on ``final`` respelled, and the request it was started on
        # comes while that reply's task is still unwinding: a turn, and the call stays up. Until the task had ended
        # the detector read the reply's words as the caller's turn and dropped the request as a refinement of them:
        # the call ended on it.
        from .test_speculative_settling import _record_decisions

        session, stt, events, call, release = await self._left(
            attempt, final, ending=ending, held_at=2 if ending == "transfer" else 1, bound=self.SHORT_BOUND
        )
        held = session.agent.model
        try:
            decisions = _record_decisions(session)
            release.set()
            await asyncio.wait_for(held.cancelled.wait(), timeout=5.0)
            assert session._speculative_attempt is None and not session.closed
            await stt.inject(TranscriptEvent(type="committed", text=said))
            await _until(lambda: decisions)
            held.unwound.set()
            await _until(lambda: self.REPLY in _texts(events))
            assert any(e.role == "user" and e.text == said for e in session.transcript)
            assert self.UNHEARD not in _texts(events)
            assert not session.closed
        finally:
            held.unwound.set()
            await stt.finish()
            await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize(
        ("ending", "before", "goodbye", "final"),
        [
            ("hangup", "okay so", "Okay so, thanks, bye.", "Okay."),
            ("transfer", "vale pasame", "Vale, pásame con ventas.", "Vale."),
        ],
    )
    @pytest.mark.parametrize("filtered", [False, True])
    async def test_a_partial_of_the_turn_that_ended_the_call_holds_nothing(
        self, ending: str, before: str, goodbye: str, final: str, filtered: bool
    ) -> None:
        # The last partial is of the caller's own goodbye (or request to be put through), which the turn that ended
        # the call took. The «Okay.» after it has none of its own: that old partial, which goes on past it, held the
        # call as for a request still coming, 1.9 s instead of 0.5.
        session, stt, _events, call, tracker = await self._ending(
            ending, speculative=False, request=goodbye, before=before, ignore_backchannels=filtered
        )
        tracker.playing = False
        sent = time.monotonic()
        await stt.inject(TranscriptEvent(type="committed", text=final))
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert time.monotonic() - sent < session.CALL_ENDING_LEFT_REPLY_SECS

    @pytest.mark.parametrize(
        ("ending", "partial", "final", "filtered"),
        [
            *(
                ("hangup", partial, final, filtered)
                for partial, final in (
                    ("okay bye bye", "Okay."),
                    ("gracias adios", "Gracias."),
                    ("vale vale", "Vale."),
                    ("sí sí", "Sí."),
                    # The words past the goodbye are no goodbye of their own, but the whole partial is one.
                    ("bye take care", "Bye."),
                    ("adiós muchas gracias", "Adiós."),
                    ("okay bye then", "Okay, bye."),
                )
                for filtered in (False, True)
            ),
            # Over a handoff the session drops these as backchannels; «Gracias.» and «Bye.» are turns, and so is
            # «Okay.» after «okay bye bye» unless filtered.
            *(("transfer", "vale vale", "Vale.", filtered) for filtered in (False, True)),
            *(("transfer", "sí sí", "Sí.", filtered) for filtered in (False, True)),
            ("transfer", "okay bye bye", "Okay.", True),
        ],
    )
    async def test_a_partial_that_only_answers_the_last_line_holds_nothing(
        self, ending: str, partial: str, final: str, filtered: bool
    ) -> None:
        # The partial goes on past the dropped commit, but only with more of an answer to the agent's goodbye or
        # handoff («okay bye bye» past «Okay.»): no request is coming, and the call does not wait (1.9 s instead of
        # 0.5).
        session, _stt, _events, call, sent = await self._dropped(
            partial, final, ending=ending, ignore_backchannels=filtered
        )
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        assert time.monotonic() - sent < session.CALL_ENDING_LEFT_REPLY_SECS

    @pytest.mark.parametrize(
        ("partial", "final", "said"),
        [
            ("okay so", "Okay.", "Okay so one more thing."),
            ("vale pero", "Vale.", "Vale, pero una cosa más."),
            # The words past the acknowledgement take the call's end back. All of the partial («vale no») read as an
            # answer to the goodbye or handoff, and the call ended 0.5 s on.
            ("vale no", "Vale.", "No, espera, prefiero que me ayudes tú."),
            ("okay no", "Okay.", "No, wait, I'd rather you help me."),
        ],
    )
    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_an_acknowledgement_the_last_partial_goes_on_past_keeps_the_call_for_the_request(
        self, partial: str, final: str, said: str, filtered: bool, ending: str
    ) -> None:
        # With default timings and no speculative reply, the call used to end 0.5 s after
        # the dropped acknowledgement. The rest of the caller's request arrives at 1 s.
        session, stt, events, call, _sent = await self._dropped(
            partial, final, ending=ending, ignore_backchannels=filtered, default_timing=True
        )
        dropped = time.monotonic()
        await _until(lambda: time.monotonic() - dropped >= 1.0, timeout=6.0)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text=said))
        await _until(lambda: self.REPLY in _texts(events))
        assert any(e.role == "user" and e.text == said for e in session.transcript)
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("ending", ["hangup", "transfer"])
    async def test_an_acknowledgement_the_last_partial_goes_on_past_holds_the_call_only_the_bound(
        self, filtered: bool, ending: str
    ) -> None:
        # Nothing more: the call ends at the bound (about 1.9 s on), before a request final 3 s on would come.
        session, _stt, _events, call, sent = await self._dropped(
            "okay so", "Okay.", ending=ending, ignore_backchannels=filtered, bound=self.HOLD_BOUND
        )
        await asyncio.wait_for(call, timeout=10.0)
        assert session.closed
        # The coarse clock reads up to a tick early.
        assert session.CALL_ENDING_LEFT_REPLY_SECS - COARSE_TICK <= time.monotonic() - sent < 5.0

    @pytest.mark.parametrize("arrived", ["partial", "commit", "hold"])
    async def test_caller_activity_while_waiting_for_the_turn_lock_preserves_the_reply(self, arrived: str) -> None:
        session, _stt, _tts = _session(_Model(self.UNHEARD), speculative_generation=True)
        try:
            await session._maybe_start_speculative("okay but", source="smart_turn")
            attempt = session._speculative_attempt
            assert attempt is not None
            session._left_attempt = (attempt, time.monotonic() - 3)
            async with session._user_turn_lock:
                release = asyncio.create_task(session._release_left_reply())
                await asyncio.sleep(0)
                if arrived == "partial":
                    session._caller.partial_text = "okay but I need"
                    session._caller.partial_at = time.monotonic()
                elif arrived == "commit":
                    session._commits_in_flight += 1
                else:
                    session._caller.held_text = "okay but I need"
            await asyncio.wait_for(release, timeout=2.0)
            assert session._speculative_attempt is attempt
            assert not attempt.settled
        finally:
            await session.close()

    async def test_a_reply_on_a_respelled_goodbye_keeps_the_call_while_the_request_goes_on(self) -> None:
        # The words were "Okay, but…": partials go on past the bound, then the final is a request.
        session, stt, events, call, release = await self._left("okay but", "Okay, bye.")
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        for partial in ("okay but one", "okay but one more", "okay but one more thing"):
            heard = time.monotonic()
            await stt.inject(TranscriptEvent(type="partial", text=partial))
            await _until(lambda heard=heard: time.monotonic() - heard >= 0.6)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="Okay, but one more thing."))
        await _until(lambda: self.REPLY in _texts(events))
        assert not session.closed
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)

    async def test_a_reply_keeps_the_call_while_the_caller_is_heard_without_words(self) -> None:
        # The transcriber lags: local VAD hears the caller past the bound, and the final comes 1.5 s after the
        # speech ends, within the bound. Had the speech not counted, the reply would have gone at the bound, and
        # the call about 1 s after the speech (VAD window, playback tail), before that final.
        session, stt, events, call, release = await self._left("okay but", "Okay, bye.")
        vad = _Speaking()
        session._endpointer = vad  # type: ignore[assignment]
        session.CALL_ENDING_LEFT_REPLY_SECS = 2.0  # 0.5 s either side of that final
        release.set()
        await _until(lambda: not session._caller_commit_undecided())
        dropped = _session_now()
        await _until(lambda: _session_now() - dropped >= 2.5, timeout=10.0)
        vad.stop()
        await _until(lambda: _session_now() - vad.ended_at >= 1.5, timeout=10.0)
        assert not session.closed
        await stt.inject(TranscriptEvent(type="committed", text="Okay, but one more thing."))
        await _until(lambda: self.REPLY in _texts(events))
        assert not session.closed
        session._endpointer = None
        await stt.finish()
        await asyncio.wait_for(call, timeout=10.0)
