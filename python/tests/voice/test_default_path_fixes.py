"""Default-path fixes found by replaying English, Spanish and Catalan calls on Scribe.

* A commit that ends on a Catalan connective ("però", lowercase "i") or a filler phrase ("o sea") is held like its
  English and Spanish counterparts.
* A dropped commit during a hold (noise, an echo, a hallucination) keeps the hold's deadline; the caller still
  speaking ("um", a lone "the", "mm-hmm") restarts it.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import TranscriptEvent, VoiceSession, VoiceSessionEvent
from timbal.voice import session as voice_session_module
from timbal.voice.turn_detection import (
    CommitAction,
    CommitDecision,
    PartialDecision,
    TurnDetector,
    _ends_unfinished,
)

from .test_session import DelayedMockSTT, MockTTS, _arm_vad, _FakeEndpointer


@pytest.mark.parametrize(
    ("text", "unfinished"),
    [
        ("Vull canviar l'adreça i", True),
        ("Vull pa, però", True),
        ("Vull la comanda perquè", True),
        ("Vull el paquet amb", True),
        ("Vull anar-hi per", True),
        ("Dona'm els", True),
        ("Vull saber quan", True),
        ("Quiero cambiar la fecha, o sea", True),
        ("Quiero eso, es decir", True),
        ("Vull canviar, és a dir", True),
        ("Vull canviar, o sigui", True),
        # Words that end finished sentences too.
        ("So do I.", False),
        ("Me and I", False),
        ("It makes sense.", False),
        ("O sea.", False),
        ("Lo que sea.", False),
        ("Per.", False),
        ("Els.", False),
        ("Quan.", False),
        ("Sí.", False),
        # English names that are Catalan words too, written capitalized.
        ("My name is Per.", False),
        ("Hi, this is Per.", False),
        ("My name is Quan.", False),
        ("Can I speak to Els.", False),
        # "doncs" after a closing is "then".
        ("D'acord, doncs.", False),
        ("Adéu, doncs.", False),
        # A spelled letter "i".
        ("La letra i.", False),
        ("Yes, with an i.", False),
        ("Iolanda, con i.", False),
        ("Acaba en i.", False),
        ("Ends in i.", False),
        # Capitalized, the Catalan words that are not English names are connectives all the same; those that are,
        # are names wherever they stand.
        ("Vull pa. Però", True),
        ("Vull canviar la data. Perquè", True),
        ("Però.", True),
        ("Amb.", True),
        ("I'm calling for Mr. Quan.", False),
        ("Can I speak with Mrs. Els.", False),
        ("Who's calling? Per.", False),
        ("Hi. Per.", False),
        ("Yes. Quan.", False),
    ],
)
def test_catalan_connectives_and_filler_phrases_hold(text: str, unfinished: bool) -> None:
    assert _ends_unfinished(text) is unfinished


class _HoldThenDrop(TurnDetector):
    """Holds the first commit, then drops every later one with ``reason``."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.n = 0

    async def on_partial(self, text, state):  # noqa: ARG002
        return PartialDecision.IGNORE

    async def on_committed(self, text, state):  # noqa: ARG002
        self.n += 1
        if self.n == 1:
            return CommitDecision(action=CommitAction.HOLD, text=text, reason="test_hold", hold_timeout_secs=30.0)
        return CommitDecision(action=CommitAction.IGNORE, text=text, reason=self.reason)


async def _until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


# Windows' ``time.monotonic()`` before Python 3.13 ticks every 15.6 ms; 100 ms makes a shared tick certain anywhere.
COARSE_TICK = 0.1


def _session_now() -> float:
    """The session's clock: coarse in the ``coarse_clock`` run."""
    return voice_session_module.time.monotonic()


class TestDroppedCommitDuringAHold:
    @pytest.fixture(autouse=True, params=["clock", "coarse_clock"])
    def _session_clock(self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
        """Also with the session's clock in coarse ticks, as on Windows with Python 3.11/3.12 (asyncio's timers
        untouched): what the test writes into the session is read from that clock too, as the session's own is."""
        if request.param == "coarse_clock":
            coarse = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("_")})
            coarse.monotonic = lambda: time.monotonic() // COARSE_TICK * COARSE_TICK
            monkeypatch.setattr(voice_session_module, "time", coarse)
            monkeypatch.setattr("timbal.voice._caller_turn.time", coarse)

    async def _deadline_after_drop(self, reason: str) -> tuple[float, float, float | None]:
        """The hold's deadline set just before the drop, and the one after it (anchors in ``self.anchors``)."""
        detector = _HoldThenDrop(reason)
        stt = DelayedMockSTT()
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=stt,
            tts=MockTTS(),
            turn_detector=detector,
            hold_timeout_secs=30.0,
        )
        events: list[VoiceSessionEvent] = []
        result: dict[str, float] = {}

        async def _empty():
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            await _until(lambda: any(getattr(e, "type", None) == "session_started" for e in events))
            await stt.inject(TranscriptEvent(type="committed", text="I would like to change the"))
            await _until(lambda: session._caller.held_text is not None and session._hold_task is not None)
            # As if most of the hold had already gone by: 2 s of the 30 left.
            session._caller.deadline = _session_now() + 2.0
            result["before"] = session._caller.deadline
            result["anchor_before"] = session._caller.anchor
            hold = session._hold_task
            await stt.inject(TranscriptEvent(type="committed", text="and the address too"))
            # The session runs a clone of the detector it was given.
            await _until(
                lambda: (
                    session.turn_detector.n == 2 and session._hold_task is not hold and session._hold_task is not None
                )
            )
            result["after"] = session._caller.deadline
            result["armed"] = session._caller.hold_timeout
            result["anchor_after"] = session._caller.anchor
            # Nothing else to check: the hold is not left to expire into a turn.
            session._cancel_hold()
            session._caller.held_text = None
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        self.anchors = (result["anchor_before"], result["anchor_after"])
        return result["before"], result["after"], result["armed"]

    @pytest.mark.parametrize("reason", ["noise", "echo", "hallucination_no_vad", "garbage"])
    async def test_a_dropped_commit_keeps_the_deadline(self, reason: str) -> None:
        before, after, armed = await self._deadline_after_drop(reason)
        # Re-armed with what was left, not with the full 30 s: the same deadline, on any clock resolution.
        assert after == before
        # The full timeout stays the hold's own, for the next re-arm.
        assert armed == 30.0
        # Speech since the held fragment still extends it: measured from its own commit, not the dropped one.
        assert self.anchors[0] == self.anchors[1] > 0

    @pytest.mark.parametrize("reason", ["hesitation", "contentless", "backchannel"])
    async def test_the_caller_still_speaking_restarts_the_wait(self, reason: str) -> None:
        # "um", a lone "the", "mm-hmm": the caller is still going.
        before, after, _ = await self._deadline_after_drop(reason)
        assert after > before + 20.0
        assert self.anchors[1] > self.anchors[0]

    @pytest.mark.parametrize(
        ("speech", "age", "silent"),
        [(0.0, 1.0, True), (0.032, 1.0, False), (None, 1.0, False), (0.0, 4.0, False), (0.0, -0.1, False)],
    )
    def test_entity_extension_needs_reliable_silence_to_veto(
        self, speech: float | None, age: float, silent: bool
    ) -> None:
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=DelayedMockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
        )
        anchor = _session_now() - age
        assert not session._entity_partial_is_silent(anchor)
        _arm_vad(session, _FakeEndpointer(speech))
        assert session._entity_partial_is_silent(anchor) is silent
        session._vad_evidence = False
        assert not session._entity_partial_is_silent(anchor)

    async def test_silent_partial_cannot_renew_an_expired_order_number(self) -> None:
        """A discarded final used to give its partial another full entity wait."""
        stt = DelayedMockSTT()
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=stt,
            tts=MockTTS(),
            turn_detector=_HoldThenDrop("hallucination_no_vad"),
            entity_patience=True,
            entity_patience_secs=30,
        )
        _arm_vad(session, _FakeEndpointer(0.0))
        order = "Vull saber com va la comanda 1002."
        async with asyncio.timeout(8):
            consumer = asyncio.create_task(session._process_stt_events())
            try:
                await stt.inject(TranscriptEvent(type="committed", text=order))
                await _until(lambda: session._caller.held_text == order)
                # The original deadline has elapsed. The dropped final re-arms
                # the hold at zero, even on a clock that has not ticked yet.
                session._caller.anchor = _session_now() - 1.0
                session._caller.deadline = _session_now() - 0.1
                await stt.inject(TranscriptEvent(type="partial", text="Vale."))
                await stt.inject(TranscriptEvent(type="committed", text="Vale."))
                await _until(lambda: bool(session.transcript))
                assert [line.text for line in session.transcript if line.role == "user"] == [order]
            finally:
                await stt.finish()
                await consumer

    async def test_a_dropped_commit_does_not_end_a_hold_the_callers_speech_extended(self) -> None:
        # The caller went on speaking after the held fragment, past the hold's deadline. A noise commit in the middle
        # re-arms the hold with nothing left of the deadline: it must still see that speech and wait for it.
        detector = _HoldThenDrop("noise")
        stt = DelayedMockSTT()
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=stt,
            tts=MockTTS(),
            turn_detector=detector,
            hold_timeout_secs=30.0,
        )
        events: list[VoiceSessionEvent] = []
        asked: list[float] = []

        def _speech_since(anchor: float) -> bool:
            asked.append(anchor)
            return True

        session._vad_confirms_speech_since = _speech_since
        session._vad_hears_speech_now = lambda anchor: False  # noqa: ARG005

        async def _empty():
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            await _until(lambda: any(getattr(e, "type", None) == "session_started" for e in events))
            await stt.inject(TranscriptEvent(type="committed", text="I would like to change the"))
            await _until(lambda: session._caller.held_text is not None and session._hold_task is not None)
            try:
                held_anchor = session._caller.anchor
                # Partials extended the hold past its deadline: the caller is speaking now.
                session._caller.deadline = _session_now() - 1.0
                # Stamped as the session stamps a partial: after the held commit even in the same clock tick.
                session._caller.partial_at = session._caller.stamp()
                await stt.inject(TranscriptEvent(type="committed", text="mm"))
                await _until(lambda: session.turn_detector.n == 2)
                # Either the re-armed hold sees the caller's speech, or it expires into a turn.
                await _until(lambda: bool(asked) or session._caller.held_text is None)
                assert session._caller.held_text == "I would like to change the"
                assert asked[-1] == held_anchor
            finally:
                session._cancel_hold()
                session._caller.held_text = None
                await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
