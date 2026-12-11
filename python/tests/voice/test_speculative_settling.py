"""Speculative attempts: which dropped commit settles one, and what the turn detector hears around it.

From the review of timbal-ai/timbal#323 on 1931da8e. A held reply is silence to the caller: it is neither
the assistant speaking (backchannels, unfinished holds) nor something that can echo.
"""

from __future__ import annotations

import asyncio
import time
import types

import pytest
from timbal.voice import TranscriptEvent

from .test_speculative import _Drive, _session, _until


def _fake_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    import timbal.voice.session as session_module

    clock = [time.monotonic()]
    monkeypatch.setattr(
        session_module,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock[0], time=time.time, perf_counter=time.perf_counter),
    )
    return clock


def _record_decisions(session) -> list[tuple[str, str | None]]:
    decisions: list[tuple[str, str | None]] = []
    decide = session.turn_detector.on_committed

    async def recorded(text, state):
        decision = await decide(text, state)
        decisions.append((text, decision.reason))
        return decision

    session.turn_detector.on_committed = recorded
    return decisions


def _gate_decisions(session) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the turn detector's next decisions until ``release`` is set; ``deciding`` says one is waiting.

    A detector that scores audio awaits an executor: anything else (Smart Turn starting a reply) runs meanwhile.
    """
    deciding, release = asyncio.Event(), asyncio.Event()
    decide = session.turn_detector.on_committed

    async def gated(text, state):
        deciding.set()
        await release.wait()
        return await decide(text, state)

    session.turn_detector.on_committed = gated
    return deciding, release


async def _heard_reply(session, stt, drive, prompt: str) -> int:
    await stt.inject(TranscriptEvent(type="committed", text=prompt))
    await _until(lambda: drive.audio())
    await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
    await _until(lambda: not session._assistant_audio_playing)
    return len(drive.audio())


class TestASmartTurnFinalSettlesItsAttempt:
    async def test_a_hesitation_final_that_drops_a_word_releases_the_attempt(self) -> None:
        session, stt, _tts, model = _session(["Reply."])
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt):
            await stt.inject(TranscriptEvent(type="partial", text="um okay"))
            await _until(lambda: session._latest_partial_text == "um okay")
            await session._maybe_start_speculative("um okay", source="smart_turn")
            await _until(lambda: model.call_count >= 1)
            await stt.inject(TranscriptEvent(type="committed", text="Um."))  # dropped: a hesitation
            await _until(lambda: session._speculative_attempt is None)
            await _until(lambda: not session._is_speaking)

    async def test_a_final_with_more_words_dropped_as_echo_releases_the_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Should I book a table for two?", "Booked.", "Fallback."])
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            await _heard_reply(session, stt, drive, "I want to eat out")
            clock[0] += 0.3
            await stt.inject(TranscriptEvent(type="partial", text="book a table"))
            await _until(lambda: session._latest_partial_text == "book a table")
            await session._maybe_start_speculative("book a table", source="smart_turn")
            await _until(lambda: model.call_count >= 2)
            clock[0] += 0.5
            await stt.inject(TranscriptEvent(type="committed", text="book a table for two"))  # dropped: echo
            await _until(lambda: session._speculative_attempt is None)

    @pytest.mark.xfail(
        strict=True,
        reason="The stale-partial sweep (on main) still rescues a partial whose final was dropped: an IGNOREd "
        "commit does not move _last_commit_at, by design for echo the AEC let through.",
    )
    async def test_the_sweep_does_not_answer_a_partial_the_final_revised_away(self) -> None:
        session, stt, _tts, model = _session(["Reply to um okay.", "Other."])
        session._stale_partial_commit_secs = 0.5
        session._stale_partial_poll_secs = 0.05
        decisions = _record_decisions(session)
        async with _Drive(session, stt) as drive:
            await stt.inject(TranscriptEvent(type="partial", text="um okay"))
            await _until(lambda: session._latest_partial_text == "um okay")
            await session._maybe_start_speculative("um okay", source="smart_turn")
            await _until(lambda: model.call_count >= 1)
            await stt.inject(TranscriptEvent(type="committed", text="Um."))
            # The final, then the sweep's synthesized commit of the stranded partial.
            await _until(lambda: len(decisions) >= 2, timeout=5)
            await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
            users = [e.text for e in session.transcript if e.role == "user"]
        assert users == [] and not drive.audio(), (users, len(drive.audio()))


class TestAHeldReplyIsSilence:
    @pytest.mark.parametrize("speculate", [False, True])
    async def test_an_okay_answering_a_question_is_a_turn(
        self, monkeypatch: pytest.MonkeyPatch, speculate: bool
    ) -> None:
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Shall I book it?", "Booked.", "Fallback."], speculative=speculate)
        session.turn_detector.ignore_backchannels = True
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            clock[0] += 3.0  # past every grace
            if speculate:
                await stt.inject(TranscriptEvent(type="eager", text="okay"))
                await _until(lambda: model.call_count >= 2)
            await stt.inject(TranscriptEvent(type="committed", text="Okay."))
            await _until(lambda: len(drive.audio()) > heard)
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table", "Okay."]

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    @pytest.mark.parametrize("speculate", [False, True])
    async def test_a_quick_okay_answering_a_question_is_a_turn(
        self, monkeypatch: pytest.MonkeyPatch, speculate: bool, ignore_backchannels: bool
    ) -> None:
        """People answer a yes/no question well inside the backchannel window. A reply started on the answer is
        held, so the caller hears silence: it is not the assistant speaking over them."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Shall I book it?", "Booked.", "Fallback."], speculative=speculate)
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]  # the question's audio played to its end just now
            clock[0] += 0.3  # inside the backchannel window
            if speculate:
                await stt.inject(TranscriptEvent(type="eager", text="okay"))
                await _until(lambda: model.call_count >= 2)
            await stt.inject(TranscriptEvent(type="committed", text="Okay."))
            await _until(lambda: len(drive.audio()) > heard)
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table", "Okay."]
        assert "Booked." in drive.assistant_text()

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    @pytest.mark.parametrize("speculate", [False, True])
    async def test_a_quick_okay_after_a_statement_is_dropped_with_the_reply_started_on_it(
        self, monkeypatch: pytest.MonkeyPatch, speculate: bool, ignore_backchannels: bool
    ) -> None:
        """The same «okay» after a statement is a backchannel, whether the detector drops it or the session does,
        and whether or not a reply was started on it: a turn does not depend on speculation. The reply goes too."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["It is booked.", "Unheard reply.", "Fallback."], speculative=speculate)
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]
            clock[0] += 0.3
            if speculate:
                await stt.inject(TranscriptEvent(type="eager", text="okay"))
                await _until(lambda: model.call_count >= 2)
            await stt.inject(TranscriptEvent(type="committed", text="Okay."))
            await _until(lambda: session._dropped_commit_text == "Okay.")
            await _until(lambda: session._speculative_attempt is None and not session._is_speaking)
            await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
            assert len(drive.audio()) == heard
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table"]
        assert "Unheard" not in drive.assistant_text()

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    async def test_an_answer_whose_reply_started_while_the_detector_decided_is_a_turn(
        self, monkeypatch: pytest.MonkeyPatch, ignore_backchannels: bool
    ) -> None:
        """Smart Turn can start the reply to «okay» while the detector is still deciding about its final. The
        reply is held, unheard: the answer is no backchannel over the assistant, and it confirms that reply."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Shall I book it?", "Booked.", "Fallback."])
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]  # the question's audio played to its end just now
            clock[0] += 0.3  # inside the backchannel window
            deciding, release = _gate_decisions(session)
            await stt.inject(TranscriptEvent(type="committed", text="Okay."))
            await asyncio.wait_for(deciding.wait(), timeout=5)
            await session._maybe_start_speculative("okay", source="smart_turn")
            await _until(lambda: model.call_count >= 2 and session._is_speaking)
            release.set()
            await _until(lambda: len(drive.audio()) > heard)
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table", "Okay."]
        assert "Booked." in drive.assistant_text() and model.call_count == 2

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    async def test_an_ack_whose_reply_started_while_the_detector_decided_is_dropped_with_it(
        self, monkeypatch: pytest.MonkeyPatch, ignore_backchannels: bool
    ) -> None:
        """The same race after a statement: «okay» is dropped as a backchannel (by the detector, or by the session),
        and the reply started on it goes too. Left held, it would keep the line busy until something else settled
        it: a hangup or a transfer waits on it."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["It is booked.", "Unheard reply.", "Fallback."])
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]
            clock[0] += 0.3
            deciding, release = _gate_decisions(session)
            await stt.inject(TranscriptEvent(type="committed", text="Okay."))
            await asyncio.wait_for(deciding.wait(), timeout=5)
            await session._maybe_start_speculative("okay", source="smart_turn")
            await _until(lambda: model.call_count >= 2 and session._is_speaking)
            release.set()
            await _until(lambda: session._dropped_commit_text == "Okay.")
            await _until(lambda: session._speculative_attempt is None and not session._is_speaking)
            assert len(drive.audio()) == heard
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table"]
        assert "Unheard" not in drive.assistant_text()

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    @pytest.mark.parametrize("started", ["before_the_commit", "while_the_detector_decided"])
    async def test_an_ack_whose_final_repeats_the_partial_is_dropped_with_its_reply(
        self, monkeypatch: pytest.MonkeyPatch, started: str, ignore_backchannels: bool
    ) -> None:
        """Smart Turn starts a reply on the partial «vale»; the final is «Vale, vale.». A final that extends or
        trims the partial is still that utterance's: dropped, it takes the reply with it, whenever it started."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Te paso ahora.", "Unheard reply.", "Fallback."])
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]
            clock[0] += 0.3
            if started == "before_the_commit":
                await session._maybe_start_speculative("vale", source="smart_turn")
                await _until(lambda: model.call_count >= 2 and session._is_speaking)
                await stt.inject(TranscriptEvent(type="committed", text="Vale, vale."))
            else:
                deciding, release = _gate_decisions(session)
                await stt.inject(TranscriptEvent(type="committed", text="Vale, vale."))
                await asyncio.wait_for(deciding.wait(), timeout=5)
                await session._maybe_start_speculative("vale", source="smart_turn")
                await _until(lambda: model.call_count >= 2 and session._is_speaking)
                release.set()
            await _until(lambda: session._dropped_commit_text == "Vale, vale.")
            await _until(lambda: session._speculative_attempt is None and not session._is_speaking)
            assert not session._end_call_output_busy()
            assert len(drive.audio()) == heard
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table"]
        assert "Unheard" not in drive.assistant_text()

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    @pytest.mark.parametrize(("partial", "final"), [("o kay", "Okay."), ("oh kay", "Okay."), ("o k", "OK.")])
    async def test_an_ack_whose_final_respells_the_partial_is_dropped_with_its_reply(
        self, monkeypatch: pytest.MonkeyPatch, partial: str, final: str, ignore_backchannels: bool
    ) -> None:
        """Smart Turn starts a reply on the partial «o kay»; the recognizer's final spells it «Okay.». A
        respelling is the same utterance: dropped, it takes the reply with it (held, it would keep the line busy:
        a committed hangup waits on it until its cap)."""
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["It is booked.", "Unheard reply.", "Fallback."])
        session.turn_detector.ignore_backchannels = ignore_backchannels
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt) as drive:
            heard = await _heard_reply(session, stt, drive, "I need a table")
            session._last_assistant_active_at = clock[0]
            clock[0] += 0.3
            await session._maybe_start_speculative(partial, source="smart_turn")
            await _until(lambda: model.call_count >= 2 and session._is_speaking)
            await stt.inject(TranscriptEvent(type="committed", text=final))
            await _until(lambda: session._dropped_commit_text == final)
            await _until(lambda: session._speculative_attempt is None and not session._is_speaking)
            assert not session._end_call_output_busy()
            assert len(drive.audio()) == heard
        assert [e.text for e in session.transcript if e.role == "user"] == ["I need a table"]
        assert "Unheard" not in drive.assistant_text()

    @pytest.mark.parametrize("speculate", [False, True])
    async def test_an_unfinished_final_is_held(self, speculate: bool) -> None:
        from timbal.voice.turn_detection import ProviderTurnDetector

        session, stt, _tts, model = _session(["A reply to half a sentence.", "Fallback."], speculative=speculate)
        session.turn_detector = ProviderTurnDetector(hold_unfinished_secs=5.0)
        session._stale_partial_commit_secs = 60.0
        async with _Drive(session, stt):
            if speculate:
                await stt.inject(TranscriptEvent(type="eager", text="I need it for the"))
                await _until(lambda: model.call_count >= 1)
            await stt.inject(TranscriptEvent(type="committed", text="I need it for the"))
            await _until(lambda: session._held_user_text == "I need it for the")


class TestTheEchoReferenceAroundADiscardedAttempt:
    async def test_the_heard_reply_still_echoes_after_an_attempt_is_discarded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Say cancel to stop the booking.", "Unheard attempt reply.", "Fallback."])
        async with _Drive(session, stt) as drive:
            await _heard_reply(session, stt, drive, "hi")
            clock[0] += 0.3
            await stt.inject(TranscriptEvent(type="eager", text="cancel"))
            await _until(lambda: "Unheard" in session._turn_assistant_text)
            await stt.inject(TranscriptEvent(type="resumed", text=""))
            await _until(lambda: session.speculative_generations_discarded == 1)
            await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
            clock[0] += 0.3
            assert "Say cancel to stop the booking." in session._turn_state().assistant_text

    async def test_an_unheard_discarded_reply_is_not_an_echo_reference(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(["Hello there.", "Sure, booked for Friday.", "Fallback."])
        async with _Drive(session, stt) as drive:
            await _heard_reply(session, stt, drive, "hi")
            clock[0] += 5.0
            await stt.inject(TranscriptEvent(type="eager", text="book it"))
            await _until(lambda: "Friday" in session._turn_assistant_text)
            await stt.inject(TranscriptEvent(type="resumed", text=""))
            await _until(lambda: session.speculative_generations_discarded == 1)
            await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
            clock[0] += 0.3
            assert "Friday" not in session._turn_state().assistant_text

    @pytest.mark.parametrize("speculate", [False, True])
    async def test_a_late_echo_after_a_discarded_attempt_is_not_a_turn(
        self, monkeypatch: pytest.MonkeyPatch, speculate: bool
    ) -> None:
        clock = _fake_clock(monkeypatch)
        session, stt, _tts, model = _session(
            ["Say cancel to stop the booking.", "Unheard attempt reply.", "Ghost reply."], speculative=speculate
        )
        decisions = _record_decisions(session)
        async with _Drive(session, stt) as drive:
            await _heard_reply(session, stt, drive, "hi")
            session._last_assistant_active_at = clock[0]  # a partial saw the reply's audio playing to its end
            decisions.clear()
            clock[0] += 0.3
            if speculate:
                await stt.inject(TranscriptEvent(type="eager", text="I want"))
                await _until(lambda: "Unheard" in session._turn_assistant_text)
                await stt.inject(TranscriptEvent(type="partial", text="I want to"))  # the caller kept going
                await _until(lambda: session.speculative_generations_discarded == 1)
                await _until(lambda: session._current_turn_task is None or session._current_turn_task.done())
            clock[0] += 0.5  # the reply's echo lands 0.8 s after its audio ended: inside the grace
            await stt.inject(TranscriptEvent(type="committed", text="Say cancel to stop the booking"))
            await _until(lambda: decisions)
        assert decisions == [("Say cancel to stop the booking", "echo")]
        assert "Say cancel to stop the booking" not in [e.text for e in session.transcript if e.role == "user"]
