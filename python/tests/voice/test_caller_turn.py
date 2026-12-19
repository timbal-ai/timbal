"""The caller's clocks and transcript transitions, without a provider or timer task."""

from types import SimpleNamespace

import pytest
from timbal.voice._caller_turn import CallerTurn


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr("timbal.voice._caller_turn.time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


class TestCallerTurn:
    def test_caption_revisions_and_recovery_share_one_order(self, clock: SimpleNamespace) -> None:
        caller = CallerTurn()
        assert caller.note_partial("Where is my order", 2.5)
        first = caller.words_at
        assert caller.check_partial() == "Where is my order"
        assert not caller.note_partial("Where is my order", 2.5)
        assert not caller.note_partial("Where is my order?", 2.5)
        assert caller.partial_at > caller.checked_at > first
        assert caller.words_at == first
        assert not caller.note_partial("Where is my order today?", 2.5)
        assert caller.words_at == caller.partial_at > first
        caller.take("Where is my order today?")
        caller.consume("Okay.")
        assert caller.dropped_text == "Okay."
        assert caller.taken_segment == "Where is my order today?"
        assert caller.settled_at > caller.taken_at > caller.partial_at
        assert not caller.pending_partial

        # A provider final and a trailing caption expire at different times.
        assert not caller.note_partial("Okay", 2.5)
        assert not caller.pending_partial
        clock.now += 2.75
        assert caller.repeats_consumed("Okay")
        assert caller.note_partial("Okay", 2.5)
        assert caller.pending_partial
        assert not caller.repeats_consumed("Okay")

    def test_noise_keeps_deadline_but_speech_renews_it(self, clock: SimpleNamespace) -> None:
        caller = CallerTurn()
        caller.commit_arrived()
        caller.hold(
            "deliver to Girona", 2.0, segment="to Girona", release_on_audio=True, quiet_since=9.5, partial_since=10
        )
        caller.vad_extension = 0.25
        clock.now += 0.5
        caller.commit_arrived()
        assert caller.rearm("echo", 1.0) == 1.5
        assert caller.deadline == 12.0
        assert caller.vad_extension == 0.25
        clock.now += 0.5
        caller.commit_arrived()
        assert caller.rearm("hesitation", 1.0) == 2.0
        assert caller.deadline == 13.0
        assert caller.vad_extension == 0
        assert (caller.quiet_since, caller.partial_since) == (9.5, 10)
        assert caller.held_segment == "to Girona"
        caller.revise_hold("deliver")
        assert caller.held_segment == ""
        assert not caller.can_release(10)
