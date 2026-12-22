"""Opt-in backchannel suppression and unfinished-commit holds.

Accept criteria from the voice roadmap:

* pure EN/ES acknowledgements do not interrupt TTS, on the partial or the commit
* "no", "wait", "hold on", "stop", "actually", "espera", "para", "oh, wait",
  and "sí, pero…" still interrupt immediately
* with ``hold_unfinished_secs=1.2``, "…es que", "Necesito, eh,", and "because"
  are held and merged with the follow-up

Both knobs default off. Unfinished holds stay on the provider detector and do
not fire while the assistant is speaking, so a later resumed-merge check still
sees those commits as new turns.
"""

from __future__ import annotations

import math
import time

import pytest
from pydantic import ValidationError
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import VoiceSession
from timbal.voice.config import VoiceConfig
from timbal.voice.turn_detection import (
    _BACKCHANNEL_GRACE_SECS,
    CommitAction,
    HeuristicTurnDetector,
    LexicalTurnDetector,
    LocalAudioTurnDetector,
    PartialDecision,
    ProviderTurnDetector,
    TurnState,
    ends_with_question,
)

from .test_session import MockSTT, MockTTS


def _state(**overrides) -> TurnState:
    defaults = dict(
        assistant_active=False,
        audio_playing=False,
        assistant_text="Let me check that for you.",
        active_user_text="",
        seconds_since_turn_start=4.0,
        seconds_since_last_commit=4.0,
        seconds_since_assistant_active=None,
        partials_since_last_commit=2,
        holding=False,
        mic_speech_since_last_commit=True,
    )
    defaults.update(overrides)
    return TurnState(**defaults)


def _playing(**overrides) -> TurnState:
    return _state(assistant_active=True, audio_playing=True, seconds_since_assistant_active=None, **overrides)


_BACKCHANNELS = (
    "mhmm",
    "Mhmm.",
    "uh-huh",
    "UH-HUH",
    "uh huh",
    "yeah",
    "Yeah!",
    "yep",
    "yup",
    "okay",
    "OKAY",
    "ok",
    "right",
    "got it",
    "Got it!",
    "gotcha",
    "vale",
    "ajá",
    "Ajá.",
    "aja",
    "claro",
    "sí",
    "Sí.",
    "si",
    "yeah, okay",
    "vale, claro",
    "yeah yeah yeah",
)

_INTERRUPTS = (
    "no",
    "No.",
    "wait",
    "hold on",
    "Hold on.",
    "stop",
    "Stop!",
    "actually",
    "espera",
    "¡Espera!",
    "para",
    "¡para!",
    "oh, wait",
    "oh wait",
    "OH, WAIT",
    "sí, pero…",
    "Sí, pero quiero otra",
    "si, pero",
)


class TestBackchannelsOffByDefault:
    async def test_acknowledgement_still_takes_a_turn(self) -> None:
        det = ProviderTurnDetector()
        decision = await det.on_committed("Yeah.", _playing())
        assert decision.action is CommitAction.NEW_TURN
        assert decision.reason == "provider"

    async def test_three_yeahs_still_barge_in(self) -> None:
        det = ProviderTurnDetector()
        decision = await det.on_partial("yeah yeah yeah", _playing())
        assert decision is PartialDecision.BARGE_IN

    async def test_short_stop_partial_stays_behind_the_word_gate(self) -> None:
        """The min-words gate is unchanged until the knob is on."""
        for det in (ProviderTurnDetector(), HeuristicTurnDetector()):
            decision = await det.on_partial("Stop.", _playing())
            assert decision is PartialDecision.IGNORE

    async def test_because_is_a_turn(self) -> None:
        det = ProviderTurnDetector()
        decision = await det.on_committed("because", _state())
        assert decision.action is CommitAction.NEW_TURN
        assert decision.hold_timeout_secs is None


class TestIgnoreBackchannels:
    def _detector(self, cls=ProviderTurnDetector):
        det = cls()
        det.ignore_backchannels = True
        return det

    @pytest.mark.parametrize("text", _BACKCHANNELS)
    async def test_commit_during_playback_is_ignored(self, text: str) -> None:
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            decision = await det.on_committed(text, _playing())
            assert decision.action is CommitAction.IGNORE, text
            assert decision.reason == "backchannel", text

    @pytest.mark.parametrize("text", _BACKCHANNELS)
    async def test_partial_during_playback_does_not_barge_in(self, text: str) -> None:
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            decision = await det.on_partial(text, _playing())
            assert decision is PartialDecision.IGNORE, text

    async def test_repeated_acknowledgement_would_have_cleared_the_word_gate(self) -> None:
        det = self._detector(HeuristicTurnDetector)
        assert await det.on_partial("yeah yeah yeah", _playing()) is PartialDecision.IGNORE
        bare = HeuristicTurnDetector()
        assert await bare.on_partial("yeah yeah yeah", _playing()) is PartialDecision.BARGE_IN

    @pytest.mark.parametrize("text", _INTERRUPTS)
    async def test_commands_still_commit_as_turns(self, text: str) -> None:
        det = self._detector()
        decision = await det.on_committed(text, _playing())
        assert decision.action is CommitAction.NEW_TURN, text
        assert decision.reason == "provider", text

    @pytest.mark.parametrize("text", _INTERRUPTS)
    async def test_commands_barge_in_on_the_partial(self, text: str) -> None:
        """One-word "no" / "para" are under the min-words gate. With the knob on
        they cut TTS immediately instead of waiting next to the dropped "yeah"."""
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            decision = await det.on_partial(text, _playing())
            assert decision is PartialDecision.BARGE_IN, text

    @pytest.mark.parametrize("text", ["Espera, tinc-", "¡Espera! Me", "WAIT, I", "Stop. That's"])
    async def test_command_before_a_second_word_cuts_on_the_same_partial(self, text: str) -> None:
        for cls in (HeuristicTurnDetector, ProviderTurnDetector):
            det = self._detector(cls)
            assert await det.on_partial(text, _playing()) is PartialDecision.BARGE_IN
            assert await det.on_partial(text, _state()) is PartialDecision.IGNORE
            assert await cls().on_partial(text, _playing()) is PartialDecision.IGNORE

    @pytest.mark.parametrize(
        "text", ["Esper", "Esperarem, sí", "Espera un", "Wait for", "Stop sign", "Para mí", "No, no"]
    )
    async def test_short_partial_without_a_clear_command_waits(self, text: str) -> None:
        for cls in (HeuristicTurnDetector, ProviderTurnDetector):
            assert await self._detector(cls).on_partial(text, _playing()) is PartialDecision.IGNORE

    async def test_command_with_a_clipped_second_word_can_be_echo(self) -> None:
        state = _playing(assistant_text="Espera, tinc una altra opció.")
        for cls in (HeuristicTurnDetector, ProviderTurnDetector):
            for text in ("Espera, tinc", "Espera, tinc-"):
                assert await self._detector(cls).on_partial(text, state) is PartialDecision.IGNORE

    @pytest.mark.parametrize("text", ["okay got it", "yeah, got it!", "got it yeah", "uh-huh, okay"])
    async def test_stacked_acknowledgements_do_not_interrupt(self, text: str) -> None:
        det = self._detector()
        decision = await det.on_committed(text, _playing())
        assert decision.action is CommitAction.IGNORE, text
        assert decision.reason == "backchannel", text
        assert await det.on_partial(text, _playing()) is PartialDecision.IGNORE

    @pytest.mark.parametrize("text", ["M.", "Mm.", "mm", "mhm", "mmm", "MHM."])
    async def test_flux_mm_spellings_are_ignored_when_enabled(self, text: str) -> None:
        """Flux commits the listener noise "mm" as "M." / "Mm.". Punctuation folds those to "m" / "mm"."""
        det = self._detector()
        decision = await det.on_committed(text, _playing())
        assert decision.action is CommitAction.IGNORE, text

    async def test_flux_m_still_cuts_when_the_filter_is_off(self) -> None:
        det = ProviderTurnDetector()
        decision = await det.on_committed("M.", _playing())
        assert decision.action is CommitAction.NEW_TURN
        assert decision.reason == "provider"

    @pytest.mark.parametrize("text", ["no", "stop", "yes"])
    async def test_short_answers_are_not_treated_as_mm(self, text: str) -> None:
        det = self._detector()
        decision = await det.on_committed(text, _playing())
        assert decision.action is CommitAction.NEW_TURN, text

    async def test_a_content_word_keeps_the_interruption(self) -> None:
        det = self._detector()
        decision = await det.on_committed("okay stop", _playing())
        assert decision.action is CommitAction.NEW_TURN
        decision = await det.on_partial("okay stop that", _playing())
        assert decision is PartialDecision.BARGE_IN

    async def test_lexical_detector_inherits_the_filter(self) -> None:
        det = LexicalTurnDetector()
        det.ignore_backchannels = True
        decision = await det.on_committed("vale", _playing())
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "backchannel"

    @pytest.mark.parametrize("since", [0.0, 0.6, _BACKCHANNEL_GRACE_SECS])
    async def test_late_commit_inside_the_grace_window_is_ignored(self, since: float) -> None:
        det = self._detector()
        state = _state(assistant_active=False, audio_playing=False, seconds_since_assistant_active=since)
        decision = await det.on_committed("yeah", state)
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "backchannel"

    async def test_answer_after_the_grace_window_is_a_turn(self) -> None:
        det = self._detector()
        state = _state(
            assistant_active=False,
            audio_playing=False,
            seconds_since_assistant_active=_BACKCHANNEL_GRACE_SECS + 0.01,
        )
        decision = await det.on_committed("okay", state)
        assert decision.action is CommitAction.NEW_TURN

    async def test_acknowledgement_before_the_assistant_has_spoken_is_a_turn(self) -> None:
        det = self._detector()
        decision = await det.on_committed("okay", _state(seconds_since_assistant_active=None))
        assert decision.action is CommitAction.NEW_TURN

    async def test_playback_tail_without_assistant_active_still_filters(self) -> None:
        """audio_playing can outlive the generation flag by the client's buffer."""
        det = self._detector()
        state = _state(assistant_active=False, audio_playing=True, seconds_since_assistant_active=None)
        decision = await det.on_committed("claro", state)
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "backchannel"

    async def test_echo_still_wins_over_a_command(self) -> None:
        det = self._detector()
        state = _playing(assistant_text="If you need me to stop, say so.")
        decision = await det.on_partial("stop", state)
        assert decision is PartialDecision.IGNORE
        decision = await det.on_committed("stop", state)
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "echo"

    async def test_backchannel_does_not_merge_into_a_hold(self) -> None:
        det = ProviderTurnDetector(hold_unfinished_secs=1.2)
        det.ignore_backchannels = True
        decision = await det.on_committed(
            "vale",
            _playing(holding=True, active_user_text="es que"),
        )
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "backchannel"
        assert decision.text == "vale"


class TestHoldUnfinished:
    def _detector(self) -> ProviderTurnDetector:
        return ProviderTurnDetector(hold_unfinished_secs=1.2)

    @pytest.mark.parametrize(
        ("first", "next_text", "expected"),
        [
            ("Busca mi reser-", "Busca mi reserva.", "Busca mi reserva."),
            ("Busca mi reser-", "reserva de hoy.", "Busca mi reserva de hoy."),
            ("Canvia la reser—", "reserva de demà.", "Canvia la reserva de demà."),
            ("When is the appoint-", "appointment?", "When is the appointment?"),
            ("Find a book-", "-store nearby.", "Find a bookstore nearby."),
            ("Can I have a-", "apple, please?", "Can I have a- apple, please?"),
            ("Mira el tren. Quan—", "surt?", "Mira el tren. Quan— surt?"),
            ("Check the opening-", "Check the opening hours.", "Check the opening hours."),
        ],
    )
    async def test_explicit_cutoff_joins_the_next_commit_by_default(self, first, next_text, expected) -> None:
        detector = ProviderTurnDetector()
        held = await detector.on_committed(first, _state())
        assert held.action is CommitAction.HOLD
        assert held.hold_timeout_secs == LocalAudioTurnDetector.TEXT_INCOMPLETE_HOLD_TIMEOUT_SECS
        merged = await detector.on_committed(next_text, _state(holding=True, active_user_text=held.text))
        assert merged.action is CommitAction.NEW_TURN
        assert merged.text == expected

    async def test_short_continuation_after_cutoff_is_kept_until_next_word(self) -> None:
        detector = ProviderTurnDetector()
        held = await detector.on_committed("Could you check-", _state())
        more = await detector.on_committed("the", _state(holding=True, active_user_text=held.text))
        assert more.action is CommitAction.HOLD
        assert more.text == "Could you check- the"
        merged = await detector.on_committed("schedule?", _state(holding=True, active_user_text=more.text))
        assert merged.action is CommitAction.NEW_TURN
        assert merged.text == "Could you check- the schedule?"
        assert (await detector.on_committed("the", _state())).action is CommitAction.IGNORE

    async def test_cutoff_keeps_explicit_timeout_and_allows_interrupts(self) -> None:
        detector = ProviderTurnDetector(hold_unfinished_secs=2.5)
        decision = await detector.on_committed("Look up the sched-", _state())
        assert decision.action is CommitAction.HOLD and decision.hold_timeout_secs == 2.5
        for text, state in [("Look up the sched-", _playing()), ("Stop-", _state()), ("Check A-12.", _state())]:
            assert (await detector.on_committed(text, state)).action is CommitAction.NEW_TURN

    @pytest.mark.parametrize(
        "text",
        ["…es que", "es que", "Necesito, eh,", "because", "because.", "I need it because"],
    )
    async def test_open_phrases_are_held_for_the_configured_timeout(self, text: str) -> None:
        decision = await self._detector().on_committed(text, _state())
        assert decision.action is CommitAction.HOLD, text
        assert decision.reason == "unfinished", text
        assert decision.hold_timeout_secs == 1.2
        assert decision.text == text

    @pytest.mark.parametrize(
        ("held", "follow", "merged"),
        [
            ("…es que", "está al lado de la unidad", "…es que está al lado de la unidad"),
            ("Necesito, eh,", "el repuesto del fondo", "Necesito, eh, el repuesto del fondo"),
            ("because", "the pump is leaking", "because the pump is leaking"),
        ],
    )
    async def test_follow_up_is_merged_into_one_turn(self, held: str, follow: str, merged: str) -> None:
        det = self._detector()
        first = await det.on_committed(held, _state())
        assert first.action is CommitAction.HOLD
        second = await det.on_committed(follow, _state(holding=True, active_user_text=first.text))
        assert second.action is CommitAction.NEW_TURN
        assert second.reason == "unfinished_merge"
        assert second.text == merged

    async def test_a_still_open_follow_up_is_held_again(self) -> None:
        det = self._detector()
        first = await det.on_committed("I need it for", _state())
        assert first.action is CommitAction.HOLD
        second = await det.on_committed("the", _state(holding=True, active_user_text=first.text))
        assert second.action is CommitAction.HOLD
        assert second.reason == "unfinished_merge"
        assert second.text == "I need it for the"
        assert second.hold_timeout_secs == 1.2
        third = await det.on_committed("blue one", _state(holding=True, active_user_text=second.text))
        assert third.action is CommitAction.NEW_TURN
        assert third.text == "I need it for the blue one"

    async def test_a_filler_follow_up_stays_on_the_hold(self) -> None:
        """ "eh" alone is a hesitation. After an open phrase it is the rest of it."""
        det = self._detector()
        first = await det.on_committed("I was going to", _state())
        assert first.action is CommitAction.HOLD
        second = await det.on_committed("eh", _state(holding=True, active_user_text=first.text))
        assert second.action is CommitAction.HOLD
        assert second.text == "I was going to eh"
        ghost = await det.on_committed("I", _state(holding=True, active_user_text=first.text))
        assert ghost.action is CommitAction.IGNORE
        assert ghost.reason == "contentless"

    async def test_cumulative_transcript_is_not_doubled(self) -> None:
        det = self._detector()
        decision = await det.on_committed(
            "Necesito, eh, el repuesto",
            _state(holding=True, active_user_text="Necesito, eh,"),
        )
        assert decision.action is CommitAction.NEW_TURN
        assert decision.text == "Necesito, eh, el repuesto"

    async def test_commands_and_finished_phrases_are_not_held(self) -> None:
        det = self._detector()
        for text in ("para", "¡para!", "stop", "And?", "So?", "Thank you.", "Tell me a story", "Él.", "sí"):
            decision = await det.on_committed(text, _state())
            assert decision.action is CommitAction.NEW_TURN, text
            assert decision.reason == "provider", text

    @pytest.mark.parametrize("text", ["creo que sí", "Creo que sí.", "es él", "lo quiero a él"])
    async def test_accented_closers_are_finished_turns(self, text: str) -> None:
        decision = await self._detector().on_committed(text, _state())
        assert decision.action is CommitAction.NEW_TURN, text
        assert decision.reason == "provider", text

    @pytest.mark.parametrize(
        "text",
        [
            "Turn it on.",
            "Please turn the lights on.",
            "Count me in.",
            "Let me in.",
            "Plug it in.",
            "I need to log in.",
            "Hold on.",
            "Please hold on.",
            "Let's move on.",
            "Try it on.",
            "It's over.",
            "The game's over.",
            "Let me think it over.",
            "Start over.",
            "I'll stop by.",
            "Option A.",
            "Vitamin E.",
            "I'll take A.",
            "Fila Y.",
            "I think so.",
            "I'm afraid so.",
            "Okay then.",
            "See you then.",
            "I'd like that.",
            "Thanks for that.",
            "Something like that.",
        ],
    )
    async def test_function_words_used_as_content_words_are_finished(self, text: str) -> None:
        """A particle, a letter name, or "so" / "then" / "that" can end a finished sentence."""
        decision = await self._detector().on_committed(text, _state())
        assert decision.action is CommitAction.NEW_TURN, text
        assert decision.reason == "provider", text

    @pytest.mark.parametrize(
        "text",
        [
            "It depends on",
            "I'm interested in",
            "Can you turn on",
            "Let me check on",
            "I'll see you on",
            "My appointment is on",
            "Can I come in",
            "Can I do it over",
            "I'll pay it by",
            "Tell me about",
            "I want to",
            "I want a",
            "Okay. A",
            "Quiero pan y",
            "Voy a",
            "and so",
            "and then",
            "I think that",
            "The problem is that",
            "It's just that",
            "The thing is just that",
            "Let's talk about it over",
            "I'll think about it over",
            "I left my keys on",
            "Leave a message on",
            "Can you check the status in",
            "Please check the box in",
            "Turn left on",
        ],
    )
    async def test_the_same_words_still_hold_where_they_open_a_phrase(self, text: str) -> None:
        decision = await self._detector().on_committed(text, _state())
        assert decision.action is CommitAction.HOLD, text
        assert decision.reason == "unfinished", text

    async def test_unaccented_si_and_el_still_hold(self) -> None:
        for text in ("no sé si", "dame el"):
            decision = await self._detector().on_committed(text, _state())
            assert decision.action is CommitAction.HOLD, text
            assert decision.reason == "unfinished", text

    async def test_trailing_preposition_inside_a_phrase_is_held(self) -> None:
        decision = await self._detector().on_committed("lo necesito para", _state())
        assert decision.action is CommitAction.HOLD
        assert decision.reason == "unfinished"
        decision = await self._detector().on_committed("dame el", _state())
        assert decision.action is CommitAction.HOLD

    async def test_question_that_ends_on_a_conjunction_is_a_turn(self) -> None:
        decision = await self._detector().on_committed("And?", _state())
        assert decision.action is CommitAction.NEW_TURN

    async def test_open_phrase_during_playback_interrupts_instead_of_holding(self) -> None:
        """HOLD during TTS is deferred, which would swallow "sí, pero…"."""
        det = self._detector()
        det.ignore_backchannels = True
        for text in ("because", "sí, pero…", "lo necesito para", "stop"):
            decision = await det.on_committed(text, _playing())
            assert decision.action is CommitAction.NEW_TURN, text

    async def test_follow_up_over_playback_starts_the_merged_turn(self) -> None:
        det = self._detector()
        decision = await det.on_committed(
            "the pump is leaking",
            _playing(holding=True, active_user_text="because"),
        )
        assert decision.action is CommitAction.NEW_TURN
        assert decision.text == "because the pump is leaking"
        assert decision.reason == "unfinished_merge"

    async def test_interrupt_while_holding_does_not_keep_waiting(self) -> None:
        det = self._detector()
        decision = await det.on_committed("para", _state(holding=True, active_user_text="es que"))
        assert decision.action is CommitAction.NEW_TURN
        assert decision.text == "es que para"

    async def test_lone_function_word_is_still_dropped(self) -> None:
        decision = await self._detector().on_committed("the", _state())
        assert decision.action is CommitAction.IGNORE
        assert decision.reason == "contentless"

    async def test_heuristic_detector_does_not_grow_this_hold(self) -> None:
        det = HeuristicTurnDetector()
        decision = await det.on_committed("because", _state())
        assert decision.action is CommitAction.NEW_TURN

    @pytest.mark.parametrize("value", [0, -1, math.inf, math.nan, True, "1.2"])
    def test_rejects_a_bad_timeout(self, value: object) -> None:
        with pytest.raises(ValueError):
            ProviderTurnDetector(hold_unfinished_secs=value)  # type: ignore[arg-type]

    def test_clone_keeps_the_timeout_and_the_flag(self) -> None:
        det = ProviderTurnDetector(hold_unfinished_secs=1.2)
        det.ignore_backchannels = True
        cloned = det.clone()
        assert cloned is not det
        assert cloned.hold_unfinished_secs == 1.2
        assert cloned.ignore_backchannels is True
        cloned.hold_unfinished_secs = 2.0
        assert det.hold_unfinished_secs == 1.2


class TestVoiceConfigAndSession:
    def test_defaults_are_off(self) -> None:
        cfg = VoiceConfig()
        assert cfg.ignore_backchannels is False
        assert cfg.hold_unfinished_secs is None

    @pytest.mark.parametrize("value", [0, -0.5, math.inf])
    def test_config_rejects_a_bad_timeout(self, value: float) -> None:
        with pytest.raises(ValidationError):
            VoiceConfig(hold_unfinished_secs=value)

    def test_session_wires_both_knobs_onto_the_clone(self) -> None:
        original = ProviderTurnDetector()
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=MockSTT(script=[]),
            tts=MockTTS(),
            turn_detector=original,
            ignore_backchannels=True,
            hold_unfinished_secs=1.2,
        )
        assert session.turn_detector is not original
        assert session.turn_detector.ignore_backchannels is True
        assert session.turn_detector.hold_unfinished_secs == 1.2
        assert original.ignore_backchannels is False
        assert original.hold_unfinished_secs is None

    def test_local_session_clone_keeps_ignore_backchannels(self) -> None:
        original = LocalAudioTurnDetector()
        original.ignore_backchannels = True
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=MockSTT(script=[]),
            tts=MockTTS(),
            turn_detector=original,
        )
        assert session.turn_detector is not original
        assert session.turn_detector.ignore_backchannels is True
        assert original.ignore_backchannels is True

    def test_detector_timeout_survives_the_session_clone(self) -> None:
        original = ProviderTurnDetector(hold_unfinished_secs=1.2)
        original.ignore_backchannels = True
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=MockSTT(script=[]),
            tts=MockTTS(),
            turn_detector=original,
        )
        assert session.turn_detector.hold_unfinished_secs == 1.2
        assert session.turn_detector.ignore_backchannels is True

    def test_hold_requires_the_provider_detector(self) -> None:
        with pytest.raises(ValueError, match="provider"):
            VoiceSession(
                agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
                stt=MockSTT(script=[]),
                tts=MockTTS(),
                turn_detector="heuristic",
                hold_unfinished_secs=1.2,
            )


class TestBackchannelAnswersAQuestion:
    """After the assistant asks something, a committed "sí" is the answer, not a backchannel."""

    def _detector(self, cls=ProviderTurnDetector):
        det = cls()
        det.ignore_backchannels = True
        return det

    @pytest.mark.parametrize("text", ["Sí.", "Vale.", "Okay.", "Claro.", "Sí, claro."])
    async def test_commit_after_a_question_starts_a_turn(self, text: str) -> None:
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            during = await det.on_committed(text, _playing(assistant_asked=True))
            after = await det.on_committed(text, _state(seconds_since_assistant_active=0.4, assistant_asked=True))
            assert during.action is CommitAction.NEW_TURN, (det, text)
            assert after.action is CommitAction.NEW_TURN, (det, text)

    async def test_partial_after_a_question_still_does_not_cut_the_line(self) -> None:
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            assert await det.on_partial("sí", _playing(assistant_asked=True)) is PartialDecision.IGNORE

    async def test_without_a_question_it_is_still_a_backchannel(self) -> None:
        for det in (self._detector(), self._detector(HeuristicTurnDetector)):
            decision = await det.on_committed("Vale.", _playing(assistant_asked=False))
            assert decision.action is CommitAction.IGNORE

    @pytest.mark.parametrize(
        ("line", "asked"),
        [
            ("¿Le confirmo la cita?", True),
            ("Shall I book it? ", True),
            ('He said "ready?"', True),
            ("¿Confirmo？", True),
            ("Perfecto, ya está.", False),
            ("Is it 3? Yes, it is.", False),
            ("", False),
        ],
    )
    def test_ends_with_question(self, line: str, asked: bool) -> None:
        assert ends_with_question(line) is asked


class TestSessionAssistantAsked:
    def test_turn_state_reads_the_last_assistant_line(self) -> None:
        from timbal import Agent
        from timbal.core.test_model import TestModel
        from timbal.voice.session import TranscriptEntry

        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(script=[]), tts=MockTTS(), turn_detector="heuristic")
        assert session._turn_state().assistant_asked is False
        session._transcript.append(TranscriptEntry(role="assistant", text="¿Le confirmo la cita?"))
        assert session._turn_state().assistant_asked is True
        session._transcript.append(TranscriptEntry(role="user", text="Sí."))
        assert session._turn_state().assistant_asked is False

    def test_a_question_still_generating_or_playing_is_not_asked_yet(self) -> None:
        from timbal import Agent
        from timbal.core.test_model import TestModel
        from timbal.voice.session import TranscriptEntry

        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(script=[]), tts=MockTTS(), turn_detector="heuristic")
        session._transcript.append(TranscriptEntry(role="assistant", text="¿Le confirmo la cita?"))
        session._is_speaking = True  # the reply is still generating / going out
        assert session._turn_state().assistant_asked is False
        session._is_speaking = False
        assert session._turn_state().assistant_asked is True

    @staticmethod
    def _asked(question: str, *, ended_secs_ago: float, ignore_backchannels: bool) -> VoiceSession:
        """A session whose assistant said ``question`` and whose audio stopped playing ``ended_secs_ago``."""
        from timbal import Agent
        from timbal.core.test_model import TestModel
        from timbal.voice.session import TranscriptEntry

        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(
            agent=agent, stt=MockSTT(script=[]), tts=MockTTS(), ignore_backchannels=ignore_backchannels
        )
        session._transcript.append(TranscriptEntry(role="assistant", text=question))
        session._last_assistant_active_at = time.monotonic() - ended_secs_ago
        return session

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    @pytest.mark.parametrize("answer", ["Sí.", "Vale.", "Yes."])
    async def test_a_quick_yes_to_a_question_that_just_ended_is_a_turn(
        self, answer: str, ignore_backchannels: bool
    ) -> None:
        """People answer a yes/no question within a second. Dropped, they have to say it again."""
        session = self._asked(
            "Uno dos tres; zeta. ¿Es correcto?", ended_secs_ago=0.3, ignore_backchannels=ignore_backchannels
        )
        assert session._pure_ack_keeps_the_reply(answer) is False
        await session._handle_committed(answer)
        task = session._current_turn_task
        assert task is not None
        await task
        assert [entry.text for entry in session._transcript if entry.role == "user"] == [answer]

    @pytest.mark.parametrize("ignore_backchannels", [False, True])
    async def test_an_ack_after_a_statement_is_still_not_a_turn(self, ignore_backchannels: bool) -> None:
        session = self._asked("Ya está guardado.", ended_secs_ago=0.3, ignore_backchannels=ignore_backchannels)
        await session._handle_committed("Vale.")
        assert session._current_turn_task is None
        assert [entry.text for entry in session._transcript if entry.role == "user"] == []

    async def test_an_ack_over_a_question_still_playing_is_not_its_answer(self) -> None:
        session = self._asked("¿Es correcto?", ended_secs_ago=0.0, ignore_backchannels=True)
        session._is_speaking = True  # the caller has not heard the question yet
        assert session._pure_ack_keeps_the_reply("Sí.") is True
