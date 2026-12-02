"""``keyterms_from_call``: the caller's own words join the transcriber's vocabulary. No live audio."""

from __future__ import annotations

import asyncio
import json

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import AudioInputConfig, VoiceConfig
from timbal.voice.call_terms import CallTerms, call_words
from timbal.voice.config import KEYTERMS_MAX
from timbal.voice.deepgram import DeepgramFluxSTT
from timbal.voice.providers import TranscriptEvent
from timbal.voice.session import VoiceSession

from .test_session import MockSTT, MockTTS, _collect_events


class _TermsSTT(MockSTT):
    """A transcriber that takes a new list on its open socket, like Flux."""

    def __init__(self, script: list[TranscriptEvent] | None = None) -> None:
        super().__init__(script)
        self.sent: list[list[str]] = []
        self.accept = True
        self.fail = False
        self.gate: asyncio.Event | None = None

    async def update_keyterms(self, keyterms: list[str]) -> bool:
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("socket write failed")
        if not self.accept:
            return False
        self.sent.append(list(keyterms))
        return True


def _session(stt: MockSTT, *, keyterms: list[str] | None = None, **kwargs) -> VoiceSession:
    return VoiceSession(
        agent=Agent(name="call_terms", model=TestModel(responses=["ok"]), tools=[]),
        stt=stt,
        tts=MockTTS(),
        audio_input=AudioInputConfig(keyterms=list(keyterms or [])),
        turn_detector="heuristic",
        **kwargs,
    )


async def _said(session: VoiceSession, text: str) -> None:
    """The caller's turn was taken. Wait for the list to go out."""
    session._learn_call_terms(text)
    if session._call_terms_task is not None:
        await session._call_terms_task


# -- the words ----------------------------------------------------------------


def test_words_are_whole_lower_case_and_not_the_commonest_ones() -> None:
    assert call_words("Bueno, nosotros somos una empresa de venta de bicis") == ["empresa", "venta", "bicis"]
    # Accents fold for the common-word check, and the word keeps its own.
    assert call_words("También quería una reunión") == ["reunión"]
    assert call_words("I would really like to talk about Composer") == ["talk", "composer"]
    # Said twice is one word. A code, a number and a short word are not words.
    assert call_words("Pedro arroba bicis Pedro punto com, NM1001, el 23") == ["pedro", "arroba", "bicis", "punto"]


def test_a_run_of_letters_too_long_to_be_a_word_is_left_out_whole() -> None:
    assert call_words("a" * 30) == []
    assert call_words("今日は良い天気ですねと彼は言いましたそして私たちは出かけました") == []


def test_the_agents_phrases_come_first_and_are_not_repeated() -> None:
    terms = CallTerms()
    terms.note("Vendemos bicis y también usamos Timbal")
    assert terms.merged(["Timbal", "Bicis"]) == ["Timbal", "Bicis", "vendemos", "usamos"]
    assert terms.merged([]) == ["vendemos", "bicis", "usamos", "timbal"]


def test_a_full_list_keeps_the_agents_phrases_and_the_latest_words() -> None:
    terms = CallTerms()
    terms.note("bicis girona")
    terms.note(" ".join(f"palabra{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(120)))
    base = [f"marca {i}" for i in range(40)]
    merged = terms.merged(base)
    assert len(merged) == KEYTERMS_MAX
    assert merged[:40] == base
    assert "bicis" not in merged
    assert merged[-1] == "palabraep"
    # Said again, an old word is a recent one.
    terms.note("bicis")
    assert terms.merged(base)[-1] == "bicis"
    # No room at all: the agent's own list goes as it is.
    full = [f"marca {i}" for i in range(KEYTERMS_MAX)]
    assert terms.merged(full) == full


# -- the session --------------------------------------------------------------


async def test_off_by_default_nothing_is_sent() -> None:
    stt = _TermsSTT(script=[TranscriptEvent(type="committed", text="Vendemos bicis en Girona")])
    session = _session(stt, keyterms=["Timbal"])
    await _collect_events(session)
    assert stt.sent == []
    assert session.audio_input.keyterms == ["Timbal"]


async def test_a_caller_turn_that_gets_a_reply_teaches_its_words() -> None:
    stt = _TermsSTT(script=[TranscriptEvent(type="committed", text="Vendemos bicis en Girona")])
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    events = await _collect_events(session)
    assert any(ev.type == "transcript_committed" for ev in events)
    assert stt.sent == [["Timbal", "vendemos", "bicis", "girona"]]
    assert session.audio_input.keyterms == ["Timbal", "vendemos", "bicis", "girona"]


async def test_words_add_up_over_the_call_and_a_turn_with_none_sends_nothing() -> None:
    stt = _TermsSTT()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    await _said(session, "Vendemos bicis")
    await _said(session, "Sí, vale.")
    await _said(session, "Pedro arroba bicis Pedro punto com")
    assert stt.sent == [
        ["Timbal", "vendemos", "bicis"],
        ["Timbal", "vendemos", "pedro", "arroba", "bicis", "punto"],
    ]


async def test_flux_gets_the_list_as_one_configure() -> None:
    class _Ws:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, raw: str) -> None:
            self.sent.append(raw)

    stt = DeepgramFluxSTT()
    stt._ws = _Ws()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    stt._input_config = session.audio_input
    await _said(session, "Vendemos bicis")
    assert json.loads(stt._ws.sent[-1]) == {"type": "Configure", "keyterms": ["Timbal", "vendemos", "bicis"]}
    # What a reconnect would send.
    assert stt._input_config.keyterms == ["Timbal", "vendemos", "bicis"]


async def test_a_provider_that_cannot_replace_terms_is_left_alone() -> None:
    session = _session(MockSTT(), keyterms=["Timbal"], keyterms_from_call=True)
    await _said(session, "Vendemos bicis")
    assert session.audio_input.keyterms == ["Timbal"]
    # Said once in the log, then not tried again.
    assert session._call_terms is None
    session._learn_call_terms("Más bicis")
    assert session._call_terms_task is None


async def test_a_list_that_did_not_go_out_goes_with_the_next_turn() -> None:
    stt = _TermsSTT()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    stt.accept = False  # no open socket
    await _said(session, "Vendemos bicis")
    assert session.audio_input.keyterms == ["Timbal"]
    stt.accept, stt.fail = True, True
    await _said(session, "en Girona")  # raises inside: the call goes on
    assert session.audio_input.keyterms == ["Timbal"]
    stt.fail = False
    await _said(session, "y Figueres")
    assert stt.sent == [["Timbal", "vendemos", "bicis", "girona", "figueres"]]


async def test_words_said_while_a_list_is_on_its_way_follow_it() -> None:
    stt = _TermsSTT()
    stt.gate = asyncio.Event()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    session._learn_call_terms("Vendemos bicis")
    first = session._call_terms_task
    await asyncio.sleep(0)
    session._learn_call_terms("en Girona")
    assert session._call_terms_task is first
    stt.gate.set()
    await first
    assert stt.sent[-1] == ["Timbal", "vendemos", "bicis", "girona"]
    assert session.audio_input.keyterms == stt.sent[-1]


async def test_set_keyterms_replaces_the_agents_phrases_and_keeps_the_calls_words() -> None:
    stt = _TermsSTT()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    await _said(session, "Vendemos bicis")
    await session.set_keyterms(["Norte Market"])
    assert stt.sent[-1] == ["Norte Market", "vendemos", "bicis"]
    await _said(session, "en Girona")
    assert stt.sent[-1] == ["Norte Market", "vendemos", "bicis", "girona"]
    await session.set_keyterms([])
    assert session.audio_input.keyterms == ["vendemos", "bicis", "girona"]
    # A list that leaves no room is still the application's to set.
    full = [f"marca {i}" for i in range(KEYTERMS_MAX)]
    await session.set_keyterms(full)
    assert stt.sent[-1] == full


async def test_closing_the_call_stops_a_list_on_its_way() -> None:
    stt = _TermsSTT()
    stt.gate = asyncio.Event()
    session = _session(stt, keyterms=["Timbal"], keyterms_from_call=True)
    session._learn_call_terms("Vendemos bicis")
    task = session._call_terms_task
    await asyncio.sleep(0)
    await session.close()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stt.sent == []


# -- the config ---------------------------------------------------------------


def test_the_option_is_the_agents_and_reaches_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    from timbal.server.voice import CLIENT_SETTABLE_VOICE_FIELDS, build_voice_session, merge_client_voice_overrides

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    assert VoiceConfig().keyterms_from_call is False
    assert "keyterms_from_call" not in CLIENT_SETTABLE_VOICE_FIELDS
    assert merge_client_voice_overrides(VoiceConfig(), {"keyterms_from_call": True}).keyterms_from_call is False

    agent = Agent(name="call_terms", model=TestModel(responses=["ok"]), tools=[])
    off, _ = build_voice_session(agent, VoiceConfig(keyterms=["Timbal"]), {"keyterms_from_call": True})
    assert off._call_terms is None
    on, _ = build_voice_session(agent, VoiceConfig(keyterms=["Timbal"], keyterms_from_call=True), {})
    assert on._call_terms is not None
    assert on.audio_input.keyterms == ["Timbal"]


@pytest.mark.parametrize("key", ["keyterm", "keyterms", "keywords", "hotwords"])
def test_vocabulary_in_stt_extra_would_be_replaced_so_it_is_refused(key: str) -> None:
    assert VoiceConfig(stt_extra={key: ["Acme"]}).keyterms_from_call is False
    with pytest.raises(ValueError, match="keyterms_from_call replaces"):
        VoiceConfig(keyterms_from_call=True, stt_extra={key: ["Acme"]})
