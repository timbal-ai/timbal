"""Keypad digits (DTMF) the caller presses become one caller turn."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state import get_run_context
from timbal.voice import (
    DelegationResult,
    LiveSession,
    SessionStarted,
    TranscriptCommitted,
    VoiceSession,
)
from timbal.voice.config import VoiceConfig
from timbal.voice.dtmf import DEFAULT_DTMF_TIMEOUT_SECS, MAX_KEYPAD_DIGITS, KeypadBuffer

from .test_openai_live import CLOSED, FakeLiveTransport, _collect, _mic, _ReleasingTransport, delegation, user
from .test_session import DelayedMockSTT, MockSTT, MockTTS
from .test_voice_events import _tool_call


def _collector() -> tuple[list[str], KeypadBuffer]:
    got: list[str] = []

    async def on_entry(text: str) -> None:
        got.append(text)

    return got, KeypadBuffer(0.05, on_entry)


async def _settle() -> None:
    for _ in range(3):
        await asyncio.sleep(0)


class TestKeypadBuffer:
    async def test_a_pause_ends_the_entry(self) -> None:
        got, keys = _collector()
        assert keys.feed("1") and keys.feed("2")
        await asyncio.sleep(0.02)
        assert got == [] and keys.pending == "12"
        await asyncio.sleep(0.1)
        assert got == ["Keypad: 12"] and keys.pending == ""

    async def test_hash_ends_the_entry_at_once(self) -> None:
        got, keys = _collector()
        for key in "45#":
            keys.feed(key)
        await _settle()
        assert got == ["Keypad: 45#"]

    async def test_each_entry_is_its_own_turn(self) -> None:
        got, keys = _collector()
        for key in "1#2#":
            keys.feed(key)
        await _settle()
        assert got == ["Keypad: 1#", "Keypad: 2#"]

    async def test_only_keypad_keys_are_taken(self) -> None:
        _, keys = _collector()
        assert not keys.feed("x")
        assert not keys.feed("")
        assert not keys.feed("12")
        assert keys.feed("a") and keys.feed(" * ")
        assert keys.pending == "A*"

    async def test_a_long_entry_is_handed_on_without_waiting(self) -> None:
        got, keys = _collector()
        for _ in range(MAX_KEYPAD_DIGITS):
            keys.feed("7")
        await _settle()
        assert got == ["Keypad: " + "7" * MAX_KEYPAD_DIGITS]

    async def test_hanging_up_drops_unfinished_keys(self) -> None:
        got, keys = _collector()
        keys.feed("1")
        await keys.aclose()
        await asyncio.sleep(0.1)
        assert got == [] and not keys.feed("2")

    async def test_a_failing_receiver_does_not_raise(self) -> None:
        async def boom(_text: str) -> None:
            raise RuntimeError("down")

        keys = KeypadBuffer(0.05, boom)
        keys.feed("#")
        await _settle()  # logged, not raised


class TestConfig:
    def test_default_and_bounds(self) -> None:
        assert VoiceConfig().dtmf_timeout_secs == DEFAULT_DTMF_TIMEOUT_SECS
        assert VoiceConfig(dtmf_timeout_secs=None).dtmf_timeout_secs is None
        for bad in (0, -1, 11, float("inf")):
            with pytest.raises(ValidationError):
                VoiceConfig(dtmf_timeout_secs=bad)

    def test_the_server_setting_reaches_both_pipelines(self) -> None:
        from timbal.server.voice import build_voice_session

        agent = Agent(name="a", model=TestModel(responses=["ok"]))
        cascaded, _ = build_voice_session(agent, VoiceConfig(stt_provider="elevenlabs", dtmf_timeout_secs=3.0), {})
        assert cascaded.dtmf_timeout_secs == 3.0
        off, _ = build_voice_session(agent, VoiceConfig(stt_provider="elevenlabs", dtmf_timeout_secs=None), {})
        assert off.dtmf_timeout_secs is None
        live, meta = build_voice_session(agent, VoiceConfig(pipeline="live", dtmf_timeout_secs=2.0), {}, paced=True)
        assert meta["pipeline"] == "live" and live.dtmf_timeout_secs == 2.0

    @pytest.mark.parametrize(
        "config",
        [VoiceConfig(dtmf_timeout_secs=None), {"dtmf_timeout_secs": None}, lambda: {"dtmf_timeout_secs": None}],
    )
    def test_server_preserves_explicit_opt_out(self, config) -> None:
        from timbal.server.voice import merge_voice_config

        agent = Agent(name="a", model=TestModel(responses=["ok"]), voice_config=config)
        assert merge_voice_config(agent).dtmf_timeout_secs is None

    def test_a_caller_cannot_change_it(self) -> None:
        from timbal.server.voice import merge_client_voice_overrides

        merged = merge_client_voice_overrides(VoiceConfig(dtmf_timeout_secs=None), {"dtmf_timeout_secs": 1.0})
        assert merged.dtmf_timeout_secs is None


def _voice_session(**kwargs: object) -> VoiceSession:
    agent = Agent(name="test_voice", model=TestModel(responses=["ok"]), tools=[])
    return VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic", **kwargs)


class TestVoiceSession:
    async def test_keys_become_one_caller_turn(self) -> None:
        session = _voice_session(dtmf_timeout_secs=0.05)
        session.started_at = time.time()
        session.submit_user_text = AsyncMock(return_value=True)
        assert session.submit_dtmf("4") and session.submit_dtmf("5")
        await asyncio.sleep(0.1)
        session.submit_user_text.assert_awaited_once_with("Keypad: 45")

    async def test_not_before_the_call_starts_nor_when_turned_off(self) -> None:
        session = _voice_session(dtmf_timeout_secs=0.05)
        assert not session.submit_dtmf("1")
        off = _voice_session(dtmf_timeout_secs=None)
        off.started_at = time.time()
        assert not off.submit_dtmf("1")

    async def test_a_hang_up_drops_keys_still_being_collected(self) -> None:
        session = _voice_session(dtmf_timeout_secs=0.05)
        session.started_at = time.time()
        session.submit_user_text = AsyncMock(return_value=True)
        session.submit_dtmf("9")
        await session.close()
        await asyncio.sleep(0.1)
        session.submit_user_text.assert_not_awaited()
        assert not session.submit_dtmf("1")

    @pytest.mark.parametrize("digit", ["1", "#", None])
    async def test_stopping_the_event_stream_stops_keypad_input(self, digit: str | None) -> None:
        session = _voice_session(dtmf_timeout_secs=0.05)
        session.stt = DelayedMockSTT()
        session.submit_user_text = AsyncMock(return_value=True)
        stream = session.run(_mic())
        while not isinstance(await anext(stream), SessionStarted):
            pass
        if digit:
            assert session.submit_dtmf(digit)
        await stream.aclose()
        await asyncio.sleep(0.1)
        session.submit_user_text.assert_not_awaited()
        assert not session.submit_dtmf("2")


class TestLiveSession:
    @pytest.mark.parametrize("before_run", [True, False])
    async def test_keypad_first_turn_inherits_caller_data_from_the_session_task(self, before_run: bool) -> None:
        seen = []

        async def caller() -> str:
            """Look up the caller."""
            seen.append((await get_run_context().get_session()).get("user_number"))
            return "ok"

        agent = Agent(name="backend", model=TestModel(responses=[_tool_call("caller"), "Done."]), tools=[caller])
        t = FakeLiveTransport(["<wait:commentary>", CLOSED])
        s = LiveSession(t, agent, call_context={"user_number": "+34111"})
        started = asyncio.Event()

        async def drive() -> None:
            async for event in s.run(_mic()):
                if isinstance(event, SessionStarted):
                    started.set()

        if before_run:
            # SIP prepares the socket before publishing the track and starting run().
            await s.prepare()
            assert s.submit_dtmf("#")
            await _settle()
            assert not s.delegations
        task = asyncio.create_task(drive())
        if not before_run:
            await asyncio.wait_for(started.wait(), 5)
            assert s.submit_dtmf("#")
        await asyncio.wait_for(task, 5)
        assert seen == ["+34111"]

    async def test_hangup_before_run_drops_an_early_keypad_entry(self) -> None:
        backend = AsyncMock(return_value="Done.")
        s = LiveSession(FakeLiveTransport([CLOSED]), on_delegation=backend)
        await s.prepare()
        assert s.submit_dtmf("#")
        await _settle()
        await asyncio.wait_for(s.close(), 1)
        backend.assert_not_awaited()
        assert not s.delegations

    async def test_keypad_entries_keep_their_order_across_startup(self) -> None:
        t = FakeLiveTransport(["<hold>", CLOSED])
        prompts = []

        async def backend(_session, _did, prompt):
            prompts.append(prompt)
            if len(prompts) == 2:
                t.release()
            return "Done."

        s = LiveSession(t, on_delegation=backend)
        await s.prepare()
        for key in "1#":
            assert s.submit_dtmf(key)
        await _settle()
        # One entry is waiting and the next is queued when the call starts.
        for key in "2#":
            assert s.submit_dtmf(key)
        async with asyncio.timeout(5):
            async for _ in s.run(_mic()):
                pass
        assert prompts == [e.text for e in s.transcript] == ["Keypad: 1#", "Keypad: 2#"]

    async def test_keys_during_reconnect_reach_the_new_socket_before_the_answer(self) -> None:
        reconnecting, answered = asyncio.Event(), asyncio.Event()

        class Transport(FakeLiveTransport):
            async def reconnect(self, *, input=None):
                reconnecting.set()
                await answered.wait()
                return await super().reconnect(input=input)

            async def send(self, event):
                if not self.gen:
                    raise ConnectionError("disconnected")
                await super().send(event)

        async def backend(_session, _did, _prompt):
            answered.set()
            return "Done."

        t = Transport([], more_scripts=[["<wait:commentary>", CLOSED]])
        s = LiveSession(t, on_delegation=backend, reconnect_backoff_secs=(0.0,))
        task = asyncio.create_task(_collect(s))
        await asyncio.wait_for(reconnecting.wait(), 5)
        for key in "12#":
            assert s.submit_dtmf(key)
        await task
        assert t.reconnect_inputs == [[]]
        appends = ("session.thinking.append", "session.commentary.append")
        assert [e["content"] for e in t.sent if e["type"] in appends] == [
            "The caller typed on the phone keypad. Keypad: 12#",
            "Done.",
        ]

    async def test_the_backend_answers_the_keypad_entry(self) -> None:
        model = TestModel(responses=["Order 4521 ships today."])
        agent = Agent(name="backend", model=model)
        t = FakeLiveTransport(["<wait:commentary>", CLOSED])
        s = LiveSession(t, agent, dtmf_timeout_secs=0.05, delegation_settle_ms=0)

        async def drive() -> list:
            events = []
            async for ev in s.run(_mic()):
                events.append(ev)
                if isinstance(ev, SessionStarted):
                    for key in "4521#":
                        assert s.submit_dtmf(key)
            return events

        events = await asyncio.wait_for(drive(), 5)
        assert [e.delegation_id for e in events if isinstance(e, DelegationResult)] == ["keypad_1"]
        assert s.delegations["keypad_1"]["prompt"] == "Keypad: 4521#"
        quiet = [c["content"] for c in t.commands("session.thinking.append")]
        assert "The caller typed on the phone keypad. Keypad: 4521#" in quiet
        assert t.commands("session.commentary.append")[-1]["content"] == "Order 4521 ships today."
        # In the record as the caller's words, as on the cascaded pipeline, but not
        # as a caption: a late revision of an earlier sentence replaces the last
        # caller bubble, which must not be the keys.
        assert [(e.role, e.text) for e in s.transcript] == [("user", "Keypad: 4521#")]
        assert [e.text for e in events if isinstance(e, TranscriptCommitted)] == []

    @pytest.mark.parametrize("reconnecting", [False, True])
    async def test_the_entry_takes_its_place_in_the_transcript(self, monkeypatch, reconnecting: bool) -> None:
        from timbal.voice.events import TranscriptEntry

        s = LiveSession(FakeLiveTransport([CLOSED]), Agent(name="backend", model=TestModel(responses=["ok"])))
        monkeypatch.setattr(s, "_start_delegation", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(s, "context", AsyncMock())
        s._keypad_ready.release()
        # A caller row of this connection that began 2 s in.
        s._transcript_starts[:] = [(0, 2000)]
        s._transcript[:] = [TranscriptEntry(role="user", text="Hola")]
        # Pressed 0.5 s in, before that row began; or while a reconnect stopped the clock.
        s._generation_started_at = None if reconnecting else time.monotonic() - 0.5
        assert await s._submit_keypad("Keypad: 1#")
        order = [e.text for e in s.transcript]
        assert order == (["Hola", "Keypad: 1#"] if reconnecting else ["Keypad: 1#", "Hola"])


@pytest.mark.parametrize("entry", ["keypad", "app"])
class TestTheVoiceModelAsksByItself:
    """Told what the caller typed or tapped, GPT-Live sometimes delegates too, with nothing said (a real call,
    2026-12-25). The backend has the entry already: that request must not take the place of its answer."""

    @pytest.fixture(autouse=True)
    def _short_lag(self, monkeypatch) -> None:
        monkeypatch.setattr("timbal.voice.openai_live._CALLER_TRANSCRIPT_LAG_SECS", 0.3)

    async def _call(self, entry: str, script: list, backend) -> tuple[LiveSession, FakeLiveTransport, list]:
        """A call where the caller makes ``entry`` at the start. ``backend(session, gate, prompt)`` answers."""
        gate = asyncio.Event()
        t = _ReleasingTransport(script, gate)
        s = LiveSession(t, on_delegation=lambda s, _did, prompt: backend(s, gate, prompt), delegation_settle_ms=0)
        events = []
        async with asyncio.timeout(8):
            async for ev in s.run(_mic()):
                events.append(ev)
                if isinstance(ev, SessionStarted):
                    if entry == "keypad":
                        assert all(s.submit_dtmf(key) for key in "4521#")
                    else:
                        assert await s.submit_user_text("4521")
        return s, t, [e for e in events if isinstance(e, DelegationResult)]

    async def test_the_entry_is_answered_once_and_aloud(self, entry: str) -> None:
        prompts: list[str] = []

        async def backend(_session, gate: asyncio.Event, prompt: str) -> str:
            prompts.append(prompt)
            await gate.wait()
            return "Order 4521 ships today."

        script = ["<wait:append>", delegation("own", 9400), 0.05, "<release>", "<wait:commentary>", 0.6, CLOSED]
        _, t, results = await self._call(entry, script, backend)
        assert len(prompts) == 1 and "4521" in prompts[0]
        assert [(r.stale, r.spoken) for r in results] == [(False, True)]
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Order 4521 ships today."]
        # Its own request is not left open.
        assert [c["delegation_id"] for c in t.commands("session.thinking.append")] == [None, "own"]

    @pytest.mark.parametrize("words_first", [True, False])
    async def test_what_the_caller_says_is_still_asked(self, entry: str, words_first: bool) -> None:
        prompts: list[str] = []

        async def backend(_session, _gate: asyncio.Event, prompt: str) -> str:
            prompts.append(prompt)
            return "Done."

        said, asks = user("And where is my invoice?", 9000, 9900), delegation("asked", 9950)
        script = ["<wait:append>", *([said, asks] if words_first else [asks, 0.1, said]), 0.8, CLOSED]
        s, _, _ = await self._call(entry, script, backend)
        assert len(prompts) == 2 and "And where is my invoice?" in prompts[1]
        assert s.delegations["asked"]["spoken"]

    async def test_a_hangup_the_entry_asked_for_goes_on(self, entry: str) -> None:
        async def backend(session, gate: asyncio.Event, _prompt: str) -> str:
            session.end_call()
            await gate.wait()
            return "Goodbye."

        script = ["<wait:append>", delegation("own", 9400), 0.05, "<release>", 6.0]
        s, t, _ = await self._call(entry, script, backend)
        assert t.closed and "own" not in s.delegations


async def test_without_an_entry_an_empty_request_still_runs() -> None:
    prompts: list[str] = []

    async def backend(_session, _did, prompt: str) -> str:
        prompts.append(prompt)
        return "What do you need?"

    t = FakeLiveTransport([delegation("d", 1000), "<wait:commentary>", CLOSED])
    await _collect(LiveSession(t, on_delegation=backend, delegation_settle_ms=0))
    assert len(prompts) == 1 and "no transcript is available" in prompts[0]
