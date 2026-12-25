"""Keypad digits and refused recordings in combination with the rest of a call (cascaded pipeline).

Each feature has its own file. These are the cases between them: a key while a person has the call, during a goodbye,
before the call is set up, and what the log quotes after a refusal.
"""

# ruff: noqa: ARG001, ARG002  (tool, driver and detector signatures are fixed by their callers)
from __future__ import annotations

import asyncio
import contextvars
from contextlib import aclosing

import pytest
from timbal import Tool
from timbal.state import get_run_context
from timbal.voice import (
    AudioInputConfig,
    ElevenLabsRealtimeSTT,
    EventTurnStarted,
    FillerConfig,
    TranscriptEvent,
    UserIdleConfig,
    current_voice_session,
    elevenlabs,
)
from timbal.voice.turn_detection import CommitAction, CommitDecision, PartialDecision, TurnDetector

from .test_listening import REQUEST, Call, _TimedWs, committed
from .test_refuse_recording import logged
from .test_session import DelayedMockSTT, SlowMockTTS
from .test_voice_events import _Model, _session, _texts, _tool_call, _until
from .test_voice_events import _run as _run_events


def says(text: str) -> TranscriptEvent:
    return TranscriptEvent(type="committed", text=text)


def press(session, keys: str) -> None:
    for key in keys:
        assert session.submit_dtmf(key)


async def _run(session, stt, drive):
    failed = []

    async def guarded(events):
        try:
            await drive(events)
        except BaseException as e:  # the helper waits for ever otherwise
            failed.append(e)
            await session.close()

    await _run_events(session, stt, guarded)
    if failed:
        raise failed[0]


async def test_a_key_leaves_the_agents_silent_turn_alone():
    began = asyncio.Event()

    async def last_turn():
        began.set()
        await asyncio.sleep(0.5)

    call = Call(last_turn=last_turn)

    async def drive():
        await call.hand_over()
        await _until(lambda: call.session._current_turn_task.done())
        call.person_audio.put_nowait(None)
        end = asyncio.create_task(call.session.finish_listening(ended_by="operator"))
        await asyncio.wait_for(began.wait(), 6)
        press(call.session, "1#")  # the caller is still on the line; spoken words here change nothing
        await end

    await call.run(drive)
    assert "file_call" in call.ran


async def test_a_key_after_a_handover_takes_its_place():
    call = Call()

    async def drive():
        await call.hand_over()
        await _until(lambda: call.session._current_turn_task.done())
        await call.person_stt.inject(committed("Type your booking number."))
        await _until(lambda: len(call.said) == 2)
        await asyncio.sleep(0.3)
        press(call.session, "4521#")
        await _until(lambda: len(call.said) == 3)
        await call.session.close()

    await call.run(drive)
    assert call.said[1:] == [("operator", "Type your booking number."), ("user", "Keypad: 4521#")]


async def test_no_silence_hangup_while_typing():
    idle = UserIdleConfig(max_count=0, hangup_after_secs=1.0)
    session, stt, _ = _session(_Model("Noted."), user_idle=idle)

    async def drive(events):
        for _ in range(12):
            await asyncio.sleep(0.2)
            session.submit_dtmf("5")
        assert not session.closed

    await _run(session, stt, drive)


async def test_no_silence_prompt_while_typing():
    session, stt, tts = _session(_Model("Noted."), user_idle=UserIdleConfig(timeout_secs=1.0, text="Are you there?"))

    async def drive(events):
        for key in "4539578763621486":
            press(session, key)
            await asyncio.sleep(0.1)
        await _until(lambda: "Noted." in _texts(events))

    await _run(session, stt, drive)
    assert tts.synthesized_texts == ["Noted."]


@pytest.mark.parametrize("how", ["end_call", "commit_hangup", "transfer_call"])
async def test_a_key_after_the_goodbye_keeps_the_call(how):
    dialed = []

    async def leave() -> str:
        call = current_voice_session()
        if how == "commit_hangup":
            await call.commit_hangup()
        elif how == "end_call":
            call.end_call()
        else:
            call.transfer_call("+34930000000")
        return "ok"

    model = _Model(_tool_call("leave"), "Bye!", "Noted.")
    session, stt, _ = _session(model, tools=[Tool(handler=leave)], hangup_grace_secs=1.0)

    async def dial(to):
        dialed.append(to)

    session.call_transferer = dial

    async def drive(events):
        await stt.inject(says("Goodbye."))
        await _until(lambda: session._hangup_open or session._end_call_task is not None)
        await asyncio.sleep(0.2)
        press(session, "1")  # no '#': the entry is over 1.5 s from now
        await asyncio.sleep(2.5)
        assert "Keypad: 1" in [e.text for e in session.transcript] and not session.closed and not dialed

    await _run(session, stt, drive)


async def test_a_notice_waits_for_the_typing():
    session, stt, _ = _session(_Model("Your report is ready.", "Noted."))

    async def drive(events):
        await session.notify("The report is ready.")
        for _ in range(8):
            press(session, "5")
            await asyncio.sleep(0.2)
        assert not any(isinstance(e, EventTurnStarted) for e in events)

    await _run(session, stt, drive)


async def test_a_key_while_the_call_connects_knows_who_is_calling():
    seen = []

    async def caller() -> str:
        seen.append((await get_run_context().get_session()).get("user_number"))
        return "ok"

    class Slow(DelayedMockSTT):
        async def connect(self, config):
            await asyncio.sleep(0.5)
            await super().connect(config)

    model = _Model(_tool_call("caller"), "First.", _tool_call("caller"), "Second.")
    session, _, _ = _session(model, tools=[Tool(handler=caller)], call_context={"user_number": "+34111"})
    session.stt = stt = Slow()

    async def drive(events):
        await asyncio.sleep(0.1)
        press(session, "1#")
        await _until(lambda: "First." in _texts(events))
        await _until(lambda: any(type(e).__name__ == "SessionStarted" for e in events))
        await stt.inject(says("And what is my number?"))
        await _until(lambda: "Second." in _texts(events))
        await session.close()

    async def no_audio():
        await asyncio.sleep(3600)
        yield b""

    events: list = []
    async with asyncio.timeout(8), aclosing(session.run(no_audio())) as stream:
        driver = asyncio.create_task(drive(events))
        async for event in stream:
            events.append(event)
        await driver
    assert seen == ["+34111", "+34111"]


async def test_keypad_entries_keep_their_order_across_startup():
    class Connecting(DelayedMockSTT):
        async def connect(self, config):
            await super().connect(config)
            press(session, "1#")
            await asyncio.sleep(0)  # first entry is waiting for the caller context
            press(session, "2#")  # second delivery is queued just as that context becomes ready

    session, _, _ = _session(_Model("One.", "Two."), call_context={"user_number": "+34111"})
    session.stt = stt = Connecting()

    async def drive(events):
        await _until(lambda: len([e for e in session.transcript if e.role == "user"]) == 2)

    await _run(session, stt, drive)
    assert [e.text for e in session.transcript if e.role == "user"] == ["Keypad: 1#", "Keypad: 2#"]


async def test_press_1_to_end_the_call():
    async def end_call() -> str:
        return "Ending." if await current_voice_session().commit_hangup() else "Do not hang up. Keep helping."

    model = _Model("Press 1 to end the call.", _tool_call("end_call"), "Sorry, I cannot.")
    session, stt, _ = _session(model, tools=[Tool(handler=end_call)])

    async def drive(events):
        await stt.inject(says("Thanks for that."))
        await _until(lambda: len(_texts(events)) == 1)
        press(session, "1#")
        await _until(lambda: session.closed, 3)

    await _run(session, stt, drive)


@pytest.mark.parametrize("hint", ["multi", "Multi", " auto "])
async def test_the_goodbye_to_a_caller_who_only_typed(hint):
    """No transcriber reports the language of keys: the goodbye is in the agent's."""

    async def end_call() -> str:
        return "ok" if await current_voice_session().commit_hangup() else "no"

    greeting = "Hola, soy la recepción. ¿En qué puedo ayudarle?"
    config = AudioInputConfig(language=hint)
    model = _Model(_tool_call("end_call"), "")
    session, stt, tts = _session(model, tools=[Tool(handler=end_call)], greeting=greeting, audio_input=config)

    async def drive(events):
        await _until(lambda: greeting in [e.text for e in session.transcript])
        press(session, "9#")
        await _until(lambda: session.closed, 4)

    await _run(session, stt, drive)
    assert tts.synthesized_texts[-1] == "Adiós."


async def test_two_entries_during_a_protected_tool_both_arrive():
    active, release = asyncio.Event(), asyncio.Event()

    async def lookup() -> str:
        active.set()
        await release.wait()
        return "ok"

    model = _Model(_tool_call("lookup"), "Done.", "Noted.")
    session, stt, _ = _session(model, tools=[Tool(handler=lookup, interruption_mode="disable_during_tool")])

    async def drive(events):
        await stt.inject(says("Check my order please."))
        await asyncio.wait_for(active.wait(), 5)
        press(session, "1#")
        await asyncio.sleep(0.05)
        press(session, "2#")
        await asyncio.sleep(0.05)
        release.set()
        await _until(lambda: "Noted." in _texts(events))

    await _run(session, stt, drive)
    assert model.calls[-1][-1].collect_text() == "Keypad: 1# Keypad: 2#"


async def test_a_spoken_correction_after_deferred_keys_prevents_hangup():
    active, release = asyncio.Event(), asyncio.Event()
    committed = []

    async def lookup() -> str:
        active.set()
        await release.wait()
        return "ok"

    async def end_call() -> str:
        committed.append(await current_voice_session().commit_hangup())
        return "Ending." if committed[-1] else "Keep helping."

    model = _Model(_tool_call("lookup"), "Done.", _tool_call("end_call", "c2"), "I'll stay.")
    tools = [Tool(handler=lookup, interruption_mode="disable_during_tool"), Tool(handler=end_call)]
    session, stt, _ = _session(model, tools=tools)

    async def drive(events):
        await stt.inject(says("Check my order please."))
        await asyncio.wait_for(active.wait(), 5)
        press(session, "1#")
        await _until(lambda: "Keypad:" in session._deferred_user_text)
        await stt.inject(says("No, wait, I need more help."))
        await _until(lambda: "more help" in session._deferred_user_text)
        release.set()
        await _until(lambda: committed)
        assert committed == [False] and not session.closed

    await _run(session, stt, drive)


async def test_an_entry_keeps_the_words_held_before_it():
    class Hold(TurnDetector):
        async def on_partial(self, text, state):
            return PartialDecision.IGNORE

        async def on_committed(self, text, state):
            return CommitDecision(action=CommitAction.HOLD, text=text, reason="audio_hold", hold_timeout_secs=2.0)

    model = _Model("Noted.")
    session, stt, _ = _session(model)
    session.turn_detector = Hold()

    async def drive(events):
        await stt.inject(says("The plate of the other car is"))
        await _until(lambda: session._caller.held_text is not None)
        press(session, "4521#")
        await _until(lambda: "Noted." in _texts(events))

    await _run(session, stt, drive)
    assert "other car" in model.calls[0][-1].collect_text()


async def test_refused_hangup_over_the_agent_is_not_quoted():
    tts = SlowMockTTS(delay=0.05, chunk=b"\1\0" * 800, num_chunks=60)
    session, stt, _ = _session(_Model("Your secret number is 4521."), tts=tts)

    async def drive(events):
        assert await session.refuse_recording()
        await stt.inject(says("What is my number?"))
        await _until(lambda: session._assistant_active and session.playback.played_bytes > 0)
        await asyncio.sleep(0.6)
        await session.close()  # as a transport does, on its own task

    with logged() as lines:
        await _run(session, stt, drive)
    assert [line for line in lines if "secret" in str(line)] == []


async def test_refused_the_person_is_not_quoted(monkeypatch):
    words = "My secret extension is 4521."
    socket = _TimedWs(
        [
            (0.0, {"message_type": "session_started", "session_id": "s"}),
            (0.05, {"message_type": "partial_transcript", "text": words, "turn_probability": 0.95}),
            (0.05, {"message_type": "committed_transcript", "text": words}),
        ]
    )

    async def connect(_uri, **_kw):
        return socket

    monkeypatch.setattr(elevenlabs, "ws_connect", connect)
    call = Call()
    call.session.person_stt_factory = lambda: ElevenLabsRealtimeSTT(api_key="k")

    async def drive():
        assert await call.session.refuse_recording()
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        # livekit_session._on_data: a room callback, on a task that is older than the session.
        contextvars.Context().run(call.session.listen, call._drain(call.person_audio))
        call.answered.set()
        await _until(lambda: len(call.said) == 2)
        await call.session.close()

    with logged() as lines:
        await call.run(drive)
    assert [line for line in lines if "secret" in str(line)] == []


async def test_refused_a_filler_is_not_quoted():
    async def lookup() -> str:
        await asyncio.sleep(0.6)
        return "ok"

    filler = FillerConfig(phrases=["One moment, I look for your secret 4521."], delay_secs=0.05)
    session, stt, _ = _session(_Model(_tool_call("lookup"), "Done."), tools=[Tool(handler=lookup)], filler=filler)

    async def drive(events):
        assert await session.refuse_recording()
        await stt.inject(says("Look at my order."))
        await _until(lambda: "Done." in _texts(events))

    with logged() as lines:
        await _run(session, stt, drive)
    assert [line for line in lines if "secret" in str(line)] == []


async def test_refused_a_typed_answer_over_the_agent_is_not_quoted():
    tts = SlowMockTTS(delay=0.05, chunk=b"\1\0" * 800, num_chunks=60)
    session, stt, _ = _session(_Model("Your secret number is 4521.", "ok"), tts=tts)

    async def drive(events):
        assert await session.refuse_recording()
        await stt.inject(says("What is my number?"))
        await _until(lambda: session.playback.played_bytes > 0 and session._assistant_active)
        await asyncio.sleep(0.6)
        await session.submit_user_text("my secret answer")
        await _until(lambda: "ok" in _texts(events))

    with logged() as lines:
        await _run(session, stt, drive)
    assert [line for line in lines if "secret" in str(line)] == []


async def test_no_call_has_the_keys_in_its_log():
    """They can be a card number or a PIN. On a call that is recorded the rest of a preview stays."""
    active, release = asyncio.Event(), asyncio.Event()

    async def lookup() -> str:
        active.set()
        await release.wait()
        return "ok"

    tool = Tool(handler=lookup, interruption_mode="disable_during_tool")
    session, stt, _ = _session(_Model(_tool_call("lookup"), "Done.", "Noted."), tools=[tool])

    async def drive(events):
        await stt.inject(says("Check my order please."))
        await asyncio.wait_for(active.wait(), 5)
        press(session, "4929#")
        await asyncio.sleep(0.05)
        release.set()
        await _until(lambda: "Noted." in _texts(events))

    with logged() as lines:
        await _run(session, stt, drive)
    previews = [str(value) for line in lines for key, value in line.items() if key.endswith("_preview")]
    assert any("Keypad: …" in text for text in previews) and not any("4929" in text for text in previews)
