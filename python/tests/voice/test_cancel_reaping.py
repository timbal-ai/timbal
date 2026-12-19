"""A task waiting for another one (a reply's task unwinding, a TTS pump, a provider's reader) is still stopped when
it is cancelled meanwhile.

``VoiceSession.run()`` cancels its loops and waits for them: a loop that swallowed its own cancellation while it
waited went back to waiting on the provider, and the run never ended. ``Task.cancel()`` on a task waiting for another
passes the request on, so the waiter sees the other task's ``CancelledError`` and cannot tell it from its own by the
exception alone (:func:`timbal.voice._tasks.reap`).
"""

from __future__ import annotations

import asyncio
import types

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.types.content import TextContent
from timbal.types.message import Message
from timbal.voice import TranscriptEvent, VoiceSession
from timbal.voice._tasks import reap

from .test_speculative import ScriptedSTT, ScriptedTTS, _Drive, _until
from .test_speculative_settling import _opens, _unwinding_session

DEADLINE = 5.0


class _Unwinds:
    """A task that, cancelled, sets ``cancelled`` and ends only once ``unwound`` is set, or once cancelled again."""

    def __init__(self) -> None:
        self.started, self.cancelled, self.unwound = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            self.started.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.unwound.wait()
            raise


async def _cancel_once(task: asyncio.Task, reached: asyncio.Event) -> asyncio.Task:
    """Cancels ``task`` once ``reached`` is set (it waits for another task by then) and returns it once ended."""
    try:
        await asyncio.wait_for(reached.wait(), DEADLINE)
        task.cancel()
        await asyncio.wait({task}, timeout=DEADLINE)
        assert task.done(), "still running after its cancellation"
        return task
    finally:
        task.cancel()


def _stt_loop() -> asyncio.Task:
    (loop,) = [
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__qualname__", "") == "VoiceSession._process_stt_events"
    ]
    return loop


def _bare_session() -> VoiceSession:
    return VoiceSession(
        agent=Agent(name="reaping_voice", model=TestModel(responses=["ok"])), stt=ScriptedSTT(), tts=ScriptedTTS()
    )


class TestReap:
    async def test_cancellation_requested_before_the_wait_is_delivered(self) -> None:
        child = asyncio.create_task(asyncio.Event().wait())

        async def caller() -> None:
            asyncio.current_task().cancel()
            await reap(child)

        waiter = asyncio.create_task(caller())
        await asyncio.wait({waiter}, timeout=DEADLINE)
        assert waiter.cancelled()
        assert child.cancelled()

    async def test_the_cancellation_of_the_task_waited_for_ends_there(self) -> None:
        other = _Unwinds()
        await asyncio.wait_for(other.started.wait(), DEADLINE)
        other.task.cancel()
        other.unwound.set()
        assert await asyncio.wait_for(reap(other.task), DEADLINE) is None

    async def test_a_cancellation_of_the_waiter_meanwhile_goes_on(self) -> None:
        other = _Unwinds()
        await asyncio.wait_for(other.started.wait(), DEADLINE)
        other.task.cancel()
        waiter = await _cancel_once(asyncio.create_task(reap(other.task)), other.cancelled)
        assert waiter.cancelled()

    @pytest.mark.parametrize("clear_request", [False, True])
    async def test_waiter_stays_cancelled_when_a_worker_absorbs_cancellation(self, clear_request: bool) -> None:
        started, unwinding, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def absorbs() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if clear_request:
                    asyncio.current_task().uncancel()
                unwinding.set()
                await finish.wait()
                return "absorbed"
            return "done"

        child = asyncio.create_task(absorbs())
        waiter = asyncio.create_task(reap(child))
        try:
            await asyncio.wait_for(started.wait(), DEADLINE)
            waiter.cancel()
            await asyncio.wait_for(unwinding.wait(), DEADLINE)
            assert not waiter.done(), "the waiter must drain the worker before exiting"
        finally:
            finish.set()
            await asyncio.wait_for(asyncio.gather(child, waiter, return_exceptions=True), DEADLINE)
        assert child.result() == "absorbed"
        assert waiter.cancelled()

    async def test_a_cancelled_task_tearing_down_still_waits_its_tasks_out(self) -> None:
        # The cancellation was pending before the wait: the rest of the teardown runs.
        other, steps, waiting = _Unwinds(), [], asyncio.Event()

        async def tears_down() -> None:
            try:
                waiting.set()
                await asyncio.Event().wait()
            finally:
                other.task.cancel()
                other.unwound.set()
                await reap(other.task)
                steps.append("after")

        task = await _cancel_once(asyncio.create_task(tears_down()), waiting)
        assert task.cancelled()
        assert steps == ["after"]

    async def test_its_errors_go_on(self) -> None:
        async def fails() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            await reap(asyncio.create_task(fails()))

    async def test_timeout_still_expires_while_a_child_unwinds(self) -> None:
        other = _Unwinds()
        await asyncio.wait_for(other.started.wait(), DEADLINE)
        other.task.cancel()
        await asyncio.wait_for(other.cancelled.wait(), DEADLINE)
        current = asyncio.current_task()
        before = current.cancelling()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0):
                await reap(other.task)
        assert other.task.cancelled()
        assert current.cancelling() == before

    async def test_task_group_failure_stops_a_sibling_waiting_on_a_child(self) -> None:
        other = _Unwinds()

        async def fail() -> None:
            await asyncio.wait_for(other.cancelled.wait(), DEADLINE)
            raise RuntimeError("sibling failed")

        await asyncio.wait_for(other.started.wait(), DEADLINE)
        other.task.cancel()
        with pytest.raises(ExceptionGroup) as raised:
            async with asyncio.TaskGroup() as group:
                waiter = group.create_task(reap(other.task))
                group.create_task(fail())
        assert [str(error) for error in raised.value.exceptions] == ["sibling failed"]
        assert waiter.cancelled()
        assert other.task.cancelled()


class TestTheSTTLoopStoppedWhileItWaits:
    """The STT loop, cancelled while it waits for a task it stopped, ends: ``run()`` waits for it."""

    async def test_on_a_discarded_reply_unwinding(self) -> None:
        session, stt, model = _unwinding_session(["Booked."], at=0)
        async with _Drive(session, stt), _opens(model):
            try:
                await stt.inject(TranscriptEvent(type="eager", text="book a table"))
                await _until(lambda: model.calls == 1)
                # Flux heard the caller go on: the loop discards the reply and waits for its task.
                await stt.inject(TranscriptEvent(type="resumed", text=""))
                loop = await _cancel_once(_stt_loop(), model.cancelled)
                assert loop.done()
            finally:
                await asyncio.wait_for(session.close(), DEADLINE)

    async def test_on_the_interrupted_turn_unwinding(self) -> None:
        session, stt, model = _unwinding_session(["Hello.", "Tomorrow at nine."], at=0)
        async with _Drive(session, stt), _opens(model):
            try:
                await stt.inject(TranscriptEvent(type="committed", text="hello there"))
                await _until(lambda: model.calls == 1)
                # The caller's next words cut the turn: the loop interrupts it and waits for its task.
                await stt.inject(TranscriptEvent(type="committed", text="actually make it tomorrow at nine"))
                loop = await _cancel_once(_stt_loop(), model.cancelled)
                assert loop.done()
            finally:
                await asyncio.wait_for(session.close(), DEADLINE)

    async def test_on_the_last_turn_once_the_stream_ended(self) -> None:
        ended = asyncio.Event()

        class _EndsSTT(ScriptedSTT):
            async def events(self):
                async for event in super().events():
                    yield event
                # The loop runs on to its wait for the last turn before the test's next step.
                ended.set()

        model_session, _stt, model = _unwinding_session(["Hello."], at=0)
        stt = _EndsSTT()
        session = VoiceSession(agent=model_session.agent, stt=stt, tts=ScriptedTTS(), turn_detector="heuristic")
        async with _Drive(session, stt), _opens(model):
            try:
                await stt.inject(TranscriptEvent(type="committed", text="hello there"))
                await _until(lambda: model.calls == 1)
                await stt.finish()
                await asyncio.wait_for(ended.wait(), DEADLINE)
                loop = _stt_loop()
                loop.cancel()
                # The cancellation reaches the turn, which unwinds; the loop ends with it, not on to close().
                await asyncio.wait_for(model.cancelled.wait(), DEADLINE)
                model.unwound.set()
                await asyncio.wait({loop}, timeout=DEADLINE)
                assert loop.cancelled()
            finally:
                await asyncio.wait_for(session.close(), DEADLINE)


class TestASessionTaskStoppedWhileItWaits:
    """Each place the session waits for a task it stopped, or a trace save, ends when the waiter is cancelled."""

    async def test_aborting_the_tts_stream_on_its_pump(self) -> None:
        session = _bare_session()
        pump = _Unwinds()
        session._speech.pump = pump.task
        task = await _cancel_once(asyncio.create_task(session._speech.abort_stream()), pump.cancelled)
        assert task.cancelled()

    async def test_the_turn_behind_a_greeting(self) -> None:
        session = _bare_session()
        turn = _Unwinds()
        session._current_turn_task = turn.task
        task = await _cancel_once(asyncio.create_task(session._interrupt_turn_behind_greeting()), turn.cancelled)
        assert task.cancelled()

    async def test_the_idle_prompt_stopped_with_its_watch(self) -> None:
        session, speaking = _bare_session(), asyncio.Event()

        async def speak(*_args, **_kwargs) -> None:
            speaking.set()
            await asyncio.Event().wait()

        session._speak = speak
        task = await _cancel_once(asyncio.create_task(session._speak_idle_prompt("¿Sigue ahí?")), speaking)
        assert task.cancelled()
        assert not session._idle_prompt_speaking

    async def test_an_idle_watch_cancelled_before_the_prompt_does_not_continue(self) -> None:
        session = _bare_session()

        async def idle_watch() -> None:
            asyncio.current_task().cancel()
            await session._speak_idle_prompt("¿Sigue ahí?")

        task = asyncio.create_task(idle_watch())
        await asyncio.wait({task}, timeout=DEADLINE)
        assert task.cancelled()
        assert not session._idle_prompt_speaking

    async def test_the_idle_prompt_barged_in_on_ends_quietly(self) -> None:
        # Guard: ``interrupt()`` cancelling the prompt's speech is not the watch's own cancellation.
        session, speaking = _bare_session(), asyncio.Event()

        async def speak(*_args, **_kwargs) -> None:
            speaking.set()
            await asyncio.Event().wait()

        session._speak = speak
        task = asyncio.create_task(session._speak_idle_prompt("¿Sigue ahí?"))
        await asyncio.wait_for(speaking.wait(), DEADLINE)
        session._speech.tail.cancel()
        assert await asyncio.wait_for(task, DEADLINE) is None

    @pytest.mark.parametrize("save", ["interrupted_reply", "resumed_tail", "unheard_tail", "continued_turn"])
    async def test_a_trace_save(self, save: str) -> None:
        session, saving, saved = _bare_session(), asyncio.Event(), asyncio.Event()

        async def save_turn_trace(*_args, **_kwargs) -> None:
            saving.set()
            await saved.wait()

        session._save_turn_trace = save_turn_trace
        if save == "interrupted_reply":
            session._is_speaking = True
            session._turn_finalized_ok = True
            session._last_run_context = object()
            session._apply_interruption_truncation = lambda **_kwargs: True
            start = session.interrupt()
        elif save == "resumed_tail":
            session._is_speaking = True
            session._resumed_tail = object()
            session._truncate_resumed_tail = lambda: object()
            start = session.interrupt()
        elif save == "unheard_tail":

            async def speak(*_args, **_kwargs) -> None:
                return None

            session._speak = speak
            session._write_heard_reply = lambda *_args: object()
            start = session._resume_unheard_tail("the rest of it")
        else:
            fragment = Message(role="user", content=[TextContent(text="and for four")])
            root = types.SimpleNamespace(memory=[fragment])
            session._last_run_context = types.SimpleNamespace(root_span=lambda: root)
            start = session._align_continue_memory(fragment_user_text="and for four")
        try:
            task = await _cancel_once(asyncio.create_task(start), saving)
            assert task.cancelled()
        finally:
            saved.set()


class TestTheRunEnds:
    @pytest.mark.parametrize("target", ["turn", "pump"])
    async def test_cancel_during_cleanup_still_closes_providers_and_recording(self, target: str) -> None:
        session, other = _bare_session(), _Unwinds()
        if target == "turn":
            session._current_turn_task = other.task
        else:
            session._speech.pump = other.task
        closed = []

        async def close_stt() -> None:
            closed.append("stt")

        async def close_tts() -> None:
            closed.append("tts")

        async def finalize_recording() -> None:
            closed.append("recording")

        session.stt.close = close_stt
        session.tts.close = close_tts
        session._finalize_recording = finalize_recording
        cleanup = await _cancel_once(asyncio.create_task(session._cleanup()), other.cancelled)
        assert cleanup.cancelled()
        assert closed == ["stt", "tts", "recording"]

    async def test_after_a_close_cancelled_while_it_interrupts_the_turn(self) -> None:
        # The close stops at the cancellation, and the run still gets the sentinel that ends it.
        session, stt, model = _unwinding_session(["Hello."], at=0)
        drive = _Drive(session, stt)
        async with _opens(model):
            await drive.__aenter__()
            await stt.inject(TranscriptEvent(type="committed", text="hello there"))
            await _until(lambda: model.calls == 1)
            closing = await _cancel_once(asyncio.create_task(session.close()), model.cancelled)
            assert closing.cancelled()
            await asyncio.wait_for(drive._task, DEADLINE)

    async def test_with_the_providers_closed_when_its_consumer_is_cancelled_mid_turn(self) -> None:
        # Guard: the consumer's cancellation was pending before the teardown waited for the turn, so the
        # teardown goes on and closes the STT and the TTS.
        closed: list[str] = []

        class _STT(ScriptedSTT):
            async def close(self) -> None:
                closed.append("stt")

        class _TTS(ScriptedTTS):
            async def close(self) -> None:
                closed.append("tts")

        model_session, _stt, model = _unwinding_session(["Hello."], at=0)
        stt = _STT()
        session = VoiceSession(agent=model_session.agent, stt=stt, tts=_TTS(), turn_detector="heuristic")
        drive = _Drive(session, stt)
        async with _opens(model):
            await drive.__aenter__()
            await stt.inject(TranscriptEvent(type="committed", text="hello there"))
            await _until(lambda: model.calls == 1)
            drive._task.cancel()
            await asyncio.wait_for(model.cancelled.wait(), DEADLINE)
            model.unwound.set()
            await asyncio.wait({drive._task}, timeout=DEADLINE)
            assert drive._task.cancelled()
        assert closed == ["stt", "tts"]


class _WS:
    def __init__(self) -> None:
        self.sent, self.closed = asyncio.Event(), asyncio.Event()

    async def send(self, _data) -> None:
        self.sent.set()

    async def close(self) -> None:
        self.closed.set()


def _plant(obj, attribute: str) -> asyncio.Event:
    """A task the teardown cancels, then waits for while it unwinds: cancelled again, it ends."""
    other = _Unwinds()
    setattr(obj, attribute, other.task)
    return other.cancelled


def _plant_running(obj, attribute: str) -> None:
    """A task the teardown waits for without cancelling it: cancelled, it ends."""
    setattr(obj, attribute, asyncio.create_task(asyncio.Event().wait()))


def _deepgram_flux(_monkeypatch):
    from timbal.voice.deepgram import DeepgramFluxSTT

    stt = DeepgramFluxSTT(api_key="k")
    return stt.close, _plant(stt, "_flusher")


def _deepgram_flux_receiver(_monkeypatch):
    from timbal.voice.deepgram import DeepgramFluxSTT

    stt = DeepgramFluxSTT(api_key="k")
    stt._ws = ws = _WS()
    _plant_running(stt, "_receiver")
    return stt.close, ws.closed


def _deepgram_nova(_monkeypatch):
    from timbal.voice.deepgram import DeepgramNovaSTT

    stt = DeepgramNovaSTT(api_key="k")
    _plant_running(stt, "_flusher")
    return stt.close, _plant(stt, "_keepalive")


def _elevenlabs_stt(_monkeypatch):
    from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

    stt = ElevenLabsRealtimeSTT(api_key="k")
    return stt.close, _plant(stt, "_flusher")


def _elevenlabs_stt_receiver(_monkeypatch):
    from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

    stt = ElevenLabsRealtimeSTT(api_key="k")
    stt._ws = ws = _WS()
    _plant_running(stt, "_receiver")
    return stt.close, ws.closed


def _elevenlabs_tts_preconnect(_monkeypatch):
    from timbal.voice.elevenlabs import ElevenLabsStreamTTS

    tts = ElevenLabsStreamTTS(api_key="k")
    _plant_running(tts, "_keepalive_task")
    _plant_running(tts, "_reader_task")
    return tts.close, _plant(tts, "_preconnect_task")


def _elevenlabs_tts_keepalive(_monkeypatch):
    from timbal.voice.elevenlabs import ElevenLabsStreamTTS

    tts = ElevenLabsStreamTTS(api_key="k")
    _plant_running(tts, "_reader_task")
    return tts.close, _plant(tts, "_keepalive_task")


def _elevenlabs_tts_reader(_monkeypatch):
    from timbal.voice.elevenlabs import ElevenLabsStreamTTS

    tts = ElevenLabsStreamTTS(api_key="k")
    return tts.close, _plant(tts, "_reader_task")


def _openai_stt(_monkeypatch):
    from timbal.voice.openai import OpenAIRealtimeSTT

    stt = OpenAIRealtimeSTT(api_key="k")
    return stt.close, _plant(stt, "_receiver")


def _munsit_stt(_monkeypatch):
    from timbal.voice.munsit import MunsitStreamSTT

    stt = MunsitStreamSTT(api_key="k")
    _plant_running(stt, "_keepalive")
    return stt.close, _plant(stt, "_flusher")


def _munsit_stt_drain(_monkeypatch):
    from timbal.voice.munsit import MunsitStreamSTT

    stt = MunsitStreamSTT(api_key="k")
    stt._ws = ws = _WS()
    _plant_running(stt, "_receiver")
    return stt.close, ws.sent


def _munsit_stt_receiver(monkeypatch):
    import timbal.voice.munsit as munsit

    monkeypatch.setattr(munsit, "_STT_CLOSE_DRAIN_TIMEOUT", 0.01)
    stt = munsit.MunsitStreamSTT(api_key="k")
    stt._ws = _WS()
    return stt.close, _plant(stt, "_receiver")


def _deepgram_tts_stream(_monkeypatch):
    from timbal.voice.deepgram_tts import DeepgramStreamTTS, _DeepgramTTSStream

    stream = _DeepgramTTSStream(DeepgramStreamTTS(api_key="k"), "wss://example.invalid", "k")
    stream._tts._streams.add(stream)
    return stream._cleanup, _plant(stream, "_reader")


def _livekit_source(_monkeypatch):
    from timbal.voice.livekit import LkPacedSource

    source = LkPacedSource(16_000, source=object())
    return source.aclose, _plant(source, "_task")


ADAPTERS = {
    "deepgram_flux_flusher": _deepgram_flux,
    "deepgram_flux_receiver": _deepgram_flux_receiver,
    "deepgram_nova_keepalive": _deepgram_nova,
    "elevenlabs_stt_flusher": _elevenlabs_stt,
    "elevenlabs_stt_receiver": _elevenlabs_stt_receiver,
    "elevenlabs_tts_preconnect": _elevenlabs_tts_preconnect,
    "elevenlabs_tts_keepalive": _elevenlabs_tts_keepalive,
    "elevenlabs_tts_reader": _elevenlabs_tts_reader,
    "openai_stt_receiver": _openai_stt,
    "munsit_stt_flusher": _munsit_stt,
    "munsit_stt_drain": _munsit_stt_drain,
    "munsit_stt_receiver": _munsit_stt_receiver,
    "deepgram_tts_reader": _deepgram_tts_stream,
    "livekit_pusher": _livekit_source,
}


class TestAProviderClosedWhileItWaits:
    """A provider's teardown, cancelled while it waits for one of its tasks, is cancelled: the session's own
    teardown (or a barge-in aborting a TTS stream) waits for it."""

    @pytest.mark.parametrize("case", list(ADAPTERS))
    async def test_its_close(self, case: str, monkeypatch) -> None:
        close, reached = ADAPTERS[case](monkeypatch)
        provider = close.__self__
        ws = None
        if hasattr(provider, "_ws"):
            provider._ws = ws = provider._ws or _WS()
        children = {name: task for name, task in vars(provider).items() if isinstance(task, asyncio.Task)}
        try:
            task = await _cancel_once(asyncio.create_task(close()), reached)
            assert task.cancelled()
            if ws is not None:
                assert ws.closed.is_set()
                assert provider._ws is None
            for name, child in children.items():
                assert child.done(), name
                assert getattr(provider, name) is None, name
            if case == "deepgram_tts_reader":
                assert provider not in provider._tts._streams
        finally:
            for child in children.values():
                child.cancel()
            await asyncio.gather(*children.values(), return_exceptions=True)

    async def test_cancellation_requested_before_openai_close_still_closes_the_socket(self) -> None:
        from timbal.voice.openai import OpenAIRealtimeSTT

        stt = OpenAIRealtimeSTT(api_key="k")
        stt._ws = ws = _WS()
        _plant_running(stt, "_receiver")
        receiver = stt._receiver

        async def caller() -> None:
            asyncio.current_task().cancel()
            await stt.close()

        task = asyncio.create_task(caller())
        await asyncio.wait({task}, timeout=DEADLINE)
        assert task.cancelled()
        assert receiver.done() and ws.closed.is_set()

    async def test_a_deepgram_feed_cancelled_in_an_aborted_handshake(self, monkeypatch) -> None:
        import timbal.voice.deepgram_tts as deepgram_tts

        connecting = asyncio.Event()

        async def ws_connect(*_args, **_kwargs):
            connecting.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(deepgram_tts, "ws_connect", ws_connect)
        stream = deepgram_tts._DeepgramTTSStream(deepgram_tts.DeepgramStreamTTS(api_key="k"), "wss://x", "k")
        feed = asyncio.create_task(stream.feed("Hola."))
        await asyncio.wait_for(connecting.wait(), DEADLINE)
        stream._aborted = True
        task = await _cancel_once(feed, connecting)
        assert task.cancelled()

    async def test_a_deepgram_handshake_cut_by_abort_ends_the_feed_quietly(self, monkeypatch) -> None:
        # Guard: abort() cancelling the handshake is not the feeding task's own cancellation.
        import timbal.voice.deepgram_tts as deepgram_tts

        connecting = asyncio.Event()

        async def ws_connect(*_args, **_kwargs):
            connecting.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(deepgram_tts, "ws_connect", ws_connect)
        stream = deepgram_tts._DeepgramTTSStream(deepgram_tts.DeepgramStreamTTS(api_key="k"), "wss://x", "k")
        feed = asyncio.create_task(stream.feed("Hola."))
        await asyncio.wait_for(connecting.wait(), DEADLINE)
        stream._aborted = True
        stream._opening.cancel()
        assert await asyncio.wait_for(feed, DEADLINE) is None

    async def test_a_fish_audio_stream_closed_while_its_reader_unwinds(self) -> None:
        from timbal.voice.fish_audio import FishAudioStreamTTS, _FishAudioTTSStream

        stream = _FishAudioTTSStream(FishAudioStreamTTS(api_key="k"))
        stream._ws = ws = _WS()
        reached = _plant(stream, "_reader_task")
        stream._queue.put_nowait({"audio": b"\x00\x01"})
        audio = stream.audio()
        assert await asyncio.wait_for(audio.__anext__(), DEADLINE) == b"\x00\x01"
        task = await _cancel_once(asyncio.create_task(audio.aclose()), reached)
        assert task.cancelled()
        assert ws.closed.is_set()
        assert stream._ws is stream._reader_task is None


class TestAShapedStreamClosedWhileItsReadUnwinds:
    """A pacing filter closed while its next read from the provider unwinds: the closer, cancelled, is."""

    @staticmethod
    def _source(first: bytes):
        """Yields ``first``, then stalls; its read, cancelled, unwinds like :class:`_Unwinds`."""
        stalled = asyncio.Event()
        unwinding = types.SimpleNamespace(cancelled=asyncio.Event(), unwound=asyncio.Event(), closed=False)

        async def source():
            yield first
            stalled.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                unwinding.cancelled.set()
                await unwinding.unwound.wait()
                raise

        class Reader:
            def __init__(self) -> None:
                self.stream = source()

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await anext(self.stream)

            async def aclose(self) -> None:
                await self.stream.aclose()
                unwinding.closed = True

        return Reader(), stalled, unwinding

    async def _closed_while_reading(self, shaped, stalled: asyncio.Event, unwinding) -> None:
        try:
            # The first chunk yielded once the source stalled comes with its next read in flight.
            async def stalled_chunk() -> None:
                async for _chunk in shaped:
                    if stalled.is_set():
                        return

            await asyncio.wait_for(stalled_chunk(), DEADLINE)
            task = await _cancel_once(asyncio.create_task(shaped.aclose()), unwinding.cancelled)
            assert task.cancelled()
            assert unwinding.closed
        finally:
            unwinding.unwound.set()

    async def test_the_pause_shaper(self) -> None:
        import numpy as np
        from timbal.voice.rhythm import shape_pauses

        sr = 16_000
        word = (np.sin(2 * np.pi * 220 * np.arange(int(0.1 * sr)) / sr) * 8000).astype("<i2").tobytes()
        source, stalled, unwinding = self._source(word + b"\x00\x00" * int(0.2 * sr))
        shaped = shape_pauses(source, sample_rate=sr, stretch_pauses=1.0, seed=1)
        await self._closed_while_reading(shaped, stalled, unwinding)

    async def test_the_tempo_filter(self) -> None:
        import numpy as np
        from timbal.voice.tempo import change_tempo

        sr = 16_000
        tone = (np.sin(2 * np.pi * 440 * np.arange(int(0.4 * sr)) / sr) * 8000).astype("<i2").tobytes()
        source, stalled, unwinding = self._source(tone)
        shaped = change_tempo(source, sample_rate=sr, tempo=2.0)
        await self._closed_while_reading(shaped, stalled, unwinding)
