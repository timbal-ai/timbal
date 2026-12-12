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

    async def test_one_the_task_waited_for_absorbs_goes_on_too(self) -> None:
        started = asyncio.Event()

        async def absorbs() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return "absorbed"
            return "done"

        other = asyncio.create_task(absorbs())
        waiter = await _cancel_once(asyncio.create_task(reap(other)), started)
        assert other.result() == "absorbed"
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
        session._turn_tts_pump = pump.task
        task = await _cancel_once(asyncio.create_task(session._abort_tts_stream()), pump.cancelled)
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

    async def test_the_idle_prompt_barged_in_on_ends_quietly(self) -> None:
        # Guard: ``interrupt()`` cancelling the prompt's speech is not the watch's own cancellation.
        session, speaking = _bare_session(), asyncio.Event()

        async def speak(*_args, **_kwargs) -> None:
            speaking.set()
            await asyncio.Event().wait()

        session._speak = speak
        task = asyncio.create_task(session._speak_idle_prompt("¿Sigue ahí?"))
        await asyncio.wait_for(speaking.wait(), DEADLINE)
        session._tts_tail.cancel()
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
    @pytest.mark.parametrize("target", ["_current_turn_task", "_turn_tts_pump"])
    async def test_cancel_during_cleanup_still_closes_providers_and_recording(self, target: str) -> None:
        session, other = _bare_session(), _Unwinds()
        setattr(session, target, other.task)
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
