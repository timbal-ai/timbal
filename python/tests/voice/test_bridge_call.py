"""A bridge (``timbal.tools.BridgeCall``) on a call whose agent the session sees only through its events.

That is a call whose audio the platform runs: the agent and its tools run in the agent's deployment, and the session
gets its events. It has no tool objects, and no ``interruption_mode`` to read. ``_EventsOnly`` stands for that agent:
no path of its own, and a ``bridge_call`` that is a plain function. The session recognizes the bridge by its name.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.types.content import TextContent, ToolUseContent
from timbal.types.events import OutputEvent, StartEvent
from timbal.types.events.delta import DeltaEvent, TextDelta
from timbal.types.message import Message
from timbal.voice import (
    AgentTextDelta,
    AgentTextDone,
    AudioOutput,
    FillerConfig,
    FillerSpoken,
    SessionEnded,
    SessionInterrupted,
    TranscriptEvent,
    UserIdleConfig,
    VoiceSession,
)

from .test_session import DelayedMockSTT, FakePlaybackTracker, SlowMockTTS
from .test_voice_events import _run, _texts, _until

REQUEST = "put me through to the operator"
TALKING_OVER = "hello is anyone there"
NOBODY = "Nobody picked up, sorry. Can I take a message?"
NEVER_HEARD = "This reply must never be heard."


class _EventsOnly(Agent):
    """An agent that runs elsewhere: the session gets its events, with no path of its own and no tools."""

    def __init__(self, inner: Agent) -> None:
        super().__init__(name="remote", model=inner.model, tracing_provider=None)
        object.__setattr__(self, "_path", None)
        object.__setattr__(self, "_inner", inner)

    def __call__(self, **kwargs: Any) -> Any:
        return self._inner(**kwargs)


def _agent(outcome: dict[str, Any], *, ring: float | asyncio.Event, ran: list[str]) -> _EventsOnly:
    """The requested bridge rings until a delay expires or an event fires."""

    async def bridge_call(destination: str) -> dict[str, Any]:
        ran.append("started")
        try:
            if isinstance(ring, asyncio.Event):
                await asyncio.wait_for(ring.wait(), timeout=5)
            elif ring:
                await asyncio.sleep(ring)
        except asyncio.CancelledError:
            ran.append("cancelled")
            raise
        ran.append("finished")
        return {**outcome, "destination": destination, "message": "follow it"}

    def reply(messages: list[Message]) -> str | Message:
        last = messages[-1]
        if any(block.type == "tool_result" for block in last.content):
            return NOBODY if outcome["status"] == "no_answer" else NEVER_HEARD
        if REQUEST in last.collect_text():
            return Message(
                role="assistant",
                stop_reason="tool_use",
                content=[ToolUseContent(id="b1", name="bridge_call", input={"destination": "operator"})],
            )
        return "Noted."

    inner = Agent(name="reception", model=TestModel(handler=reply), tools=[bridge_call])
    return _EventsOnly(inner)


def _session(agent: Agent, **kwargs: Any) -> tuple[VoiceSession, DelayedMockSTT]:
    stt = DelayedMockSTT()
    tts = SlowMockTTS(delay=0.01, chunk=b"\x00" * 100, num_chunks=2)
    session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", **kwargs)
    return session, stt


def _ended(events: list[Any]) -> bool:
    return any(isinstance(event, SessionEnded) for event in events)


def _turn_over(session: VoiceSession) -> bool:
    return session._current_turn_task is None or session._current_turn_task.done()


async def test_talking_over_the_ring_does_not_cut_the_bridge() -> None:
    ran: list[str] = []
    session, stt = _session(_agent({"status": "no_answer"}, ring=0.6, ran=ran))

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: "started" in ran)
        await stt.inject(TranscriptEvent(type="committed", text=TALKING_OVER))
        await _until(lambda: NOBODY in _texts(events))
        # What the caller said over the ring opens the next turn.
        await _until(lambda: "Noted." in _texts(events))

    await _run(session, stt, drive)
    assert ran == ["started", "finished"]


async def test_after_bridged_the_agent_says_nothing_more_and_the_session_ends() -> None:
    ran: list[str] = []
    session, stt = _session(_agent({"status": "bridged"}, ring=0.1, ran=ran))

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: _ended(events))

    events = await _run(session, stt, drive)
    assert ran == ["started", "finished"]
    assert NEVER_HEARD not in _texts(events)
    assert session._handover_status == "bridged"


async def test_after_unresolved_the_agent_stays_silent_and_takes_no_turn() -> None:
    ran: list[str] = []
    session, stt = _session(_agent({"status": "unresolved"}, ring=0.1, ran=ran))

    async def drive(_events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: session._handover_status == "unresolved" and _turn_over(session))
        # Whoever speaks now may be talking to the person: the agent must not answer.
        await stt.inject(TranscriptEvent(type="committed", text=TALKING_OVER))
        await asyncio.sleep(0.3)

    events = await _run(session, stt, drive)
    # The bridge's turn ends with nothing said, and no turn follows.
    assert [text for text in _texts(events) if text] == []
    assert sum(isinstance(event, AgentTextDone) for event in events) == 1


async def test_handover_stops_event_turns_but_keeps_pending_work_for_chat() -> None:
    session, _ = _session(_agent({"status": "unresolved"}, ring=0, ran=[]))
    # Do this in one loop step. On regression a watcher left running could retry the same event
    # without yielding, so cancel it before giving control back to the event loop.
    async with asyncio.timeout(5):
        try:
            first = await session.notify("First update")
            watcher = session._event_task
            assert watcher is not None
            session._hand_over("unresolved")
            second = await session.notify("Urgent update", announce="interrupt")
            session._watch_for_event_turns()
            assert session._event_task is None
            assert session._session_store().pending_events() == [first, second]
        finally:
            session._stop_event_watch()
            await session.close()
        await asyncio.wait({watcher})
        assert watcher.cancelled()


async def test_after_unresolved_matching_eager_and_committed_speech_cannot_start_a_reply() -> None:
    session, stt = _session(_agent({"status": "unresolved"}, ring=0, ran=[]), speculative_generation=True)

    async def drive(_events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: session._handover_status == "unresolved" and _turn_over(session))
        await stt.inject(TranscriptEvent(type="eager", text=TALKING_OVER))
        await stt.inject(TranscriptEvent(type="committed", text=TALKING_OVER))

    events = await _run(session, stt, drive)
    assert session.speculative_generations_started == 0
    assert _texts(events) == [""]
    assert not any(isinstance(event, AudioOutput) for event in events)


async def test_handover_discards_an_unconfirmed_attempt_before_a_late_commit() -> None:
    ran: list[str] = []
    agent = _agent({"status": "unresolved"}, ring=0, ran=ran)
    session, stt = _session(agent, speculative_generation=True)

    async def drive(_events: list[Any]) -> None:
        await session._maybe_start_speculative(REQUEST, source="smart_turn")
        await _until(lambda: agent.model.call_count == 1)
        session._hand_over("unresolved")
        await session._confirm_speculative(REQUEST, vad_endpointed=False)

    events = await _run(session, stt, drive)
    assert session.speculative_generations_discarded == 1
    assert ran == []
    assert not any(isinstance(event, AudioOutput) for event in events)


async def test_handover_clears_queued_audio_and_drops_late_frames() -> None:
    tracker = FakePlaybackTracker()
    session, _ = _session(_agent({"status": "unresolved"}, ring=0, ran=[]), playback_tracker=tracker)
    async with asyncio.timeout(5):
        try:
            await session._emit_pcm(b"queued", ["", 0], turnless=True)
            session._hand_over("unresolved")
            await session._emit_pcm(b"late", ["", 0], turnless=True)
            assert tracker.interrupt_calls == 1
            assert tracker.emitted_bytes == len(b"queued")
            assert isinstance(session._event_queue.get_nowait(), SessionInterrupted)
            assert session._event_queue.empty()
        finally:
            await session.close()


@pytest.mark.parametrize("status", ["bridged", "call_ended", "unresolved"])
async def test_handover_cancels_filler_in_progress(status: str) -> None:
    synthesizing = asyncio.Event()
    cancelled = asyncio.Event()

    class FillerTTS(SlowMockTTS):
        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            assert "Still dialing" in text
            synthesizing.set()
            try:
                await _until(lambda: session._handover_status is not None)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            yield b"late filler"

    stt = DelayedMockSTT()
    session = VoiceSession(
        agent=_agent({"status": status}, ring=synthesizing, ran=[]),
        stt=stt,
        tts=FillerTTS(),
        turn_detector="heuristic",
        filler=FillerConfig(phrases=["Still dialing."], delay_secs=0),
    )

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: bool(_texts(events)) and _turn_over(session))

    events = await _run(session, stt, drive)
    assert session._handover_status == status
    assert cancelled.is_set()
    assert _texts(events) == [""]
    assert not any(isinstance(event, (AudioOutput, FillerSpoken)) for event in events)


async def test_after_unresolved_the_idle_hangup_does_not_end_the_call() -> None:
    """The caller may be listening to the person a bridge brought in: silence is not a reason to hang up."""
    ran: list[str] = []
    session, stt = _session(
        _agent({"status": "unresolved"}, ring=0.1, ran=ran),
        user_idle=UserIdleConfig(timeout_secs=0.2, text="Are you still there?", max_count=2, hangup_after_secs=0.3),
    )

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: session._handover_status == "unresolved" and _turn_over(session))
        await asyncio.sleep(1.0)
        assert not _ended(events)

    events = await _run(session, stt, drive)
    # No idle prompt either.
    assert [text for text in _texts(events) if text] == []


async def test_a_ring_is_not_the_callers_silence() -> None:
    """``hangup_after_secs`` counts the caller's silence, not the time a bridge rings."""
    ran: list[str] = []
    session, stt = _session(
        _agent({"status": "no_answer"}, ring=1.0, ran=ran),
        user_idle=UserIdleConfig(timeout_secs=30, max_count=0, hangup_after_secs=0.8),
    )
    replied_at: list[float] = []

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: NOBODY in _texts(events))
        replied_at.append(time.monotonic())
        await _until(lambda: _ended(events), timeout=5)

    events = await _run(session, stt, drive)
    hung_up_at = time.monotonic()
    assert _ended(events)
    # Hanging up on the ring would end the call as soon as the reply was over. The caller gets their own time.
    assert hung_up_at - replied_at[0] >= 0.4


@pytest.mark.parametrize("deadline", [0.3])
async def test_a_ring_longer_than_the_turn_deadline_gets_no_apology(deadline: float) -> None:
    ran: list[str] = []
    fallback = "Sorry, I lost that for a moment."
    session, stt = _session(
        _agent({"status": "no_answer"}, ring=deadline * 3, ran=ran),
        turn_timeout_secs=deadline,
        turn_timeout_fallback=fallback,
    )

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: NOBODY in _texts(events))

    events = await _run(session, stt, drive)
    assert fallback not in _texts(events)
    assert ran == ["started", "finished"]


def _nested_agent(status: str, ring: asyncio.Event, ran: list[str], *, remote: bool) -> Agent:
    """The session sees a call to reception. Only reception knows how to bridge it."""
    reception = _agent({"status": status}, ring=ring, ran=ran)._inner

    def reply(messages: list[Message]) -> str | Message:
        last = messages[-1]
        if any(block.type == "tool_result" for block in last.content):
            return NOBODY if status == "no_answer" else NEVER_HEARD
        if REQUEST in last.collect_text():
            return Message(
                role="assistant",
                stop_reason="tool_use",
                content=[ToolUseContent(id="r1", name="reception", input={"prompt": REQUEST})],
            )
        return "Noted."

    frontdesk = Agent(name="frontdesk", model=TestModel(handler=reply), tools=[reception])
    return _EventsOnly(frontdesk) if remote else frontdesk


def test_only_bridges_under_this_agent_are_tracked_at_depth() -> None:
    session, _ = _session(_nested_agent("no_answer", asyncio.Event(), [], remote=False))
    assert session._tracked_tool_path("frontdesk.reception.sales.bridge_call") == "reception.sales.bridge_call"
    assert session._tracked_tool_path("elsewhere.reception.bridge_call") is None
    assert session._tracked_tool_path("frontdesk.reception.lookup") is None
    assert session._tracked_tool_path("frontdesk.reception.bridge_call.llm") is None


@pytest.mark.parametrize("remote", [False, True], ids=["local", "events-only"])
@pytest.mark.parametrize("status", ["bridged", "call_ended", "unresolved"])
async def test_nested_handover_stops_both_agents(status: str, remote: bool) -> None:
    ran: list[str] = []
    ring = asyncio.Event()
    ring.set()
    session, stt = _session(_nested_agent(status, ring, ran, remote=remote))

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: bool(_texts(events)) and _turn_over(session))
        if session._handover_status in ("bridged", "call_ended"):
            await _until(lambda: _ended(events))

    events = await _run(session, stt, drive)
    assert ran == ["started", "finished"]
    assert session._handover_status == status
    assert _texts(events) == [""]
    assert not any(isinstance(event, AudioOutput) for event in events)


@pytest.mark.parametrize("remote", [False, True], ids=["local", "events-only"])
async def test_nested_ring_defers_speech_and_resumes_once_on_no_answer(remote: bool) -> None:
    ran: list[str] = []
    ring = asyncio.Event()
    session, stt = _session(_nested_agent("no_answer", ring, ran, remote=remote), turn_timeout_secs=10)
    ring_started = 0.0
    deadline = None

    async def drive(events: list[Any]) -> None:
        nonlocal ring_started, deadline
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: "started" in ran)
        ring_started, deadline = time.monotonic(), session._turn_deadline
        await stt.inject(TranscriptEvent(type="committed", text=TALKING_OVER))
        await _until(lambda: bool(session._deferred_user_text) or "cancelled" in ran)
        ring.set()
        await _until(lambda: "Noted." in _texts(events) or "cancelled" in ran)

    events = await _run(session, stt, drive)
    assert ran == ["started", "finished"]
    assert deadline is not None and deadline > ring_started + 10
    assert session._handover_status is None
    assert _texts(events) == [NOBODY, "Noted."]
    assert not session._interruptions_suppressed()


@pytest.mark.parametrize("first_event", ["start", "delta", "output"])
async def test_resumed_nested_speech_before_the_outer_model_stays_private(first_event: str) -> None:
    """A resumed agent can send its own reply before the first top-level LLM event."""

    class Resumed(_EventsOnly):
        async def __call__(self, **kwargs: Any) -> AsyncIterator[Any]:
            async for event in self._inner(**kwargs):
                if isinstance(event, StartEvent) and event.path == "frontdesk.llm":
                    nested = {"run_id": event.run_id, "path": "frontdesk.reception.llm", "call_id": "nested"}
                    if first_event == "start":
                        yield StartEvent(**nested)
                    if first_event != "output":
                        yield DeltaEvent(**nested, item=TextDelta(id="delta", text_delta=NEVER_HEARD))
                    yield OutputEvent(
                        **nested,
                        t0=0,
                        t1=1,
                        status={"code": "success"},
                        output=Message(role="assistant", content=[TextContent(text=NEVER_HEARD)]),
                    )
                yield event

    agent = Resumed(Agent(name="frontdesk", model=TestModel(responses=[NOBODY])))
    session, stt = _session(agent)

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: bool(_texts(events)) and _turn_over(session))

    events = await _run(session, stt, drive)
    assert _texts(events) == [NOBODY]
    assert "".join(event.text for event in events if isinstance(event, AgentTextDelta)) == NOBODY
    assert sum(isinstance(event, AudioOutput) for event in events) == 2  # one SlowMockTTS reply


@pytest.mark.parametrize("order", ["nested-first", "direct-first", "missing-nested-start"])
def test_parallel_bridges_keep_the_direct_ring_protected(order: str) -> None:
    session, _ = _session(_nested_agent("no_answer", asyncio.Event(), [], remote=False))
    session._note_tool_call("reception", "call-reception")
    session._note_tool_call("bridge_call", "call-direct")
    session._note_tool_start("frontdesk.reception", "outer")
    if order == "direct-first":
        session._note_tool_start("frontdesk.bridge_call", "direct")
    if order != "missing-nested-start":
        session._note_tool_start("frontdesk.reception.bridge_call", "nested")
    session._note_tool_output("frontdesk.reception.bridge_call", paused=False)
    session._note_tool_output("frontdesk.reception", paused=False)

    # The direct bridge may still be waiting for its start. Protect that gap too.
    assert session._interruptions_suppressed()
    assert session._turn_tool_batch_inflight == 1
    if order != "direct-first":
        session._note_tool_start("frontdesk.bridge_call", "direct")
    assert session._interruptions_suppressed()
    assert session._turn_tool_batch_inflight == 1
    session._note_tool_output("frontdesk.bridge_call", paused=False)
    assert not session._interruptions_suppressed()
    assert session._turn_tool_batch_inflight == 0


async def test_another_tool_the_caller_talks_over_is_still_cut() -> None:
    """Only the bridge is protected by its name. Seeing tools through events doesn't change the others."""
    ran: list[str] = []

    async def lookup() -> str:
        ran.append("started")
        try:
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            ran.append("cancelled")
            raise
        return "found"

    def reply(messages: list[Message]) -> str | Message:
        last = messages[-1]
        if REQUEST in last.collect_text():
            return Message(
                role="assistant",
                stop_reason="tool_use",
                content=[ToolUseContent(id="l1", name="lookup", input={})],
            )
        return "Noted."

    agent = _EventsOnly(Agent(name="reception", model=TestModel(handler=reply), tools=[lookup]))
    session, stt = _session(agent)

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text=REQUEST))
        await _until(lambda: "started" in ran)
        await stt.inject(TranscriptEvent(type="committed", text=TALKING_OVER))
        await _until(lambda: "cancelled" in ran)
        await _until(lambda: "Noted." in _texts(events))

    await _run(session, stt, drive)
