"""A bridge (``timbal.tools.BridgeCall``) on a call whose agent the session sees only through its events.

That is a call whose audio the platform runs: the agent and its tools run in the agent's deployment, and the session
gets its events. It has no tool objects, and no ``interruption_mode`` to read. ``_EventsOnly`` stands for that agent:
no path of its own, and a ``bridge_call`` that is a plain function. The session recognizes the bridge by its name.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.types.content import ToolUseContent
from timbal.types.message import Message
from timbal.voice import AgentTextDone, SessionEnded, TranscriptEvent, UserIdleConfig, VoiceSession

from .test_session import DelayedMockSTT, SlowMockTTS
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


def _agent(outcome: dict[str, Any], *, ring: float, ran: list[str]) -> _EventsOnly:
    """Asks for the bridge on the caller's request; the bridge rings ``ring`` seconds and ends with ``outcome``."""

    async def bridge_call(destination: str) -> dict[str, Any]:
        ran.append("started")
        try:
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
