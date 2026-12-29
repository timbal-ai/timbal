"""What an agent asks of a Live call: speak up (``notify``), hang up if the caller means it, change the language."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.server.session_requests import answer_session_request
from timbal.voice import DelegationCreated, EventTurnStarted, LiveSession, openai_live
from timbal.voice.openai_live import OpenAILiveClient

from .test_openai_live import SPEECH, FakeLiveTransport, _mic, agent_tx, audio, delegation, user


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_live, "_EVENT_QUIET_SECS", 0.05)
    monkeypatch.setattr(openai_live, "_EVENT_POLL_SECS", 0.01)
    monkeypatch.setattr(openai_live, "_GOODBYE_QUIET_SECS", 0.05)
    monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0.4)
    monkeypatch.setattr(openai_live, "_CALLER_TRANSCRIPT_LAG_SECS", 0.25)


class Call:
    """A Live call whose voice model says what the test puts in."""

    def __init__(self, backend: Any = None, agent: Agent | None = None, **kwargs: Any) -> None:
        self.model = Model()
        self.prompts: list[str] = []
        self.backend = backend

        async def on_delegation(session: LiveSession, _id: str, prompt: str) -> str | None:
            self.prompts.append(prompt)
            return await self.backend(session, prompt)

        kwargs = {"row_gap_ms": 60, "row_close_slack_ms": 40, "delegation_settle_ms": 0, **kwargs}
        self.session = LiveSession(self.model, agent, on_delegation=on_delegation if backend else None, **kwargs)
        self.events: list[Any] = []
        self.task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Call:
        async def run() -> None:
            async for event in self.session.run(_mic()):
                self.events.append(event)

        self.task = asyncio.create_task(run())
        await until(lambda: self.session.started_at is not None)
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.session.close()
        assert self.task is not None
        await asyncio.wait_for(self.task, 5)

    def said(self) -> list[str]:
        """What the voice model was given to say."""
        return [e["content"] for e in self.model.commands("session.commentary.append")]

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.events if isinstance(e, kind)]


class Model(FakeLiveTransport):
    def __init__(self) -> None:
        super().__init__([])
        self.queue: asyncio.Queue[Any] = asyncio.Queue()

    def put(self, *events: Any) -> None:
        for event in events:
            self.queue.put_nowait(event)

    async def events(self) -> AsyncIterator[dict]:
        while (event := await self.queue.get()) != "drop":
            yield event

    async def reconnect(self, *, input: Any = None) -> dict:
        self.reconnect_inputs.append(list(input or []))
        return {"type": "session.started", "session": {"id": "live_again"}}


async def until(ready: Callable[[], Any], secs: float = 3) -> None:
    async with asyncio.timeout(secs):
        while not ready():
            await asyncio.sleep(0.005)


async def says(_session: LiveSession, _prompt: str) -> str:
    return "All right."


# -- notify -------------------------------------------------------------------


async def test_the_agent_speaks_up_when_something_happens() -> None:
    seen: list[Any] = []

    def reply(messages: list[Any]) -> str:
        seen.append(messages[-1])
        return "Your report is ready."

    async with Call(agent=Agent(name="a", model=TestModel(handler=reply))) as call:
        event = await call.session.notify("The report is ready.", key="report")
        assert await asyncio.wait_for(event.settled(), 3) == "delivered"
        await until(call.said)
        assert call.said() == ["Your report is ready."]
        assert event.run_id == call.session.delegations["event_0"]["run_id"]
    # The model is told it is the application's, and the caller's device is told no more than that.
    assert "The report is ready." in seen[0].collect_text() and seen[0].metadata["kind"] == "session_event"
    assert [e.keys for e in call.of(EventTurnStarted)] == [["report"]]
    assert [e.prompt for e in call.of(DelegationCreated)] == [""]


@pytest.mark.parametrize("answer", ["", RuntimeError("down")])
async def test_an_event_with_nothing_to_say_is_silent(answer: Any) -> None:
    async def backend(_session: LiveSession, _prompt: str) -> str:
        if isinstance(answer, Exception):
            raise answer
        return answer

    async with Call(backend) as call:
        event = await call.session.notify("Nothing much.")
        await until(lambda: call.session.delegations.get("event_0", {}).get("status") in ("done", "error"))
        assert event.state == "delivered" and len(call.prompts) == 1
        assert call.said() == [] and call.model.commands("session.thinking.append") == []


async def test_it_waits_for_the_line_and_the_latest_wins() -> None:
    async with Call(says) as call:
        call.model.put(audio(SPEECH))
        await until(lambda: call.session.speech_output_bytes)
        first = await call.session.notify("50%", key="progress")
        second = await call.session.notify("Done", key="progress")
        call.model.put(audio(SPEECH), user(" hold on", 100, 200))
        await asyncio.sleep(0.06)
        assert call.prompts == []
        assert await asyncio.wait_for(second.settled(), 3) == "delivered"
        assert first.state == "superseded" and "50%" not in call.prompts[0]


async def test_a_request_takes_the_event_with_it() -> None:
    async with Call(says) as call:
        event = await call.session.notify("The caller is a member.", announce="silent")
        await asyncio.sleep(0.1)
        assert call.prompts == []
        call.model.put(user(" what do you have for me", 1000, 1800), delegation("d1", 1800))
        await until(lambda: call.prompts)
        assert "The caller is a member." in call.prompts[0] and "what do you have for me" in call.prompts[0]
        assert event.state == "delivered"
        await until(lambda: call.of(DelegationCreated))
        assert "member" not in call.of(DelegationCreated)[0].prompt


async def test_an_event_does_not_keep_an_ending_call_up() -> None:
    async def backend(session: LiveSession, _prompt: str) -> str:
        session.end_call()
        return "Goodbye."

    async with Call(backend) as call:
        call.model.put(user(" bye", 1000, 1400), delegation("d1", 1400))
        await until(lambda: call.prompts)
        event = await call.session.notify("Too late.")
        assert call.task is not None
        await asyncio.wait_for(asyncio.shield(call.task), 3)
        assert event.state == "undelivered" and len(call.prompts) == 1
        with pytest.raises(RuntimeError, match="The call has ended"):
            await call.session.notify("Later still.")


async def test_close_before_start_settles_an_accepted_notification() -> None:
    session = Call(says).session
    event = await session.notify("The report is ready.")
    await session.close()
    assert await asyncio.wait_for(event.settled(), 1) == "undelivered"


async def test_the_callers_device_cannot_post_events() -> None:
    async with Call(says) as call:
        with pytest.raises(PermissionError):
            await call.session.notify("x", source="client")


# -- commit_hangup ------------------------------------------------------------


async def hang_up(call: Call, *said: Any) -> list[bool]:
    """The caller says ``said``, and the backend's tool asks to hang up."""
    answers: list[bool] = []

    async def backend(session: LiveSession, _prompt: str) -> str:
        answers.append(await session.commit_hangup())
        return "Goodbye!" if answers[-1] else "Of course, tell me."

    call.backend = backend
    call.model.put(*said)
    await until(lambda: answers)
    return answers


async def test_a_goodbye_hangs_up_once_it_has_been_answered() -> None:
    async with Call(says) as call:
        assert await hang_up(call, user(" No, nada más. Muchas gracias, adiós.", 1000, 2600), delegation("d1", 2600))
        await until(call.said)
        call.model.put(audio(SPEECH), agent_tx(" ¡Adiós!", 3000, 3400), user(" Vale, gracias.", 3600, 4000))
        assert call.task is not None
        await asyncio.wait_for(asyncio.shield(call.task), 3)
        assert call.said() == ["Goodbye!"] and call.session.closed


@pytest.mark.parametrize(
    "said",
    [
        [user(" Espere, tengo otra pregunta.", 1000, 2000)],
        [agent_tx(" ¿Hasta qué día?", 200, 800), user(" Hasta el viernes.", 1000, 2000)],
        # Taken back before the tool even asked.
        [user(" Adiós.", 1000, 1300), user(" Espere, una cosa más.", 1600, 2000)],
    ],
)
async def test_a_caller_who_goes_on_is_kept(said: list[Any]) -> None:
    async with Call(says) as call:
        assert await hang_up(call, *said, delegation("d1", 2000)) == [False]
        await until(call.said)
        await asyncio.sleep(0.6)
        assert call.said() == ["Of course, tell me."] and not call.session.closed


async def test_a_goodbye_can_be_taken_back_with_words_alone() -> None:
    # The voice model may answer it by itself, without delegating again.
    async with Call(says) as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(audio(SPEECH), user(" No,", 2000, 2100), user(" espere, una cosa más.", 2120, 2600))
        await asyncio.sleep(0.8)
        assert not call.session.closed
        # And the next goodbye counts.
        assert (await hang_up(call, user(" Ya está, adiós.", 5000, 5600), delegation("d2", 5600)))[-1]
        assert call.task is not None
        await asyncio.wait_for(asyncio.shield(call.task), 3)


async def test_words_said_over_the_goodbye_are_waited_for() -> None:
    # They reach us up to 1.5 s after the caller said them, when the goodbye has long been quiet.
    async with Call(says) as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(audio(SPEECH))
        await asyncio.sleep(0.15)
        call.model.put(user(" Espere, una cosa más.", 2000, 2600))
        await asyncio.sleep(0.6)
        assert not call.session.closed


async def test_a_quick_correction_in_the_same_sentence_cancels_the_goodbye() -> None:
    async with Call(says, row_gap_ms=800) as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(user(" Espere, tengo otra pregunta.", 1600, 2300))
        await until(lambda: call.session._end_call_task.done())
        assert not call.session.closed


async def test_the_end_of_the_goodbye_arriving_late_is_not_more_speech() -> None:
    async with Call(says, row_gap_ms=800) as call:
        assert await hang_up(call, user(" Adiós, y gracias", 1000, 1500), delegation("d1", 1500)) == [True]
        call.model.put(user(" por todo.", 1510, 1800))
        assert call.task is not None
        await asyncio.wait_for(asyncio.shield(call.task), 3)


async def test_a_hang_up_knows_when_the_caller_has_asked_for_more() -> None:
    async with Call(agent=Agent(name="a", model=TestModel(responses=["One.", "Noted.", "Two."]))) as call:
        call.model.put(user(" bye", 1000, 1400), delegation("d1", 1400))
        await until(lambda: call.said() == ["One."])
        first = call.session.delegations["d1"]["run_id"]
        await call.session.notify("Something happened.")
        await until(lambda: len(call.said()) == 2)
        assert not call.session.superseded(first)  # nobody asked for that one
        call.model.put(user(" wait, one more thing", 9000, 9900), delegation("d2", 9900))
        await until(lambda: len(call.said()) == 3)
        assert call.session.superseded(first) and not call.session.superseded("another call's")
        assert not call.session.superseded(call.session.delegations["d2"]["run_id"])


@pytest.mark.parametrize("continued", [False, True])
async def test_delayed_hangup_checks_the_original_request_even_without_a_new_delegation(continued: bool) -> None:
    async with Call(agent=Agent(name="a", model=TestModel(responses=["Goodbye."]))) as call:
        call.model.put(user(" Goodbye.", 1000, 1300), delegation("d1", 1300))
        await until(lambda: call.said() == ["Goodbye."])
        run_id = call.session.delegations["d1"]["run_id"]
        if continued:
            call.model.put(user(" Wait, I have another question.", 3000, 4600))
            await until(lambda: len(call.session._fragments) == 2)
        request = {"token": "test", "method": "commit_hangup", "args": {"request_id": "r1", "run_id": run_id}}
        answer = await answer_session_request(call.session, json.dumps(request), token="test")
        assert answer == {"result": not continued}
        assert (call.session._end_call_task is None) == continued


async def test_an_event_can_end_the_call() -> None:
    async def backend(session: LiveSession, _prompt: str) -> str:
        assert await session.commit_hangup()
        return "We are closing now. Goodbye."

    async with Call(backend) as call:
        call.model.put(user(" and then I told him", 1000, 1500))
        await call.session.notify("The office is closing: say goodbye and hang up.")
        assert call.task is not None
        await asyncio.wait_for(asyncio.shield(call.task), 3)
        assert call.said() == ["We are closing now. Goodbye."]


# -- set_language ---------------------------------------------------------------


async def test_the_voice_model_and_the_agent_change_language() -> None:
    async with Call(says, reply_language="es") as call:
        assert await call.session.set_language("ca") is True
        assert await call.session.set_language("ca") is False
        assert call.session.effective_reply_language() == "ca"
        [told] = call.model.commands("session.instructions.append")
        assert told["content"].startswith("From now on: Speak Catalan")
        with pytest.raises(ValueError, match="BCP-47"):
            await call.session.set_language("not a language")
        # A new socket starts from its first instructions, in Spanish.
        call.model.put("drop")
        await until(lambda: call.session.reconnects)
        assert "Speak Catalan" in call.model.reconnect_inputs[0][-1]["content"][0]["text"]
        assert await call.session.set_language("multi") is True
        assert call.session.reply_language is None
        assert "the caller is speaking" in call.model.commands("session.instructions.append")[-1]["content"]


async def test_language_change_while_the_replacement_socket_connects() -> None:
    async with Call(says, reply_language="es", reconnect_backoff_secs=(0.0,)) as call:
        reconnect = call.model.reconnect

        async def change_while_connecting(*, input: Any = None) -> dict:
            assert await call.session.set_language("ca")
            return await reconnect(input=input)

        call.model.reconnect = change_while_connecting  # type: ignore[method-assign]
        call.model.put("drop")
        await until(lambda: call.session.reconnects)
        [instruction] = call.model.commands("session.instructions.append")
        assert "Speak Catalan" in instruction["content"]


async def test_a_language_set_before_the_call_starts_goes_with_it() -> None:
    client = OpenAILiveClient(api_key="k")
    session = LiveSession(client, on_delegation=lambda *_: None)  # type: ignore[arg-type,return-value]
    await session.set_language("fr")
    await session.set_language("ca")

    async def connect() -> dict:
        return {"session": {"id": "x"}}

    client.connect = connect  # type: ignore[method-assign]
    await session.prepare()
    [item] = client.session_config()["input"]
    assert item["role"] == "developer" and "Speak Catalan" in item["content"][0]["text"]
