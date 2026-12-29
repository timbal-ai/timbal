"""GPT-Live: features in combination, in the order a phone call brings them.

Each feature has its own file. These are the cases between them: a key during a goodbye, words that arrive after the
request they belong to, a reconnect with several things under way.
"""

# ruff: noqa: ARG001  (tool and backend signatures are fixed by their callers)
from __future__ import annotations

import asyncio
import json

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.server.session_requests import answer_session_request
from timbal.state import get_run_context
from timbal.voice import LiveSession, current_voice_session, openai_live

from .test_openai_live import SPEECH, agent_tx, audio, delegation, user
from .test_openai_live_session import Call, hang_up, quick, says, until  # noqa: F401
from .test_refuse_recording import logged
from .test_voice_events import _tool_call


def keys(session: LiveSession, text: str) -> None:
    for key in text:
        assert session.submit_dtmf(key)


def thinking(call: Call) -> list[str]:
    return [c["content"] for c in call.model.commands("session.thinking.append")]


async def test_question_before_the_keys_reaches_the_backend(monkeypatch):
    monkeypatch.setattr(openai_live, "_ENTRY_ECHO_SECS", 0.3)
    async with Call(says) as call:
        call.model.put(
            user(" How much do I owe on my account?", 1000, 2500),
            agent_tx(" Sure, type your customer number on the keypad.", 3000, 5000),
        )
        await until(lambda: len(call.session._fragments) == 2)
        await asyncio.sleep(0.4)  # they type it: longer than _ENTRY_ECHO_SECS
        keys(call.session, "12345678#")
        await until(lambda: call.model.commands("session.thinking.append"))
        call.model.put(delegation("own", 9500))
        await asyncio.sleep(0.8)
        assert any("How much do I owe" in p for p in call.prompts)


async def test_keypad_context_respects_the_custom_prompt():
    def builder(session, delegation_id):
        return "Look up the order."

    async with Call(says, delegation_prompt=builder) as call:
        call.model.put(user(" My account number is 271548.", 1000, 2000), agent_tx(" Enter order number.", 2200, 2700))
        await until(lambda: len(call.session._fragments) == 2)
        keys(call.session, "1#")
        await until(call.said)
        (prompt,) = call.prompts
        assert "271548" not in prompt and "Look up the order." in prompt
        assert prompt.count("Keypad: 1#") == 1


async def test_a_custom_prompt_can_look_its_request_up():
    def builder(session, delegation_id):
        return f"At {session.delegations[delegation_id]['offset_ms']} ms."

    async with Call(says, delegation_prompt=builder) as call:
        call.model.put(user(" Where is my order?", 1000, 2000))
        await until(lambda: call.session._fragments)
        keys(call.session, "1#")
        await until(call.said)
        assert call.prompts[0].endswith("ms.\nuser: Keypad: 1#")


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("entry", ["keys", "tap"])
async def test_a_question_before_an_entry_is_still_asked(entry, late):
    """Asked, and the caller types or taps at once: its transcript can come before the entry or after it."""
    async with Call(says) as call:
        call.session._generation_started_at -= 10
        question = user(" Where is my invoice?", 8000, 9500)
        if not late:
            call.model.put(question)
            await until(lambda: call.session._fragments)
        if entry == "keys":
            keys(call.session, "4521#")
        else:
            assert await call.session.submit_user_text("4521")
        await until(lambda: thinking(call))
        call.model.put(delegation("asked", 10200))
        if late:
            await until(lambda: call.session._held_requests)
            call.model.put(question)
        await until(lambda: not call.session._held_requests and any("invoice" in p for p in call.prompts))


@pytest.mark.parametrize("late", [False, True])
async def test_a_short_answer_after_the_keys_reaches_the_backend(late):
    async with Call(says) as call:
        keys(call.session, "1#")
        await until(call.said)
        call.model.put(agent_tx(" Should I book it?", 100, 900))
        reply, request = user(" Yes.", 1010, 1180), delegation("confirm", 1190)
        if late:
            call.model.put(request)
            await until(lambda: call.session._held_requests)
            call.model.put(reply)
        else:
            call.model.put(reply, request)
        await until(lambda: len(call.prompts) == 2)
        assert "user: Yes." in call.prompts[-1]


@pytest.mark.parametrize("timed", [True, False])
async def test_a_held_echo_cannot_overtake_a_later_request(timed):
    async def backend(session, prompt):
        return "Order cancelled." if "cancel the order" in prompt else "Noted."

    async with Call(backend, row_gap_ms=800, delegation_settle_ms=600) as call:
        keys(call.session, "1#")
        await until(call.said)
        echo = delegation("echo", 100)
        if not timed:
            echo.pop("offset_ms")
        call.model.put(echo)
        await until(lambda: call.session._held_requests)
        call.model.put(user(" Please cancel the order.", 300, 960))
        if timed:
            # This speech started after the echo. Even if its own request comes later, it belongs to that request.
            await until(lambda: not call.session._held_requests)
        call.model.put(delegation("real", 1000))
        await until(lambda: not call.session._held_requests and len(call.said()) == 2)
        assert call.said()[-1] == "Order cancelled."
        assert len(call.prompts) == 2


async def test_words_said_before_the_entry_do_not_silence_its_answer():
    async def backend(session, prompt):
        await asyncio.sleep(0.4)
        return "Order 4521 ships today."

    async with Call(backend, row_gap_ms=800) as call:
        call.session._generation_started_at -= 10  # ten seconds into the call
        keys(call.session, "4521#")
        await until(lambda: call.prompts)
        call.model.put(user(" Four, five, two, one.", 7000, 9500))  # said before '#', heard of now
        await until(lambda: call.session.delegations["keypad_1"]["status"] == "done")
        assert call.said() == ["Order 4521 ships today."]


async def test_words_said_before_the_entry_do_not_cancel_its_transfer():
    dialed, outcome = [], []

    async def backend(session, prompt):
        outcome.append(session.transfer_call("+34930000000"))
        return "Putting you through."

    async def transferer(to):
        dialed.append(to)

    async with Call(backend, row_gap_ms=800, row_close_slack_ms=0) as call:
        call.session.call_transferer = transferer
        call.session._generation_started_at -= 10
        keys(call.session, "1#")
        await until(lambda: call.said())
        call.model.put(user(" Ventas, uno.", 8000, 9500), audio(SPEECH))
        r = await asyncio.wait_for(outcome[0], 4)
        assert r == "transferred"


@pytest.mark.parametrize("what", ["hangup", "transfer"])
async def test_a_held_request_keeps_the_call(what, monkeypatch):
    monkeypatch.setattr(openai_live, "_CALLER_TRANSCRIPT_LAG_SECS", 1.0)
    dialed = []

    async def transferer(to):
        dialed.append(to)

    async def backend(session, prompt):
        if "wrong key" in prompt:
            return "Of course."
        if what == "hangup":
            session.end_call()
        else:
            session.transfer_call("+34930000000")
        return "Goodbye."

    async with Call(backend) as call:
        call.session.call_transferer = transferer
        keys(call.session, "9#")
        await until(call.said)
        call.model.put(audio(SPEECH), delegation("wait", 3000))  # "No, wait!": GPT-Live delegates at once
        await asyncio.sleep(0.5)  # its words are still on the way
        call.model.put(user(" No, wait, I pressed the wrong key.", 2000, 2900))
        await until(lambda: "Of course." in call.said())
        await asyncio.sleep(0.8)  # past the time in which it would have left
        assert not call.session.closed and not dialed


@pytest.mark.parametrize(
    "reply",
    ["Igualmente, gracias.", "You too, thanks.", "Que tenga un buen día.", "Perfecto, gracias.", "Vale, adiós."],
)
async def test_answering_the_goodbye_lets_the_call_end(reply):
    async with Call(says) as call:
        assert await hang_up(call, user(" Nada más, adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(
            audio(SPEECH), agent_tx(" Adiós, que tenga un buen día.", 1800, 2600), user(" " + reply, 2800, 3300)
        )
        call.model.put(audio(SPEECH), agent_tx(" ¡Adiós!", 3500, 3700))
        await asyncio.sleep(2.0)
        assert call.session.closed


@pytest.mark.parametrize(
    ("line", "reply"),
    [("Dial two nine one four to confirm. Goodbye.", "Again."), ("¿Hasta qué día?", "Hasta el viernes.")],
)
async def test_a_request_or_an_answer_during_a_goodbye_keeps_the_call_open(line, reply):
    async with Call(says) as call:
        assert await hang_up(call, user(" Goodbye.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(audio(SPEECH), agent_tx(" " + line, 1400, 3200), user(" " + reply, 3300, 4600))
        await until(lambda: call.session._end_call_task.done())
        assert not call.session.closed


async def test_notify_while_starting_keeps_the_caller(monkeypatch):
    seen = []

    async def caller() -> str:
        """Look up the caller."""
        seen.append((await get_run_context().get_session()).get("user_number"))
        return "ok"

    agent = Agent(
        name="backend",
        model=TestModel(responses=[_tool_call("caller"), "Done.", _tool_call("caller"), "Done."]),
        tools=[caller],
    )
    seed = LiveSession._seed_call_context

    async def slow(self):
        await asyncio.sleep(0.15)  # the parent run is read from the platform
        await seed(self)

    monkeypatch.setattr(LiveSession, "_seed_call_context", slow)
    call = Call(agent=agent, call_context={"user_number": "+34111"})
    await call.session.prepare()
    async with call:
        await asyncio.sleep(0.02)
        await call.session.notify("The report is ready.")
        await until(lambda: len(call.said()) == 1)
        call.model.put(user(" who am I", 1000, 1500), delegation("d1", 1500))
        await until(lambda: len(call.said()) == 2)
    assert seen == ["+34111", "+34111"]


async def test_late_commit_after_an_event_turn():
    async with Call(agent=Agent(name="a", model=TestModel(responses=["Goodbye.", "Noted."]))) as call:
        call.model.put(user(" Goodbye.", 1000, 1300), delegation("d1", 1300))
        await until(lambda: call.said() == ["Goodbye."])
        run_id = call.session.delegations["d1"]["run_id"]
        await call.session.notify("Something happened.")
        await until(lambda: len(call.said()) == 2)
        request = {"token": "test", "method": "commit_hangup", "args": {"request_id": "r1", "run_id": run_id}}
        answer = await answer_session_request(call.session, json.dumps(request), token="test")
        await asyncio.sleep(1.5)
        assert answer == {"result": call.session.closed}


async def test_late_commit_of_a_run_that_timed_out():
    runs = []

    async def slow() -> str:
        """Slow."""
        runs.append(get_run_context().id)
        await asyncio.sleep(5)
        return "x"

    agent = Agent(name="a", model=TestModel(responses=[_tool_call("slow"), "Your invoice is 20 euros."]), tools=[slow])
    async with Call(agent=agent, delegation_timeout_secs=0.3) as call:
        call.model.put(user(" Goodbye.", 1000, 1300), delegation("d1", 1300))
        await until(lambda: call.session.delegations.get("d1", {}).get("status") == "error")
        call.model.put(user(" Wait, how much is my invoice?", 3000, 4600), delegation("d2", 4600))
        await until(lambda: len(call.said()) == 2)
        request = {"token": "test", "method": "commit_hangup", "args": {"request_id": "r1", "run_id": runs[0]}}
        answer = await answer_session_request(call.session, json.dumps(request), token="test")
        await asyncio.sleep(1.5)
        assert answer == {"result": False} and not call.session.closed


@pytest.mark.parametrize("early", [0.0, 0.02])
async def test_a_timed_out_run_says_nothing_of_its_own(monkeypatch, early: float) -> None:
    """The timer stops the tool, and the agent would go on without its result. Windows' timers can fire a moment
    before the deadline, which left it the time to."""

    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(5)
        return "x"

    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda secs: timeout(secs and max(0.0, secs - early)))
    agent = Agent(name="a", model=TestModel(responses=[_tool_call("slow"), "Your order is lost."]), tools=[slow])
    async with Call(agent=agent, delegation_timeout_secs=0.2) as call:
        call.model.put(user(" Where is my order?", 1000, 1300), delegation("d1", 1300))
        await until(call.said)
        assert call.session.delegations["d1"]["error"] == "timeout" and "lost" not in str(call.said())


async def test_commit_with_a_newer_request_waiting():
    answers = []

    async def backend(session, prompt):
        if not answers:
            await until(lambda: len(session.delegations) == 2)
            answers.append(await session.commit_hangup())
        return "Goodbye!"

    async with Call(backend) as call:
        call.model.put(user(" Adiós.", 1000, 1300), delegation("d1", 1300))
        await until(lambda: call.prompts)
        keys(call.session, "4521#")
        await until(lambda: answers)
        await asyncio.sleep(1.0)
        assert answers == [call.session.closed]


@pytest.mark.parametrize("what", ["event", "hangup"])
async def test_keys_being_typed(what):
    async def backend(session, prompt):
        if "bye" in prompt:
            session.end_call()
        return "All right."

    async with Call(backend, dtmf_timeout_secs=1.0) as call:
        if what == "hangup":
            call.model.put(user(" bye", 1000, 1400), delegation("d1", 1400))
            await until(call.said)
        keys(call.session, "45")
        if what == "event":
            await call.session.notify("Report ready.")
        await asyncio.sleep(0.6)
        assert not call.session.closed
        assert not any("Report" in p for p in call.prompts)


@pytest.mark.parametrize("late", [False, True])
async def test_an_ok_before_the_keys(late):
    async def backend(session, prompt):
        await asyncio.sleep(0.5)
        return "Order 4521 ships today."

    async with Call(backend) as call:
        call.session._generation_started_at -= 2
        reply = user(" Vale.", 1000, 1300)
        if not late:
            call.model.put(reply)
            await until(lambda: call.session._fragments)
        keys(call.session, "4521#")
        await until(lambda: thinking(call))
        call.model.put(delegation("own", 3400))
        await until(lambda: call.session._held_requests)
        if late:
            call.model.put(reply)
        await until(lambda: not call.session._held_requests and call.said())
        assert len(call.prompts) == 1


async def test_refused_words_stay_out_of_the_log():
    gate = asyncio.Event()

    async def backend(session, prompt):
        await session.refuse_recording()
        await gate.wait()
        return "Done."

    with logged() as lines:
        async with Call(backend) as call:
            call.model.put(user(" Do not record me. Check my order.", 1000, 2300), delegation("d1", 2300))
            await until(lambda: call.prompts)
            call.model.put(user(" My card is four five two one.", 4000, 6000))
            await until(lambda: len(call.session._fragments) == 2)
            gate.set()
            await until(lambda: call.session.delegations["d1"]["status"] == "done")
    bad = [line for line in lines if "four five two one" in str(line)]
    assert not bad


async def test_refused_words_stay_out_of_the_log_without_an_agent():
    async def backend(session, prompt):
        await session.refuse_recording()
        await session.commit_hangup()
        return "Done."

    with logged() as lines:
        async with Call(backend) as call:
            call.model.put(user(" My card is four five two one.", 1000, 2300), delegation("d1", 2300))
            await until(call.said)
    bad = [line for line in lines if "four five two one" in str(line)]
    assert not bad


async def test_refused_with_an_agent():
    async def refuse() -> str:
        """x"""
        await current_voice_session().refuse_recording()
        return "ok"

    async def bye() -> str:
        """x"""
        return str(await current_voice_session().commit_hangup())

    agent = Agent(
        name="a",
        model=TestModel(responses=[_tool_call("refuse"), "Ok secret.", _tool_call("bye"), "secret Goodbye."]),
        tools=[refuse, bye],
    )
    with logged() as lines:
        async with Call(agent=agent) as call:
            call.model.put(user(" hello", 1000, 1300), delegation("d1", 1300))
            await until(call.said)
            lines.clear()
            call.model.put(user(" that was the secret, bye", 4000, 4600), delegation("d2", 4600))
            await until(lambda: len(call.said()) == 2)
            call.model.put(audio(SPEECH), user(" wait secret question", 7000, 7600))
            await asyncio.sleep(0.8)
            await call.session.notify("the secret event")
            await asyncio.sleep(0.3)
    bad = [line for line in lines if "secret" in str(line)]
    assert not bad


async def test_reconnect_mix():
    async with Call(says, reconnect_backoff_secs=(0.2,), reply_language="es") as call:
        call.model.put("drop")
        await until(lambda: not call.session._connected.is_set())
        ev = await call.session.notify("Report ready.")
        assert await call.session.set_language("ca")
        keys(call.session, "12#")
        await until(lambda: call.session.reconnects)
        await until(lambda: ev.state != "pending", 4)
        await asyncio.sleep(0.4)
        assert ev.state == "delivered" and "12#" in call.prompts[0]


async def test_language_while_the_keys_are_told():
    async with Call(says, reconnect_backoff_secs=(0.1,), reply_language="es") as call:
        send = call.model.send

        async def slow(event):
            if "keypad" in str(event.get("content")):
                await call.session.set_language("ca")
                await asyncio.sleep(0.05)
            await send(event)

        call.model.send = slow
        call.model.put("drop")
        await until(lambda: not call.session._connected.is_set())
        keys(call.session, "12#")
        await until(lambda: call.session.reconnects)
        await asyncio.sleep(0.2)
        told = [c["content"] for c in call.model.commands("session.instructions.append")]
        assert any("Catalan" in t for t in told)


@pytest.mark.parametrize("policy", ["thinking", "drop", "speak"])
async def test_entries_in_a_row(policy):
    async def backend(session, prompt):
        await asyncio.sleep(0.1)
        return f"Got {prompt}"

    async with Call(backend, stale_policy=policy) as call:
        keys(call.session, "1#2#3#")
        await until(lambda: len([d for d in call.session.delegations.values() if d["status"] == "done"]) == 3)
        assert call.prompts == ["Keypad: 1#", "Keypad: 2#", "Keypad: 3#"]
        assert call.said()[-1] == "Got Keypad: 3#"


async def test_entry_during_the_goodbye():
    async with Call(says) as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(audio(SPEECH))
        call.backend = says
        keys(call.session, "4521#")
        await until(lambda: len(call.said()) == 2)
        await asyncio.sleep(0.8)
        assert not call.session.closed and call.said()[-1] == "All right."


async def test_a_run_waiting_for_an_approval_keeps_events_waiting() -> None:
    async def pay() -> str:
        """Pay."""
        return "paid"

    model = TestModel(responses=[_tool_call("pay"), "One.", "Two.", "Three."])
    agent = Agent(name="a", model=model, tools=[Tool(handler=pay, requires_approval=True)])
    async with Call(agent=agent) as call:
        call.model.put(user(" pay it", 1000, 1300), delegation("d1", 1300))
        await until(call.said)
        event = await call.session.notify("Report ready.")
        await asyncio.sleep(0.3)
        assert call.session._run_parked() and event.state == "pending"
        keys(call.session, "1#")
        await until(lambda: call.session.delegations.get("keypad_1", {}).get("status") in ("done", "error"))
        assert call.session._run_parked() and event.state == "pending"  # keys are no approval: it is asked again


async def test_event_then_entry():
    async def backend(session, prompt):
        await asyncio.sleep(0.2)
        return "Event answer." if "session_event" in prompt else "Entry answer."

    async with Call(backend) as call:
        await call.session.notify("x")
        await until(lambda: call.prompts)
        keys(call.session, "7#")
        await until(lambda: call.said())
        assert call.said() == ["Entry answer."]


async def test_close_with_everything_in_flight():
    async def backend(session, prompt):
        await asyncio.sleep(10)
        return "x"

    async with Call(backend) as call:
        keys(call.session, "1#")
        await until(lambda: thinking(call))
        call.model.put(delegation("own", 100))
        await until(lambda: call.session._held_requests)
        ev = await call.session.notify("x")
        keys(call.session, "45")
        await call.session.close()
        await asyncio.wait_for(call.task, 2)
        assert ev.state == "undelivered"
        await asyncio.sleep(0.1)
        left = [t.get_name() for t in asyncio.all_tasks() if t.get_name().startswith(("live", "voice", "openai"))]
        assert not left, left


async def test_drop_during_the_goodbye():
    async with Call(says, reconnect_backoff_secs=(0.05,)) as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        call.model.put(audio(SPEECH), "drop")
        await until(lambda: call.session.reconnects)
        call.model.put(user(" Vale, adiós.", 100, 500))
        await asyncio.wait_for(asyncio.shield(call.task), 3)


async def test_event_after_a_failed_transfer():
    async def transferer(to):
        raise RuntimeError("busy")

    async def backend(session, prompt):
        if "session_event" in prompt:
            return "Event."
        session.transfer_call("+34")
        return "Putting you through."

    async with Call(backend) as call:
        call.session.call_transferer = transferer
        call.model.put(user(" sales please", 1000, 1500), delegation("d1", 1500))
        await until(call.said)
        ev = await call.session.notify("x")
        await until(lambda: ev.state == "delivered", 4)
        await until(lambda: "Event." in call.said())


async def test_on_delegation_returns_none():
    async def backend(session, prompt):
        return None

    async with Call(backend) as call:
        ev = await call.session.notify("x")
        assert await asyncio.wait_for(ev.settled(), 2) == "delivered"
        keys(call.session, "1#")
        await until(lambda: call.session.delegations.get("keypad_1", {}).get("status") == "done")
        assert call.said() == []


async def test_keys_after_a_refusal_are_not_logged():
    agent = Agent(name="a", model=TestModel(responses=["Noted."]))
    with logged() as lines:
        async with Call(agent=agent) as call:
            await call.session.refuse_recording()
            for k in "4929#":
                assert call.session.submit_dtmf(k)
            await until(call.said)
    assert "4929" not in str(lines)


async def test_language_during_the_goodbye_keeps_it():
    async with Call(says, reply_language="es") as call:
        assert await hang_up(call, user(" Adiós.", 1000, 1300), delegation("d1", 1300)) == [True]
        await until(call.said)
        assert await call.session.set_language("ca")
        await asyncio.wait_for(asyncio.shield(call.task), 3)


async def test_event_posted_during_a_transfer_is_undelivered():
    async def transferer(to):
        pass

    async def backend(session, prompt):
        session.transfer_call("+34")
        return "Putting you through."

    async with Call(backend) as call:
        call.session.call_transferer = transferer
        call.model.put(user(" sales", 1000, 1300), delegation("d1", 1300))
        await until(call.said)
        ev = await call.session.notify("x", announce="interrupt")
        await asyncio.wait_for(asyncio.shield(call.task), 3)
        assert ev.state == "undelivered" and len(call.prompts) == 1


async def test_entry_while_a_voice_request_runs_is_answered_aloud():
    async def backend(session, prompt):
        await asyncio.sleep(0.15)
        return "keys" if "Keypad" in prompt else "voice"

    async with Call(backend) as call:
        call.model.put(user(" where is my order", 1000, 1500), delegation("d1", 1500))
        await until(lambda: call.prompts)
        for k in "4521#":
            call.session.submit_dtmf(k)
        await until(lambda: call.said())
        assert call.said() == ["keys"]


async def test_urgent_event_waits_for_the_running_request():
    order = []

    async def backend(session, prompt):
        order.append("start")
        await asyncio.sleep(0.1)
        order.append("end")
        return "x"

    async with Call(backend) as call:
        call.model.put(user(" hi", 1000, 1500), delegation("d1", 1500))
        await until(lambda: call.prompts)
        ev = await call.session.notify("now", announce="interrupt")
        await until(lambda: len(order) == 4)
        assert order == ["start", "end", "start", "end"] and ev.state == "delivered"
