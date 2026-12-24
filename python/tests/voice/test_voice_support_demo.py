"""The local Norte Market demo: simulated shop, real voice config shape."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("voice_support_demo", ROOT / "examples" / "voice_support_demo.py")
assert _SPEC and _SPEC.loader
demo = importlib.util.module_from_spec(_SPEC)
sys.modules["voice_support_demo"] = demo
_SPEC.loader.exec_module(demo)


def _use(session_id: str):
    from timbal.voice.session import _current_voice_session

    class _Session:
        pass

    holder = _Session()
    holder.session_id = session_id
    return _current_voice_session.set(holder)


@pytest.fixture(autouse=True)
def _clean_store():
    demo.reset_demo_store()
    yield
    demo.reset_demo_store()


def test_a_long_first_sentence_can_start_at_the_comma() -> None:
    from timbal.voice.session import _flush_segment

    early = "Claro, Norte Market vende en tienda y en línea, y"
    whole = early + " si quiere también puedo ayudarle a revisar un pedido o un envío."
    cut = _flush_segment(early, first_segment=True, first_flush_min_words=4)
    assert cut == "Claro, Norte Market vende en tienda y en línea, "
    assert _flush_segment(early, first_segment=True, first_flush_min_words=None) is None
    assert _flush_segment(whole, first_segment=True, first_flush_min_words=None) == whole


def test_english_agent_pins_english_on_the_same_voice_block() -> None:
    spec = importlib.util.spec_from_file_location(
        "voice_support_demo_en", ROOT / "examples" / "voice_support_demo_en.py"
    )
    assert spec and spec.loader
    en = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(en)
    cfg = en.voice_config
    assert cfg["language"] == "en"
    assert "reply_language" not in cfg
    assert cfg["filler"]["message"] == "One moment."
    spanish = demo.demo_voice_config()
    for key in (
        "speculative_generation",
        "ignore_backchannels",
        "max_tts_pause_secs",
        "first_flush_min_words",
        "hangup_grace_secs",
        "entity_patience",
    ):
        assert cfg[key] == spanish[key], key
    assert [tool.name for tool in en.agent.tools] == [tool.name for tool in demo.agent.tools]
    assert all(tool.description for tool in en.agent.tools)
    assert "# Guardrails" in en.agent.system_prompt
    assert "Do not say goodbye unless you are calling end_call." in en.agent.system_prompt


def test_config_is_spanish_hint_and_follow_reply() -> None:
    cfg = demo.demo_voice_config("openai/gpt-5.4-mini")
    assert cfg["language"] == "es"
    assert cfg["reply_language"] == "follow"
    assert cfg["entity_patience"] is True
    assert cfg["digit_readback_lengths"] == [9]
    assert cfg["hangup_grace_secs"] == 1.2
    assert cfg["filler"]["message"] == "Un momento."
    assert cfg["speculative_generation"]["enabled"] is True
    assert cfg["speculative_generation"]["preemptive_tts"] is True
    assert cfg["first_flush_min_words"] == 4
    prompt = demo.agent.system_prompt
    assert "Do not speak a farewell unless you are calling end_call." in prompt
    assert "telling you to continue" in prompt
    assert "vámonos" not in prompt
    other = demo.demo_voice_config("openai/gpt-5-mini")
    assert other["speculative_generation"]["enabled"] is False
    assert "voice" not in cfg
    names = [tool.name for tool in demo.agent.tools]
    assert names == [
        "lookup_order",
        "lookup_customer",
        "track_shipment",
        "stage_delivery_change",
        "stage_support_ticket",
        "apply_pending",
        "cancel_pending",
        "end_call",
    ]
    for tool in demo.agent.tools:
        assert (tool.handler.__doc__ or "").strip()
        schema = tool.params_model.model_json_schema()
        assert schema["type"] == "object"
    order_schema = demo.agent.tools[0].params_model.model_json_schema()
    assert "order_id" in order_schema["properties"]
    assert "order_id" in order_schema["required"]


@pytest.mark.parametrize("spoken", ["mil u", "Mil UNO.", "one thousand one", "one thousand and one"])
def test_demo_recognizes_exact_spoken_order_ids(spoken: str) -> None:
    assert demo._norm_id(spoken) == "1001"
    assert demo._norm_id("On és la comanda mil dos.") == "On és la comanda mil dos."
    assert demo._norm_id("Milú") == "Milú"


async def test_spoken_order_id_still_needs_a_real_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr(demo, "FAST_SECS", 0)
    async with asyncio.timeout(5):
        assert "Ana Ruiz" in await demo.lookup_order("mil uno")
        assert "No simulated order 1004" in await demo.lookup_order("Mil quatre.")


async def test_unknown_slow_and_retry_stay_inside_one_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "SLOW_SECS", 0)
    monkeypatch.setattr(demo, "FAST_SECS", 0)
    token = _use("call-a")
    try:
        assert "No simulated order 9999" in await demo.lookup_order("9999")
        assert "Ana Ruiz" in await demo.lookup_order("1001")
        failed = await demo.lookup_order("4040")
        assert "failed" in failed
        recovered = await demo.lookup_order("4040")
        assert "Pol Serra" in recovered
        assert "NM1001" in await demo.track_shipment("1001")
        assert "Ana Ruiz" in await demo.lookup_customer("ana ruiz")
        assert "No simulated customer" in await demo.lookup_customer("nobody")
    finally:
        from timbal.voice.session import _current_voice_session

        _current_voice_session.reset(token)


async def test_writes_wait_for_apply_and_do_not_cross_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "FAST_SECS", 0)
    from timbal.voice.session import _current_voice_session

    first = _use("call-a")
    try:
        assert "Nothing is staged" in await demo.apply_pending()
        staged = await demo.stage_delivery_change("1001", "Ring twice")
        assert "not saved" in staged
        assert "Leave it with the neighbour" in await demo.lookup_order("1001")
        saved = await demo.apply_pending()
        assert "Saved in this call only" in saved
        assert "Ring twice" in await demo.lookup_order("1001")
        ticket = await demo.stage_support_ticket("1003", "Box arrived open")
        assert "not opened" in ticket
        await demo.cancel_pending()
        assert demo._bag()["tickets"] == []
    finally:
        _current_voice_session.reset(first)

    second = _use("call-b")
    try:
        assert "Leave it with the neighbour" in await demo.lookup_order("1001")
        assert "Nothing is staged" in await demo.apply_pending()
    finally:
        _current_voice_session.reset(second)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Take down my phone number. 061. 234. 567.",
            "Your phone number is zero six one, two three four, five six seven. Is that correct?",
        ),
        (
            "Apunta mi teléfono: 661. Dos, nueve, cero. 735.",
            "Tu número de teléfono es seis seis uno, dos nueve cero, siete tres cinco. ¿Es correcto?",
        ),
        (
            "Apunta el meu telèfon. Sis u dos, tres quatre cinc, tres quatre cinc.",
            "El teu número de telèfon és sis u dos, tres quatre cinc, tres quatre cinc. És correcte?",
        ),
    ],
)
def test_phone_reply_keeps_each_digit_in_the_callers_language(text: str, expected: str) -> None:
    assert demo._phone_reply(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "612345678",
        "Order 612345678",
        "My phone number is 612345678 extension 12",
        "My phone number is 612345678. Cancel my order.",
        "Apunta mi teléfono: 612345678. Perdón, cambia el último dígito por un nueve.",
        "Apunta el meu telèfon: +34 612345678.",
        "Apunta mi teléfono: 612\n345678",
        "My phone number is 612345678 or 654321098",
    ],
)
def test_phone_reply_leaves_other_requests_to_the_agent(text: str) -> None:
    assert demo._phone_reply(text) is None


@pytest.mark.parametrize("body", ["6- 612. 345. 678", "Se- 612. 345. 678", "612345"])
def test_phone_reply_asks_for_new_digits_without_repairing_uncertain_input(body: str) -> None:
    question = demo._phone_reply(f"Apunta mi teléfono: {body}")
    assert question == "¿Puedes repetir las nueve cifras del teléfono?"
    assert (
        demo._phone_reply("987654321", question)
        == "Tu número de teléfono es nueve ocho siete, seis cinco cuatro, tres dos uno. ¿Es correcto?"
    )
    assert demo._phone_reply("987654321", question[:-1]) is None


def test_phone_reply_does_not_repeat_a_question_for_the_tail_of_a_split_turn() -> None:
    question = demo._phone_reply("Take down my phone number, 612- 345")
    assert question == "Could you repeat all nine digits of your phone number?"
    assert demo._phone_reply("678.", question) is None
    assert demo._phone_reply("612 345 678.", question) == demo._phone_reply("My phone number is 612345678")


async def test_phone_route_leaves_a_call_the_platform_runs_alone() -> None:
    from timbal.core.test_model import TestModel
    from timbal.state import set_run_context
    from timbal.state.context import RunContext
    from timbal.types.message import Message

    set_run_context(RunContext(call_control={"url": "https://api.example.com/calls/c1", "token": "t"}))
    agent = demo._PhoneSupport(name="shop", model=TestModel(responses=["Normal reply."]))
    output = await agent(prompt=Message.validate("Where is my order?")).collect()
    assert output.status.code == "success" and output.output.collect_text() == "Normal reply."


@pytest.mark.parametrize("case", ["dictation", "pending", "uncommitted", "other"])
async def test_phone_route_is_local_only_on_a_clean_phone_turn(case: str) -> None:
    import asyncio

    from timbal.core.test_model import TestModel
    from timbal.voice import VoiceSession
    from timbal.voice.events import TranscriptEntry
    from timbal.voice.session import _current_voice_session

    from .test_session import MockSTT, StreamingMockTTS

    model = TestModel(responses=["Normal reply."])
    agent = demo._PhoneSupport(name="shop", model=model)
    tts = StreamingMockTTS()
    session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
    token = _current_voice_session.set(session)
    try:
        if case == "pending":
            demo._bag()["pending"] = {"kind": "delivery"}
        text = "Apunta el meu telèfon: sis u dos, tres quatre cinc, sis set vuit."
        if case == "other":
            text = "Where is my order?"
        if case != "uncommitted":
            session._transcript.append(TranscriptEntry(role="user", text=text))
        await asyncio.wait_for(session._run_turn(text), timeout=5)
        expected = demo._phone_reply(text) if case == "dictation" else "Normal reply."
        assert "".join(tts.streams[0].fed) == expected
        assert session.transcript[-1].text == expected
        assert model.call_count == int(case != "dictation")
        assert bool(demo._bag()["pending"]) == (case == "pending")
    finally:
        _current_voice_session.reset(token)
