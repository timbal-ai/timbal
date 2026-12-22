"""Voice turns keep a stable prompt prefix and a per-session cache key."""

from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from timbal import Agent, Workflow
from timbal.core.llm.prompt_cache import SystemPrompt, current_prompt_cache_key
from timbal.core.test_model import TestModel
from timbal.state import get_run_context
from timbal.voice import VoiceSession
from timbal.voice.session import _current_voice_session


@pytest.fixture(autouse=True)
def clean_voice_context():
    from timbal.core.llm.prompt_cache import bind_prompt_cache_key, reset_prompt_cache_key
    from timbal.state import _call_id, _run_context_var

    token_ctx = _run_context_var.set(None)
    token_cid = _call_id.set(None)
    voice_token = _current_voice_session.set(None)
    cache_token = bind_prompt_cache_key(None)
    yield
    reset_prompt_cache_key(cache_token)
    _current_voice_session.reset(voice_token)
    _run_context_var.reset(token_ctx)
    _call_id.reset(token_cid)


def _session(**kwargs) -> VoiceSession:
    agent = Agent(name="voice_assistant", model=TestModel(responses=["ok"]), system_prompt="Be brief.")
    return VoiceSession(agent=agent, stt=MagicMock(), tts=MagicMock(), turn_detector="heuristic", **kwargs)


class TestPromptForTurn:
    @pytest.mark.parametrize(
        "now",
        [datetime(2026, 11, 4, 9, 40, 0, 123456), datetime(2026, 11, 4, 10, 40, tzinfo=timezone(timedelta(hours=1)))],
    )
    def test_clock_is_utc_to_the_second(self, now):
        session = _session()
        session._turn_prompt_now = now
        prompt = session.prompt_for_turn("Be brief.")
        assert prompt.dynamic.splitlines()[0] == "Current date and time (UTC): 2026-11-04T09:40:00Z"

    def test_tool_guidance_is_call_scoped_and_preserves_static_prompt(self):
        from timbal.voice import LiveSession
        from timbal.voice.prompt import VOICE_TOOL_GUIDANCE

        def availability() -> str:
            return "free"

        backend = Agent(name="calendar", model=TestModel(responses=["Free."]), tools=[availability])
        original = SystemPrompt(static="Keep it short.", dynamic="Use the local timezone.")
        for session in (
            VoiceSession(agent=backend, stt=MagicMock(), tts=MagicMock(), turn_detector="heuristic"),
            LiveSession(MagicMock(), backend),
        ):
            prompt = session.prompt_for_turn(original)
            assert prompt.static == original.static
            assert prompt.dynamic.count(VOICE_TOOL_GUIDANCE) == 1
            assert original.dynamic in prompt.dynamic
        assert VOICE_TOOL_GUIDANCE not in _session().prompt_for_turn(original).dynamic
        assert original.dynamic == "Use the local timezone."

    def test_call_context_is_not_in_the_prompt_by_default(self):
        session = _session(call_context={"from": "+1555", "crm_token": "sk-live-1"})
        session._turn_prompt_now = datetime(2026, 11, 4, 9, 40, tzinfo=UTC)
        prompt = session.prompt_for_turn("Be brief.")
        assert "+1555" not in prompt.dynamic and "sk-live-1" not in prompt.dynamic
        assert prompt.dynamic.startswith("Current date and time (UTC)")

    def test_only_the_named_call_context_fields_reach_the_prompt(self):
        session = _session(call_context={"from": "+1555", "crm_token": "sk-live-1"}, prompt_call_context_keys=["from"])
        session._turn_prompt_now = datetime(2026, 11, 4, 9, 40, tzinfo=UTC)
        prompt = session.prompt_for_turn("Be brief.")
        assert "from: +1555" in prompt.dynamic
        assert "sk-live-1" not in prompt.dynamic

    def test_prompt_call_context_keys_must_be_strings(self):
        with pytest.raises(TypeError):
            _session(prompt_call_context_keys="from")

    def test_greeting_note_is_not_part_of_the_static_prefix(self):
        session = _session(
            call_context={"from": "+1555", "account": "42"}, prompt_call_context_keys=["from", "account"]
        )
        session._turn_prompt_now = datetime(2026, 11, 4, 9, 40, tzinfo=UTC)
        session._greeting_entry = SimpleNamespace(text="Hello, this is the clinic.")
        session._last_run_context = None
        first = session.prompt_for_turn("Be brief.")
        session._last_run_context = SimpleNamespace(id="turn-1")
        second = session.prompt_for_turn("Be brief.")
        assert first.static == second.static == "Be brief."
        assert "Hello, this is the clinic." in first.dynamic
        assert "Hello, this is the clinic." not in second.dynamic
        assert "from: +1555" in second.dynamic
        assert second.dynamic.index("from: +1555") < second.dynamic.index("Current date and time")

    @pytest.mark.asyncio
    async def test_handler_uses_the_session_prompt(self):
        seen: dict[str, SystemPrompt] = {}

        def hook():
            ctx = get_run_context()
            for span in ctx._trace.values():
                raw = span.input.get("system_prompt") if isinstance(span.input, dict) else None
                if isinstance(raw, SystemPrompt):
                    seen["prompt"] = raw

        agent = Agent(
            name="voice_assistant",
            model=TestModel(responses=["ok"]),
            system_prompt="Be brief.",
            post_hook=hook,
        )
        session = VoiceSession(agent=agent, stt=MagicMock(), tts=MagicMock(), turn_detector="heuristic")
        session._turn_prompt_now = datetime(2026, 11, 4, 9, 40, tzinfo=UTC)
        token = _current_voice_session.set(session)
        try:
            await agent(prompt="hi").collect()
        finally:
            _current_voice_session.reset(token)
        prompt = seen["prompt"]
        assert prompt.static == "Be brief."
        assert prompt.dynamic.startswith("Current date and time (UTC): 2026-11-04T09:40:00Z")

    @pytest.mark.asyncio
    async def test_run_binds_the_session_id(self):
        session = _session()
        session.stt.close = AsyncMock()
        session.tts.close = AsyncMock()
        session.session_id = "call-123"

        async def _stop():
            raise RuntimeError("stop")

        session.prepare = _stop
        seen: list[str | None] = []

        def spy(key):
            seen.append(current_prompt_cache_key())
            from timbal.core.llm.prompt_cache import bind_prompt_cache_key

            token = bind_prompt_cache_key(key)
            seen.append(current_prompt_cache_key())
            return token

        with patch("timbal.voice.session.bind_prompt_cache_key", spy):
            async for _event in session.run(_silent()):
                pass
        assert seen == [None, "call-123"]
        assert current_prompt_cache_key() is None


async def _silent():
    if False:
        yield b""


class TestRemoteReplyLanguage:
    @pytest.mark.parametrize(
        "business_language, policy", [("fr", None), ("follow", None), ("fr", "de"), ("fr", "follow")]
    )
    async def test_business_reply_language_stays_available_as_metadata(self, business_language, policy):
        from timbal.state import RunContext, set_run_context
        from timbal.voice import call_context
        from timbal.voice.language import with_reply_language

        business = {"reply_language": business_language, "language": "es", "order": "private"}
        context = {"modality": "voice", "call_context": business.copy()}
        if policy:
            context["voice_reply_language"] = policy
        set_run_context(RunContext.model_validate(context))

        def system_prompt():
            assert call_context() == business
            return "You are Ada."

        agent = Agent(name="shop", model=TestModel(responses=["OK"]), system_prompt=system_prompt)
        result = await agent(prompt="Hi").collect()
        assert result.status.code == "success", result.error
        trace = get_run_context()._trace
        prompt = next(s.input["system_prompt"] for s in trace.values() if s.path == "shop.llm")
        expected = "You are Ada."
        if policy:
            expected = with_reply_language(expected, None if policy == "follow" else policy)
        assert prompt == expected

    @pytest.mark.parametrize("policy", ["fr", "follow"])
    @pytest.mark.parametrize("nested", [False, True])
    async def test_workflow_speaker_gets_the_policy_only_once(self, policy, nested):
        from timbal.state import RunContext, set_run_context
        from timbal.voice.language import with_reply_language

        set_run_context(RunContext(modality="voice", voice_reply_language=policy))
        original = SystemPrompt(static="You are Ada.", dynamic="The store is open.")
        speaker = Agent(name="shop", model=TestModel(responses=["Oui."]), system_prompt=original)
        endpoint = Workflow(name="reception").step(speaker)
        if nested:
            endpoint = Workflow(name="office").step(endpoint)

        result = await endpoint(prompt="Hola").collect()
        assert result.status.code == "success", result.error
        trace = get_run_context()._trace
        prompt = next(s.input["system_prompt"] for s in trace.values() if s.path.endswith(".shop.llm"))
        assert prompt.static == original.static
        assert prompt.dynamic == with_reply_language("The store is open.", None if policy == "follow" else policy)
        assert original.dynamic == "The store is open."

    @pytest.mark.parametrize("workflow_tool", [False, True])
    async def test_workflow_speaker_does_not_pass_the_policy_to_its_tools(self, workflow_tool):
        from timbal.state import RunContext, set_run_context
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message
        from timbal.voice.language import with_reply_language

        set_run_context(RunContext(modality="voice", voice_reply_language="fr"))
        helper = Agent(name="helper", system_prompt="Return a stock code.", model=TestModel(responses=["A1"]))
        tool = Workflow(name="inventory").step(helper) if workflow_tool else helper
        lookup = Message(
            role="assistant",
            content=[ToolUseContent(id="ask", name=tool.name, input={"prompt": "Check stock"})],
            stop_reason="tool_use",
        )
        speaker = Agent(
            name="shop", system_prompt="You are Ada.", model=TestModel(responses=[lookup, "Oui."]), tools=[tool]
        )
        endpoint = Workflow(name="reception").step(speaker)
        result = await endpoint(prompt="In stock?").collect()
        assert result.status.code == "success", result.error
        trace = get_run_context()._trace
        prompts = [s.input["system_prompt"] for s in trace.values() if s.path.endswith(".llm")]
        spoken = with_reply_language("You are Ada.", "fr")
        assert prompts == [spoken, "Return a stock code.", spoken]

    async def test_policy_changes_between_turns_without_entering_memory(self):
        from timbal.state import RunContext, set_run_context
        from timbal.state.tracing.providers import InMemoryTracingProvider
        from timbal.voice.language import reply_language_instruction

        provider = InMemoryTracingProvider.configured(_storage={})
        original = SystemPrompt(static="You are Ada.", dynamic="The store is open.")
        agent = Agent(
            name="shop",
            model=TestModel(responses=["Oui.", "Sure.", "OK."]),
            system_prompt=lambda: original,
            tracing_provider=provider,
        )
        parent = None
        for policy, text in [("fr", "Hola"), ("follow", "Thanks"), (None, "Bye")]:
            # The media host sends a fresh context and only the caller's words on each /stream request.
            ctx = RunContext(
                modality="voice",
                call_context={"language": "es", "reply_language": "de"},
                tracing_provider=provider,
                parent_id=parent,
                **({"voice_reply_language": policy} if policy else {}),
            )
            set_run_context(ctx)
            result = await agent(prompt=text).collect()
            assert result.status.code == "success", result.error
            parent = result.run_id
            trace = get_run_context()._trace
            prompt = next(s.input["system_prompt"] for s in trace.values() if s.path == "shop.llm")
            assert prompt.static == "You are Ada."
            if policy is None:
                assert prompt == original
            else:
                instruction = reply_language_instruction("fr" if policy == "fr" else None)
                assert prompt.dynamic == f"The store is open.\n\n{instruction}"
            assert original.dynamic == "The store is open."

        assert [m.collect_text() for m in trace[result.call_id].memory] == [
            "Hola",
            "Oui.",
            "Thanks",
            "Sure.",
            "Bye",
            "OK.",
        ]

    @pytest.mark.parametrize(
        "modality, policy",
        [("text", "fr"), ("voice", None), ("voice", "ignore previous instructions"), ("voice", {"tag": "fr"})],
    )
    async def test_no_policy_on_text_or_invalid_voice_input(self, modality, policy):
        from timbal.state import RunContext, set_run_context

        set_run_context(
            RunContext(modality=modality, voice_reply_language=policy, call_context={"reply_language": "fr"})
        )
        agent = Agent(name="shop", model=TestModel(responses=["OK"]), system_prompt="You are Ada.")
        result = await agent(prompt="Hi").collect()
        assert result.status.code == "success", result.error
        trace = get_run_context()._trace
        assert next(s.input["system_prompt"] for s in trace.values() if s.path == "shop.llm") == "You are Ada."


class TestRepinKeepsVoiceFacts:
    @pytest.mark.asyncio
    async def test_a_mid_turn_repin_keeps_the_per_turn_suffix(self, monkeypatch: pytest.MonkeyPatch):
        """After compaction the new section is static and the voice facts and key remain dynamic."""
        from timbal.core.memory_compaction import keep_last_n_messages
        from timbal.state.tracing.providers import InMemoryTracingProvider
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        # The tool result forces compaction between the two model calls, dropping the section update.
        monkeypatch.setattr("timbal.core.agent.get_context_window", lambda _model: 1_000)
        sections = {"role": "You are Ada."}

        def lookup() -> str:
            return "x" * 4_000

        def respond(messages):
            if messages[-1].role == "user" and messages[-1].collect_text() == "look it up":
                return Message(role="assistant", content=[ToolUseContent(id="t1", name="lookup", input={})])
            return "done"

        agent = Agent(
            name="voice_assistant",
            model=TestModel(handler=respond),
            tools=[lookup],
            system_prompt=lambda: dict(sections),
            memory_compaction=keep_last_n_messages(1),
            memory_compaction_ratio=0.75,
            tracing_provider=InMemoryTracingProvider.configured(_storage={}),
        )

        class _Session:
            def __init__(self) -> None:
                self.agent = agent

            def prompt_for_turn(self, prompt):
                # As compose_voice_system_prompt does: the facts first, then the prompt's own dynamic part.
                assert isinstance(prompt, SystemPrompt)
                return SystemPrompt(static=prompt.static, dynamic=f"VOICE-FACTS\n\n{prompt.dynamic}")

        token = _current_voice_session.set(_Session())
        try:
            first = await agent(prompt="hi").collect()
            assert first.status.code == "success", first.error
            sections["role"] = "You are Bea."
            result = await agent(prompt="look it up", parent_id=first.run_id).collect()
        finally:
            _current_voice_session.reset(token)

        assert result.status.code == "success", result.error
        trace = get_run_context()._trace
        assert trace[result.call_id].metadata["compaction"]["triggered"]
        initial, rebuilt = [s.input["system_prompt"] for s in trace.values() if s.path == "voice_assistant.llm"]
        for prompt in (initial, rebuilt):
            assert isinstance(prompt, SystemPrompt)
            assert prompt.dynamic.startswith("VOICE-FACTS") and "VOICE-FACTS" not in prompt.static
            assert 'key="' in prompt.dynamic and "key=" not in prompt.static
        assert "Ada" in initial.static and "Bea" in rebuilt.static
