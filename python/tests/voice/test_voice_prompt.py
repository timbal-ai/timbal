"""Voice turns keep a stable prompt prefix and a per-session cache key."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from timbal import Agent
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


class TestRepinKeepsVoiceFacts:
    @pytest.mark.asyncio
    async def test_a_mid_turn_repin_keeps_the_per_turn_suffix(self, monkeypatch: pytest.MonkeyPatch):
        """A compaction inside the turn re-pins the sections: the calls after it keep the voice facts, and the
        pin's key note, after the sections."""
        from timbal.core.agent import Agent as AgentCls
        from timbal.core.memory_compaction import keep_last_n_messages
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        def lookup(x: str) -> str:
            return "ok"

        model = TestModel(
            responses=[
                Message(role="assistant", content=[ToolUseContent(id="t1", name="lookup", input={"x": "a"})]),
                "done",
            ]
        )
        agent = Agent(
            name="voice_assistant",
            model=model,
            tools=[lookup],
            system_prompt={"role": "You are Ada."},
            memory_compaction=keep_last_n_messages(2),
        )

        class _Session:
            def __init__(self) -> None:
                self.agent = agent

            def prompt_for_turn(self, prompt):
                # As compose_voice_system_prompt does: the facts first, then the prompt's own dynamic part.
                assert isinstance(prompt, SystemPrompt)
                return SystemPrompt(static=prompt.static, dynamic=f"VOICE-FACTS\n\n{prompt.dynamic}")

        seen: list = []
        llm_cls = type(agent._llm)
        original = llm_cls._stream

        def spy(self, *args, **kwargs):
            if self is agent._llm:  # the LLM is a Tool, like the lookup tool
                seen.append(kwargs.get("system_prompt"))
            return original(self, *args, **kwargs)

        async def boundary(self, span, run_context, prepared):
            span.memory = list(span.memory)  # a compaction rewrote the history
            return prepared

        monkeypatch.setattr(llm_cls, "_stream", spy)
        monkeypatch.setattr(AgentCls, "_compaction_boundary", boundary)
        # The compaction took an update note: the sections are pinned again.
        monkeypatch.setattr(AgentCls, "_repin_if_untold", lambda self, state, sections, span, rc: state)

        token = _current_voice_session.set(_Session())
        try:
            result = await agent(prompt="hi").collect()
        finally:
            _current_voice_session.reset(token)

        assert result.status.code == "success", result.error
        assert len(seen) >= 2
        assert all(isinstance(prompt, SystemPrompt) and prompt.dynamic.startswith("VOICE-FACTS") for prompt in seen), seen
        assert all('key="' in prompt.dynamic and "key=" not in prompt.static for prompt in seen), seen
