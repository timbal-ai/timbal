"""End-to-end streaming guardrail tests with real DeltaEvents.

These drive the agent's actual delta handling — in-flight scrubbing with holdback
windows, per-content-block scrubbers, tail flushing, buffer-until-verdict, retry
clearing — through a model that streams like a real provider.
"""

import pytest
from timbal import Agent
from timbal.guardrails import DetectPII, GuardrailStage, Verdict, guardrail
from timbal.types.events import DeltaEvent, GuardrailEvent, OutputEvent
from timbal.types.events.delta import TextDelta, ThinkingDelta

from .conftest import StreamingTestModel, text_stream, thinking_stream, tool_use_item

SSN_TEXT = "the customer ssn is 123-45-6789 and that is all"


def _text_deltas(events, path_suffix=".llm"):
    return [
        e.item.text_delta
        for e in events
        if isinstance(e, DeltaEvent) and isinstance(e.item, TextDelta) and e.path.endswith(path_suffix)
    ]


def _thinking_deltas(events):
    return [e.item.thinking_delta for e in events if isinstance(e, DeltaEvent) and isinstance(e.item, ThinkingDelta)]


def _final(events):
    return next(e for e in reversed(events) if isinstance(e, OutputEvent))


class TestPassthroughControl:
    @pytest.mark.asyncio
    async def test_no_guardrails_streams_unmodified(self):
        agent = Agent(name="a", model=StreamingTestModel([text_stream(SSN_TEXT)]), tools=[])
        events = [e async for e in agent(prompt="go")]
        assert "".join(_text_deltas(events)) == SSN_TEXT
        assert _final(events).output.collect_text() == SSN_TEXT


class TestTransformMode:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("buffered", [False, True])
    async def test_scrub_text_in_block_starts_and_same_id_for_thinking(self, buffered):
        from timbal.types.events.delta import Text, Thinking

        script = [
            Thinking(id="1", thinking="private 123-"),
            Text(id="1", text="answer 123-45-6789"),
            ThinkingDelta(id="1", thinking_delta="45-6789"),
            TextDelta(id="1", text_delta=" ok"),
        ]
        rails = [DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])]
        if buffered:
            rails.append(guardrail(lambda _text: True, stages=["model_output"], name="allow"))
        agent = Agent(name="bot", model=StreamingTestModel([script]), guardrails=rails)
        events = [event async for event in agent(prompt="go")]
        items = [e.item for e in events if isinstance(e, DeltaEvent)]
        assert isinstance(items[0], Thinking) and isinstance(items[1], Text)
        assert (
            "".join(getattr(i, i.type) for i in items if isinstance(i, Text | TextDelta)) == "answer [REDACTED_SSN] ok"
        )
        assert (
            "".join(getattr(i, i.type) for i in items if isinstance(i, Thinking | ThinkingDelta))
            == "private [REDACTED_SSN]"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("buffered", [False, True])
    async def test_redact_before_the_last_window_in_text_and_thinking(self, buffered):
        rail = DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])
        rails = [rail]
        if buffered:
            rails.append(guardrail(lambda _text: True, stages=["model_output"], name="allow"))
        raw = "sample  " * 64 + "abc 123-45-6789 and " + "sample  " * 64 + "end"
        expected = rail.scrub(raw)
        script = [*thinking_stream(raw, chunk_size=5), *text_stream(raw, chunk_size=8)]
        agent = Agent(name="bot", model=StreamingTestModel([script]), guardrails=rails)
        events = [event async for event in agent(prompt="go")]
        assert _final(events).output.collect_text() == expected
        assert "".join(_text_deltas(events)) == expected
        assert "".join(_thinking_deltas(events)) == expected

    @pytest.mark.asyncio
    async def test_replay_uses_the_checked_replacement_across_text_blocks(self):
        def replace(text):
            return text.replace("classified", "public")

        script = [*text_stream("classi"), *text_stream("fied report", block_id="t2")]
        agent = Agent(
            name="bot",
            model=StreamingTestModel([script]),
            guardrails=[guardrail(replace, stages=["model_output"], action="redact", name="replace")],
        )
        events = [event async for event in agent(prompt="go")]
        assert _final(events).output.collect_text() == "public report"
        assert "".join(_text_deltas(events)) == "public report"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("buffered", [False, True])
    @pytest.mark.parametrize("intermediate", [False, True])
    async def test_redact_across_text_ids_in_stream_and_history(self, buffered, intermediate):
        from timbal.state import get_run_context
        from timbal.types.events.delta import Text

        rails = [DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, types=["ssn"])]
        if buffered:
            rails.append(guardrail(lambda _text: True, stages=["model_output"], name="allow"))
        script = [
            Text(id="t1", text="before 123-"),
            *thinking_stream("separate", block_id="t1"),
            *text_stream("45-", block_id="t2"),
            *text_stream("6789 after", block_id="t3"),
        ]
        scripts = [script]
        if intermediate:
            script.append(tool_use_item("lookup", {"q": "x"}))
            scripts.append(text_stream("done"))

        def lookup(q: str) -> str:
            return q

        agent = Agent(name="bot", model=StreamingTestModel(scripts), tools=[lookup], guardrails=rails)
        events = [e async for e in agent(prompt="go")]
        items = [e.item for e in events if isinstance(e, DeltaEvent) and isinstance(e.item, Text | TextDelta)]
        expected = "before [REDACTED_SSN] after"
        assert "".join(getattr(i, i.type) for i in items) == expected + ("done" if intermediate else "")
        assert "".join(_thinking_deltas(events)) == "separate"
        out = _final(events)
        assert out.status.code == "success"
        root = get_run_context()._trace[out.call_id]
        assert root._memory_dump[1]["content"][0]["text"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("start", [True, False])
    async def test_held_text_keeps_its_order_and_block_id(self, start):
        from timbal.types.events.delta import Text

        first = Text(id="t1", text="abc ") if start else TextDelta(id="t1", text_delta="abc ")
        script = [first, *text_stream("x" * 500, block_id="t2"), *text_stream(" end", block_id="t3")]
        agent = Agent(name="bot", model=StreamingTestModel([script]), guardrails=[DetectPII(types=["ssn"])])
        events = [e async for e in agent(prompt="go")]
        items = [e.item for e in events if isinstance(e, DeltaEvent) and isinstance(e.item, Text | TextDelta)]
        if start:
            assert isinstance(items[0], Text) and items[0].id == "t1"
        assert "".join(getattr(i, i.type) for i in items) == "abc " + "x" * 500 + " end"
        for block, expected in (("t1", "abc "), ("t2", "x" * 500), ("t3", " end")):
            assert "".join(getattr(i, i.type) for i in items if i.id == block) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("redaction", ["placeholder", "mask", "hash"])
    async def test_replacement_across_blocks_keeps_following_clean_text_on_its_own_id(self, redaction):
        from timbal.guardrails import KeywordGuard
        from timbal.guardrails.apply import message_text

        rail = DetectPII(types=["ssn"], redaction=redaction, scrub_window=16)
        keyword = KeywordGuard(banned=["hide"], action="redact", scrub_window=8)
        parts = ["hide " + "abc " * 25 + "123-", "45-", "6789 and ", "xyz " * 50]
        script = [item for i, part in enumerate(parts) for item in text_stream(part, block_id=str(i), chunk_size=5)]
        bot = Agent(name="bot", model=StreamingTestModel([script]), guardrails=[rail, keyword])
        events = [event async for event in bot(prompt="go")]
        items = [e.item for e in events if isinstance(e, DeltaEvent) and isinstance(e.item, TextDelta)]
        expected = keyword.scrub(rail.scrub("".join(parts)))
        assert "".join(item.text_delta for item in items) == message_text(_final(events).output) == expected
        assert "".join(item.text_delta for item in items if item.id == "2") == " and "
        assert "".join(item.text_delta for item in items if item.id == "3") == parts[-1]

    @pytest.mark.asyncio
    async def test_pattern_split_across_chunks_is_scrubbed_in_flight(self):
        """chunk_size=7 splits the SSN across multiple deltas — the holdback window
        must reassemble and scrub it before any chunk escapes."""
        agent = Agent(
            name="a",
            model=StreamingTestModel([text_stream(SSN_TEXT, chunk_size=7)]),
            tools=[],
            guardrails=[DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])],
        )
        events = [e async for e in agent(prompt="go")]
        streamed = "".join(_text_deltas(events))
        assert "123-45-6789" not in streamed
        assert "[REDACTED_SSN]" in streamed

    @pytest.mark.asyncio
    async def test_streamed_text_equals_final_text(self):
        """Deltas (including the tail flush) must reassemble into exactly the stored,
        scrubbed message — no dropped or duplicated characters."""
        agent = Agent(
            name="a",
            model=StreamingTestModel([text_stream(SSN_TEXT, chunk_size=5)]),
            tools=[],
            guardrails=[DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])],
        )
        events = [e async for e in agent(prompt="go")]
        assert "".join(_text_deltas(events)) == _final(events).output.collect_text()

    @pytest.mark.asyncio
    async def test_clean_stream_passes_through_completely(self):
        clean = "nothing sensitive in here at all, just a normal answer"
        agent = Agent(
            name="a",
            model=StreamingTestModel([text_stream(clean, chunk_size=9)]),
            tools=[],
            guardrails=["pii:redact"],
        )
        events = [e async for e in agent(prompt="go")]
        assert "".join(_text_deltas(events)) == clean

    @pytest.mark.asyncio
    async def test_thinking_deltas_scrubbed_with_separate_block_scrubbers(self):
        """Thinking and text stream as separate content blocks — each gets its own
        holdback buffer, so scrubbing one never stitches content into the other."""
        script = [
            *thinking_stream("note: ssn 123-45-6789 must stay hidden", chunk_size=6),
            *text_stream("I cannot share that information.", chunk_size=6),
        ]
        agent = Agent(
            name="a",
            model=StreamingTestModel([script]),
            tools=[],
            guardrails=[DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])],
        )
        events = [e async for e in agent(prompt="go")]
        thinking = "".join(_thinking_deltas(events))
        assert "123-45-6789" not in thinking
        assert "[REDACTED_SSN]" in thinking
        text = "".join(_text_deltas(events))
        assert text == "I cannot share that information."
        # the stored message's thinking block is scrubbed too
        final = _final(events)
        thinking_blocks = [c for c in final.output.content if getattr(c, "type", "") == "thinking"]
        assert "[REDACTED_SSN]" in thinking_blocks[0].thinking

    @pytest.mark.asyncio
    async def test_intermediate_tool_call_stream_is_scrubbed(self):
        """Transform mode scrubs the tool-calling step's prose too — memory must match
        the scrubbed deltas that already went out."""
        calls = []

        def lookup(q: str) -> str:
            calls.append(q)
            return "found it"

        scripts = [
            [
                *text_stream("checking ssn 123-45-6789 in the system", chunk_size=6),
                tool_use_item("lookup", {"q": "x"}),
            ],
            text_stream("done, no sensitive data shared"),
        ]
        agent = Agent(
            name="a",
            model=StreamingTestModel(scripts),
            tools=[lookup],
            guardrails=[DetectPII(stages={GuardrailStage.MODEL_OUTPUT}, action="redact", types=["ssn"])],
        )
        events = [e async for e in agent(prompt="go")]
        assert _final(events).status.code == "success"
        assert calls == ["x"], "the tool call must still execute"
        streamed = "".join(_text_deltas(events))
        assert "123-45-6789" not in streamed


class TestBufferUntilVerdict:
    def _blocking_agent(self, scripts, **agent_kwargs):
        return Agent(
            name="a",
            model=StreamingTestModel(scripts),
            tools=[],
            guardrails=[
                guardrail(
                    lambda t: Verdict.block("forbidden content") if "FORBIDDEN" in t else True,
                    stages=["model_output"],
                    name="forbidden",
                )
            ],
            **agent_kwargs,
        )

    @pytest.mark.asyncio
    async def test_blocked_response_leaks_zero_deltas(self):
        agent = self._blocking_agent([text_stream("this contains FORBIDDEN material", chunk_size=6)])
        events = [e async for e in agent(prompt="go")]
        assert _text_deltas(events) == [], "buffer mode must withhold every chunk of a blocked response"
        final = _final(events)
        assert final.status.code == "blocked"
        assert final.output.collect_text() == "The response was withheld by a content policy."
        assert any(isinstance(e, GuardrailEvent) and e.action == "block" for e in events)

    @pytest.mark.asyncio
    async def test_allowed_response_replays_deltas_in_order_before_output(self):
        clean = "perfectly acceptable answer streaming through"
        agent = self._blocking_agent([text_stream(clean, chunk_size=8)])
        events = [e async for e in agent(prompt="go")]
        assert "".join(_text_deltas(events)) == clean
        # deltas replay before the final OutputEvent
        last_delta_idx = max(i for i, e in enumerate(events) if isinstance(e, DeltaEvent))
        final_idx = events.index(_final(events))
        assert last_delta_idx < final_idx

    @pytest.mark.asyncio
    async def test_retry_drops_rejected_draft_deltas_entirely(self):
        def no_pineapple(text):
            return Verdict.retry("No pineapple.") if "pineapple" in text else True

        model = StreamingTestModel(
            [
                text_stream("try pizza with pineapple today", chunk_size=6),
                text_stream("try pizza with mushrooms today", chunk_size=6),
            ]
        )
        agent = Agent(
            name="a",
            model=model,
            tools=[],
            guardrails=[guardrail(no_pineapple, stages=["model_output"], name="no_pineapple")],
        )
        events = [e async for e in agent(prompt="go")]
        streamed = "".join(_text_deltas(events))
        assert "pineapple" not in streamed, "the rejected draft must never reach the stream"
        assert streamed == "try pizza with mushrooms today"
        assert model.call_count == 2
        assert _final(events).status.code == "success"

    @pytest.mark.asyncio
    async def test_thinking_deltas_are_withheld_too(self):
        script = [
            *thinking_stream("planning FORBIDDEN reveal", chunk_size=6),
            *text_stream("this contains FORBIDDEN material", chunk_size=6),
        ]
        agent = self._blocking_agent([script])
        events = [e async for e in agent(prompt="go")]
        assert _thinking_deltas(events) == []
        assert _text_deltas(events) == []
        assert _final(events).status.code == "blocked"


class TestModelStepStreaming:
    @pytest.mark.asyncio
    async def test_step_block_on_intermediate_withholds_its_stream(self):
        def lookup(q: str) -> str:  # noqa: ARG001
            return "data"

        scripts = [
            [
                *text_stream("leaking PROJECT_TITAN details now", chunk_size=6),
                tool_use_item("lookup", {"q": "x"}),
            ],
            text_stream("done"),
        ]
        agent = Agent(
            name="a",
            model=StreamingTestModel(scripts),
            tools=[lookup],
            guardrails=[
                guardrail(
                    lambda t: Verdict.block("codename") if "PROJECT_TITAN" in t else True,
                    stages=["model_step"],
                    name="codename",
                )
            ],
        )
        events = [e async for e in agent(prompt="go")]
        assert _text_deltas(events) == [], "the blocked intermediate step must not stream"
        final = _final(events)
        assert final.status.code == "blocked"
        assert final.status.reason == "guardrail:codename:model_step"


class TestModelStreamLifetime:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stop_at", "buffer", "expected"),
        [("delta", False, "first"), ("delta", True, "first last"), ("output", False, "first last")],
    )
    async def test_close_keeps_exactly_one_answer(self, stop_at, buffer, expected):
        """A buffered delta is released after the full reply has already entered memory."""
        from timbal.state import set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        model = StreamingTestModel([text_stream("first last", chunk_size=5)])
        rails = [guardrail(lambda _text: True, stages=["model_output"], name="allow")] if buffer else []
        agent = Agent(name="bot", model=model, guardrails=rails)
        ctx = RunContext(tracing_provider=InMemoryTracingProvider)
        set_run_context(ctx)
        stream = agent(prompt="go")
        async for event in stream:
            if event.path == "bot.llm" and event.type.lower() == stop_at:
                break
        else:
            pytest.fail(f"missing model {stop_at}")
        await stream.aclose()

        [model_span] = ctx._trace.get_path("bot.llm")
        [root] = ctx._trace.get_path("bot")
        assert model_span.status.code == ("cancelled" if expected == "first" else "success")
        assert model_span.output.collect_text() == expected
        assert [m.collect_text() for m in root.memory if m.role == "assistant"] == [expected]
        assert [m["content"][0]["text"] for m in root._memory_dump if m["role"] == "assistant"] == [expected]

    @pytest.mark.asyncio
    async def test_guardrail_then_validation_retry_releases_only_the_accepted_answer(self):
        from pydantic import BaseModel

        class Answer(BaseModel):
            value: int

        def check(text):
            return Verdict.retry("Try a positive value.") if "-1" in text else True

        model = StreamingTestModel([text_stream(s) for s in ('{"value": -1}', '{"value": "bad"}', '{"value": 2}')])
        agent = Agent(
            name="bot",
            model=model,
            output_model=Answer,
            guardrails=[guardrail(check, stages=["model_output"], name="positive")],
        )
        events = [event async for event in agent(prompt="go")]
        assert model.call_count == 3
        assert "".join(_text_deltas(events)) == '{"value": 2}'
        assert _final(events).output == Answer(value=2)
        assert [e.action for e in events if isinstance(e, GuardrailEvent)] == ["retry"]
