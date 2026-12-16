"""Context measurements must remain tied to the messages a model has already seen."""

from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.message import Message
from timbal.utils import dump


@pytest.mark.parametrize(
    "usage",
    [
        {"input_text_tokens": 70, "output_text_tokens": 4},
        {"anthropic/m:input_tokens": 4, "anthropic/m:cache_creation_input_tokens_long_context_fast": 70},
        {
            "anthropic/m:cache_read_input_tokens_fast": 54,
            "anthropic/m:ephemeral_5m_input_tokens_long_context": 12,
            "anthropic/m:ephemeral_1h_input_tokens": 5,
            "anthropic/m:output_tokens_fast": 3,
        },
        {"timbal/auto:profile:input_text_tokens_flex": 69, "timbal/auto:profile:output_text_tokens_ultrafast": 5},
    ],
)
def test_measured_usage_counts_cache_and_pricing_tiers_once(monkeypatch, usage):
    monkeypatch.setattr("timbal.core.agent.get_context_window", lambda model: 100 if model == "known" else None)
    agent = Agent(name="probe", model=TestModel())
    span = SimpleNamespace(metadata={})
    event = SimpleNamespace(usage={**usage, "web_search_requests": 400}, metadata={"model_api": "responses"})
    agent._record_context_measurement(span, event, 1)
    event.usage.clear()
    agent._record_context_measurement(span, SimpleNamespace(usage={"requests": 6, "input_tokens": 0}), 2)
    measured = span.metadata["context_measurement"]
    assert measured == {"messages": 1, "usage": {**usage, "web_search_requests": 400}, "model_api": "responses"}
    memory = [Message.validate("already included"), Message.validate("next")]
    assert agent._context_utilization("known", memory, measured) == 0.75
    assert agent._context_utilization("known", memory, None) == 0.05
    assert agent._context_utilization("unknown", memory, measured) is None


@pytest.mark.parametrize("empty_at", [None, 0, 2])
@pytest.mark.parametrize("tokens", [71, 72])
async def test_exact_threshold_after_cleaning_a_partly_measured_history(monkeypatch, empty_at, tokens):
    monkeypatch.setattr("timbal.core.agent.get_context_window", lambda _model: 100)
    calls = []

    def compact(memory):
        calls.append([m.collect_text() for m in memory])
        return memory[-1:]

    agent = Agent(name="probe", model=TestModel(), memory_compaction=compact, memory_compaction_ratio=0.75)
    parent = RunContext(tracing_provider=InMemoryTracingProvider)
    set_run_context(parent)
    assert (await agent(prompt="start").collect()).status.code == "success"
    root = parent.root_span()
    history = [Message.validate("measured"), Message.validate("unseen!!")]
    if empty_at is not None:
        history.insert(empty_at, Message.validate(""))
    root.memory = history
    root._memory_dump = await dump(history)
    # The unseen message and new prompt add three tokens to the measured usage.
    covered = 2 if empty_at == 0 else 1
    original = {"usage": {"input_tokens": tokens}, "messages": covered}
    root.metadata["context_measurement"] = dict(original)
    child = RunContext(parent_id=parent.id, tracing_provider=InMemoryTracingProvider)
    set_run_context(child)
    assert (await agent(prompt="next").collect()).status.code == "success"
    assert calls == ([["measured", "unseen!!", "next"]] if tokens == 72 else [])
    assert root.metadata["context_measurement"] == original
