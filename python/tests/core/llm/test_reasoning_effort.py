"""Reasoning effort mapped from the catalog before sending, and the one retry after a refusal."""

import datetime as dt
from unittest.mock import MagicMock, patch

import pytest
from timbal.core.llm.effort import (
    EffortChange,
    accepted_efforts,
    add_provider_detail,
    map_reasoning_effort,
    nearest_effort,
    served_model,
    without_effort,
)
from timbal.state import set_run_context
from timbal.state.context import RunContext

DEC_1 = dt.date(2026, 12, 1)


class TestNearestEffort:
    def test_accepted_effort_is_kept(self):
        assert nearest_effort("low", ("minimal", "low")) == "low"

    def test_none_goes_to_the_lowest_level_the_model_takes(self):
        assert nearest_effort("none", ("minimal", "low", "medium", "high")) == "minimal"
        assert nearest_effort("none", ("low", "medium", "high")) == "low"

    def test_ties_go_lower(self):
        # gemini-3.8-flash: no "minimal"; "none" and "low" are equally near.
        assert nearest_effort("minimal", ("none", "low", "medium", "high")) == "none"

    def test_high_end_steps_down(self):
        assert nearest_effort("max", ("low", "medium", "high", "xhigh")) == "xhigh"
        assert nearest_effort("xhigh", ("none", "low", "medium", "high")) == "high"

    def test_a_model_that_takes_no_effort_drops_it(self):
        assert nearest_effort("low", ()) is None

    def test_an_unknown_spelling_is_the_providers_to_judge(self):
        assert nearest_effort("turbo", ("low", "high")) == "turbo"


class TestCatalogMapping:
    def test_gemini_flash_lite_none_is_sent_as_minimal(self):
        params, change = map_reasoning_effort("google/gemini-3.5-flash-lite", {"reasoning_effort": "none", "x": 1})
        assert params == {"reasoning_effort": "minimal", "x": 1}
        assert change == EffortChange(asked="none", sent="minimal", served_by="google/gemini-3.5-flash-lite")

    def test_responses_spelling_is_mapped_in_place(self):
        params, change = map_reasoning_effort("openai/gpt-5", {"reasoning": {"effort": "none", "summary": "auto"}})
        assert params == {"reasoning": {"effort": "minimal", "summary": "auto"}}
        assert change is not None and change.sent == "minimal"

    def test_accepted_effort_is_untouched(self):
        original = {"reasoning_effort": "none"}
        params, change = map_reasoning_effort("groq/qwen/qwen3.8-27b", original)
        assert params is original and change is None

    def test_a_model_without_a_list_is_left_alone(self):
        params, change = map_reasoning_effort("anthropic/claude-sonnet-4-6", {"reasoning_effort": "none"})
        assert params == {"reasoning_effort": "none"} and change is None
        assert accepted_efforts("not-a/model") is None

    def test_no_effort_no_change(self):
        params, change = map_reasoning_effort("google/gemini-3.5-flash-lite", {"temperature": 0})
        assert params == {"temperature": 0} and change is None

    def test_announced_reroute_uses_the_target_from_its_date(self):
        assert served_model("google/gemini-2.5-flash", dt.date(2026, 11, 30)) == "google/gemini-2.5-flash"
        assert served_model("google/gemini-2.5-flash", DEC_1) == "google/gemini-3.5-flash-lite"
        before, change = map_reasoning_effort("google/gemini-2.5-flash", {"reasoning_effort": "none"}, dt.date(2026, 11, 30))
        assert before == {"reasoning_effort": "none"} and change is None
        after, change = map_reasoning_effort("google/gemini-2.5-flash", {"reasoning_effort": "none"}, DEC_1)
        assert after == {"reasoning_effort": "minimal"}
        assert change is not None and change.served_by == "google/gemini-3.5-flash-lite"


class TestWithoutEffort:
    def test_both_spellings(self):
        assert without_effort({"reasoning_effort": "none", "x": 1}) == {"x": 1}
        assert without_effort({"reasoning": {"effort": "low", "summary": "auto"}}) == {"reasoning": {"summary": "auto"}}
        assert without_effort({"reasoning": {"effort": "low"}}) == {}

    def test_nothing_to_remove(self):
        assert without_effort({"temperature": 0}) is None


class TestProviderDetail:
    def test_gemini_list_body_is_added_to_a_bare_message(self):
        error = _BadRequest("Error code: 400")
        add_provider_detail(error)
        assert str(error) == "Error code: 400 - Request contains an invalid argument."
        assert error.message == str(error)

    def test_message_that_already_has_it_is_left(self):
        error = _BadRequest("Error code: 400 - Request contains an invalid argument.")
        add_provider_detail(error)
        assert str(error) == "Error code: 400 - Request contains an invalid argument."

    def test_no_body_no_change(self):
        error = ValueError("boom")
        add_provider_detail(error)
        assert str(error) == "boom"


class _BadRequest(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
        self.body = [{"error": {"code": 400, "message": "Request contains an invalid argument.", "status": "INVALID_ARGUMENT"}}]


async def _one_chunk_stream():
    # The router passes chunks through; an empty stream is an error of its own.
    yield object()


@pytest.fixture(autouse=True)
def _run_context():
    from timbal.state import _call_id, _run_context_var

    token_ctx = _run_context_var.set(None)
    token_cid = _call_id.set(None)
    set_run_context(RunContext(tracing_provider=None))
    yield
    _run_context_var.reset(token_ctx)
    _call_id.reset(token_cid)


async def _route(model: str, provider_params: dict, refuse) -> list[dict]:
    """Run the router against a fake client; ``refuse(kwargs)`` decides which calls get a 400."""
    from timbal.core.llm import _llm_router

    calls: list[dict] = []

    async def create(**kwargs):
        calls.append(kwargs)
        if refuse(kwargs):
            raise _BadRequest("Error code: 400")
        return _one_chunk_stream()

    client = MagicMock()
    client.chat.completions.create = create
    with patch("timbal.core.llm.clients._get_client", return_value=client):
        async for _ in _llm_router(model=model, api_key="key", provider_params=provider_params):
            pass
    return calls


class TestRouter:
    @pytest.mark.asyncio
    async def test_catalog_mapping_happens_before_the_first_request(self):
        calls = await _route("google/gemini-3.5-flash-lite", {"reasoning_effort": "none"}, lambda _: False)
        assert [c.get("reasoning_effort") for c in calls] == ["minimal"]

    @pytest.mark.asyncio
    async def test_a_refused_effort_is_retried_once_without_it(self):
        # A model the catalog doesn't list: the provider's 400 is the only signal.
        calls = await _route(
            "google/gemini-99-unknown", {"reasoning_effort": "none"}, lambda kw: "reasoning_effort" in kw
        )
        assert [("reasoning_effort" in c) for c in calls] == [True, False]

    @pytest.mark.asyncio
    async def test_a_400_without_an_effort_is_not_retried(self):
        with pytest.raises(_BadRequest) as info:
            await _route("google/gemini-99-unknown", {}, lambda _: True)
        assert "Request contains an invalid argument." in str(info.value)

    @pytest.mark.asyncio
    async def test_the_retry_happens_once(self):
        with pytest.raises(_BadRequest):
            await _route("google/gemini-99-unknown", {"reasoning_effort": "none"}, lambda _: True)
