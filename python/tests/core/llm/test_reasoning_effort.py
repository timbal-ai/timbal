"""Reasoning effort mapped from the catalog before sending, and the one retry after a refusal."""

import datetime as dt
import inspect
from copy import deepcopy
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
from timbal.state import get_run_context, set_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.span import Span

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
        params, change = map_reasoning_effort(
            "openai/gpt-5", {"reasoning": {"effort": "none", "summary": "auto"}}, api="responses"
        )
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

    def test_announced_reroute_uses_the_target_from_its_date(self, monkeypatch):
        catalog = {
            "test/alias": {"reasoning_efforts": ["none"], "routes_to": "test/target", "routes_from": "2026-12-01"},
            "test/target": {"reasoning_efforts": ["minimal"]},
        }
        monkeypatch.setattr("timbal.core.llm.effort._catalog_entry", catalog.get)
        before_date = dt.date(2026, 11, 30)
        assert served_model("test/alias", before_date) == "test/alias"
        assert served_model("test/alias", DEC_1) == "test/target"
        params = {"reasoning_effort": "none"}
        assert map_reasoning_effort("test/alias", params, before_date) == (params, None)
        assert map_reasoning_effort("test/alias", params, DEC_1) == (
            {"reasoning_effort": "minimal"}, EffortChange(asked="none", sent="minimal", served_by="test/target")
        )

    @pytest.mark.parametrize("effort", ["none", "xhigh"])
    def test_gemini_25_flash_accepts_its_own_chat_efforts(self, effort):
        params = {"reasoning_effort": effort}
        assert map_reasoning_effort("google/gemini-2.5-flash", params, DEC_1) == (params, None)

    @pytest.mark.parametrize("effort", ["minimal", "max"])
    def test_grok_47_accepts_responses_effort_extremes(self, effort):
        params = {"reasoning": {"effort": effort}}
        assert map_reasoning_effort("xai/grok-4.7", params, api="responses") == (params, None)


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

    from openai.resources.chat.completions import AsyncCompletions
    from openai.resources.responses import AsyncResponses

    async def create(signature, kwargs):
        inspect.signature(signature).bind_partial(None, **kwargs)
        calls.append(kwargs)
        if refuse(kwargs):
            raise _BadRequest("Error code: 400")
        return _one_chunk_stream()

    client = MagicMock()
    client.chat.completions.create = lambda **kwargs: create(AsyncCompletions.create, kwargs)
    client.responses.create = lambda **kwargs: create(AsyncResponses.create, kwargs)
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

    async def test_effort_retry_never_replays_a_partial_stream(self):
        async def late_failure():
            yield object()
            raise _BadRequest("late failure")

        with patch(f"{__name__}._one_chunk_stream", side_effect=late_failure) as stream:
            with pytest.raises(_BadRequest, match="late failure"):
                await _route("google/gemini-99-unknown", {"reasoning_effort": "none"}, lambda _: False)
        stream.assert_called_once()

    @pytest.mark.asyncio
    async def test_the_retry_happens_once(self):
        with pytest.raises(_BadRequest):
            await _route("google/gemini-99-unknown", {"reasoning_effort": "none"}, lambda _: True)

    @pytest.mark.parametrize("model", ["openai/gpt-6.2-astra", "openai/gpt-6.3-astra"])
    @pytest.mark.parametrize("api, expected", [("chat_completions", "xhigh"), ("responses", "max")])
    async def test_astra_max_depends_on_endpoint(self, monkeypatch, model, api, expected):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
        calls = await _route(model, {"reasoning": {"effort": "max"}}, lambda _: False)
        [request] = calls
        if api == "responses":
            assert request["reasoning"] == {"effort": expected}
        else:
            assert request["reasoning_effort"] == expected

    async def test_responses_without_its_own_list_sends_original_effort(self, monkeypatch):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        calls = await _route("xai/grok-4.6", {"reasoning_effort": "none"}, lambda _: False)
        assert calls[0]["reasoning"] == {"effort": "none"}

    async def test_nested_effort_after_switch_to_gemini(self):
        params = {"reasoning": {"effort": "none", "summary": "auto"}}
        original = deepcopy(params)
        calls = await _route("google/gemini-3.5-flash-lite", params, lambda _: False)
        assert calls[0]["reasoning_effort"] == "minimal"
        assert "reasoning" not in calls[0]
        assert params == original

    async def test_matching_aliases_are_mapped_and_removed_together(self, monkeypatch):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        params = {"reasoning_effort": "none", "reasoning": {"effort": "none", "summary": "auto"}}
        original = deepcopy(params)
        calls = await _route("openai/gpt-5", params, lambda req: "effort" in req["reasoning"])
        assert [req["reasoning"] for req in calls] == [{"effort": "minimal", "summary": "auto"}, {"summary": "auto"}]
        assert params == original

    @pytest.mark.parametrize("api", ["chat_completions", "responses"])
    async def test_alias_conflicts_are_checked_before_mapping(self, monkeypatch, api):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", api)
        params = {"reasoning_effort": "none", "reasoning": {"effort": "minimal"}}
        with pytest.raises(ValueError, match="Conflicting"):
            await _route("openai/gpt-5", params, lambda _: False)

    async def test_retry_trace_preserves_original_effort(self):
        span = Span(path="llm", call_id="llm", t0=0)
        get_run_context()._trace[span.call_id] = span
        set_call_id(span.call_id)
        calls = await _route("google/gemini-3.5-flash-lite", {"reasoning_effort": "none"}, lambda r: "reasoning_effort" in r)
        assert [req.get("reasoning_effort") for req in calls] == ["minimal", None]
        assert span.metadata["reasoning_effort"] == {
            "asked": "none", "sent": None, "served_by": "google/gemini-3.5-flash-lite", "reason": "provider_rejected"
        }
