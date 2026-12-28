"""Reasoning effort mapped from the catalog before sending, and the one retry after a refusal."""

import datetime as dt
import inspect
from copy import deepcopy
from unittest.mock import MagicMock, patch

import pytest
from timbal import FallbackModel
from timbal.core.llm.effort import (
    EffortChange,
    accepted_efforts,
    add_provider_detail,
    map_reasoning_effort,
    nearest_effort,
    served_model,
    set_effort,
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
        params, change = map_reasoning_effort("google/gemini-99-unknown", {"reasoning_effort": "none"})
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


class TestSetEffort:
    def test_each_api_has_its_own_spelling(self):
        for api, spelled in {
            "chat_completions": {"reasoning_effort": "low"},
            "responses": {"reasoning": {"effort": "low"}},
            "messages": {"output_config": {"effort": "low"}},
        }.items():
            assert set_effort({}, "low", api=api) == spelled

    def test_it_replaces_the_one_there_was_and_keeps_the_other_options(self):
        params = {"reasoning_effort": "high", "reasoning": {"effort": "high", "summary": "auto"}, "x": 1}
        original = deepcopy(params)
        assert set_effort(params, "low", api="responses") == {"reasoning": {"effort": "low", "summary": "auto"}, "x": 1}
        assert set_effort(params, "low", api="chat_completions") == {"reasoning_effort": "low", "x": 1}
        claude = {"output_config": {"effort": "high", "task_budget": 1}, "thinking": {"type": "adaptive"}}
        assert set_effort(claude, "low", api="messages") == {
            "output_config": {"effort": "low", "task_budget": 1},
            "thinking": {"type": "adaptive"},
        }
        assert params == original


class TestWithoutEffort:
    def test_messages_spelling(self):
        assert without_effort({"output_config": {"effort": "max", "format": {}}}) == {"output_config": {"format": {}}}
        assert without_effort({"output_config": {"effort": "max"}, "x": 1}) == {"x": 1}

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


async def _route(model, provider_params: dict, refuse, **arguments) -> list[dict]:
    """Run the router against a fake client; ``refuse(kwargs)`` decides which calls get a 400."""
    from timbal.core.llm import _llm_router

    calls: list[dict] = []

    from anthropic.resources.messages import AsyncMessages
    from openai.resources.chat.completions import AsyncCompletions
    from openai.resources.responses import AsyncResponses

    async def create(signature, kwargs):
        inspect.signature(signature).bind_partial(None, **kwargs)
        calls.append(kwargs)
        if reason := refuse(kwargs):
            error = _BadRequest("Error code: 400")
            if isinstance(reason, str):
                error.body = {"error": {"message": reason}}
            raise error
        return _one_chunk_stream()

    client = MagicMock()
    client.chat.completions.create = lambda **kwargs: create(AsyncCompletions.create, kwargs)
    client.responses.create = lambda **kwargs: create(AsyncResponses.create, kwargs)
    client.messages.create = lambda **kwargs: create(AsyncMessages.create, kwargs)
    with patch("timbal.core.llm.clients._get_client", return_value=client):
        async for _ in _llm_router(model=model, api_key="key", provider_params=provider_params, **arguments):
            pass
    return calls


class TestOneEffortForAnyModel:
    """``reasoning_effort=`` on a run or a message: the same level, whatever model it runs on."""

    @pytest.mark.parametrize(
        "model, asked, sent",
        [
            ("anthropic/claude-sonnet-5-6", "xhigh", {"output_config": {"effort": "xhigh"}}),
            ("anthropic/claude-opus-4-6", "xhigh", {"output_config": {"effort": "high"}}),
            ("anthropic/claude-opus-4-5", "max", {"output_config": {"effort": "high"}}),
            ("anthropic/claude-sonnet-5-6", "none", {"output_config": {"effort": "low"}}),
            ("anthropic/claude-haiku-4-5", "high", {}),  # takes none: it fails with any
            ("google/gemini-3.8-flash", "max", {"reasoning_effort": "high"}),
            ("openai/gpt-6.3-astra", "max", {"reasoning": {"effort": "max"}}),
        ],
    )
    async def test_sent_as_the_nearest_level_in_the_providers_spelling(self, monkeypatch, model, asked, sent):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        [request] = await _route(model, {}, lambda _: False, reasoning_effort=asked, max_tokens=100)
        assert {k: request[k] for k in ("output_config", "reasoning_effort", "reasoning") if k in request} == sent

    async def test_it_wins_over_the_agents_own(self):
        own = {"output_config": {"effort": "low"}}
        [request] = await _route(
            "anthropic/claude-sonnet-5-6", own, lambda _: False, reasoning_effort="high", max_tokens=100
        )
        assert request["output_config"] == {"effort": "high"} and own == {"output_config": {"effort": "low"}}

    async def test_a_model_the_catalog_does_not_know_is_asked_again_without_it(self):
        calls = await _route(
            "anthropic/claude-99",
            {},
            lambda kw: "output_config" in kw and "Unsupported effort",
            reasoning_effort="high",
            max_tokens=100,
        )
        assert [c.get("output_config") for c in calls] == [{"effort": "high"}, None]

    async def test_each_model_of_a_fallback_gets_it_in_its_own_spelling(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "key")
        chain = FallbackModel("anthropic/claude-opus-4-6", "google/gemini-3.8-flash")
        calls = await _route(
            chain, {}, lambda kw: kw["model"].startswith("claude"), reasoning_effort="xhigh", max_tokens=100
        )
        assert calls[0]["output_config"] == {"effort": "high"} and calls[-1]["reasoning_effort"] == "high"

    @pytest.mark.parametrize(
        "model, expected",
        [
            ("anthropic/claude-opus-4-6", {"output_config": {"effort": "low"}}),
            ("openai/gpt-5", {"reasoning": {"effort": "low"}}),
            ("google/gemini-3.8-flash", {"reasoning_effort": "low"}),
        ],
    )
    async def test_run_replaces_all_saved_spellings(self, monkeypatch, model, expected):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        saved = {"reasoning_effort": "high", "reasoning": {"effort": "max"}, "output_config": {"effort": "high"}}
        original = deepcopy(saved)
        [req] = await _route(model, saved, lambda _: False, reasoning_effort="low", max_tokens=100)
        assert {k: req[k] for k in saved if k in req} == expected
        assert saved == original

    @pytest.mark.parametrize(
        "model, field, options",
        [
            ("anthropic/claude-opus-4-6", "output_config", {"task_budget": 1}),
            ("openai/gpt-5", "reasoning", {"summary": "auto"}),
            ("google/gemini-3.8-flash", "reasoning_effort", {}),
        ],
    )
    async def test_extra_body_cannot_override_the_run_or_restore_a_rejected_effort(
        self, monkeypatch, model, field, options
    ):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        saved = {"extra_body": {"custom": 1, field: {**options, "effort": "high"} if options else "high"}}
        original = deepcopy(saved)
        attempts = []

        def refuse_first(kwargs):
            attempts.append({**kwargs, **kwargs.get("extra_body", {})})
            return len(attempts) == 1 and "Unsupported effort"

        await _route(model, saved, refuse_first, reasoning_effort="low", max_tokens=100)
        first, retry = attempts
        assert first[field] == ({**options, "effort": "low"} if options else "low")
        assert retry.get(field) == (options or None)
        assert first["custom"] == retry["custom"] == 1
        assert saved == original

    async def test_saved_claude_effort_on_a_chat_model(self):
        params = {"output_config": {"effort": "max"}, "reasoning": {"summary": "auto"}}
        [req] = await _route("google/gemini-3.8-flash", params, lambda _: False)
        assert req["reasoning_effort"] == "high"
        assert "reasoning" not in req and "output_config" not in req

    async def test_an_extra_body_without_effort_does_not_hide_the_run(self, monkeypatch):
        monkeypatch.setattr("timbal.core.llm.router.TIMBAL_OPENAI_API", "responses")
        saved = {"extra_body": {"reasoning": {"summary": "auto"}}}
        [req] = await _route("openai/gpt-5", saved, lambda _: False, reasoning_effort="low")
        assert {**req, **req.get("extra_body", {})}["reasoning"] == {"effort": "low", "summary": "auto"}

    async def test_unrelated_claude_400_preserves_error_and_trace(self):
        span = Span(path="llm", call_id="llm", t0=0)
        get_run_context()._trace[span.call_id] = span
        set_call_id(span.call_id)
        calls = []

        def reject(kwargs):
            calls.append(kwargs)
            return "max_tokens must be positive"

        with pytest.raises(_BadRequest, match="max_tokens"):
            await _route("anthropic/claude-opus-4-6", {}, reject, reasoning_effort="low", max_tokens=100)
        assert len(calls) == 1
        assert "reasoning_effort" not in span.metadata

    async def test_without_one_the_request_is_as_it_was(self):
        [request] = await _route("anthropic/claude-sonnet-5-6", {}, lambda _: False, max_tokens=100)
        assert "output_config" not in request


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
        calls = await _route("xai/grok-99-unknown", {"reasoning_effort": "none"}, lambda _: False)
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
