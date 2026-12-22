"""BridgeCall against a fake platform: what it sends, and what each answer becomes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.tools import bridge_call as module
from timbal.tools.bridge_call import (
    BRIDGE_TOOL_NAME,
    CALL_TOKEN_HEADER,
    BridgeCall,
    BridgeDestination,
    get_call_control,
    handover_status,
)

CONTROL = {"url": "https://platform.test/calls/c1/", "token": "call-token"}


def _tool() -> BridgeCall:
    return BridgeCall(
        destinations={
            "operator": {"to": "100", "trunk_id": 7, "ringing_timeout_secs": 20, "description": "the operator"},
            "emergency": BridgeDestination(to="+14155550100"),
        }
    )


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A fake platform: set ``reply`` (a status and a body, or an exception); read what it was sent."""
    state: dict[str, Any] = {"requests": [], "reply": (200, {"status": "bridged"}), "timeouts": []}

    def handle(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        reply = state["reply"]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx.Response(status, json=body)

    def client(timeout_secs: float) -> httpx.AsyncClient:
        state["timeouts"].append(timeout_secs)
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(module, "_http_client", client)
    return state


async def _bridge(destination: str, control: dict[str, Any] | None = CONTROL) -> dict[str, Any]:
    set_run_context(RunContext(call_control=control) if control is not None else RunContext())
    try:
        return await _tool().handler(destination=destination)
    finally:
        set_run_context(None)


class TestTheTool:
    def test_the_model_chooses_among_the_configured_destinations_only(self) -> None:
        tool = _tool()
        schema = tool.params_model_schema
        assert tool.name == BRIDGE_TOOL_NAME
        assert schema["properties"]["destination"]["enum"] == ["operator", "emergency"]
        assert schema["required"] == ["destination"]
        assert "- operator: the operator" in tool.description

    def test_the_caller_cannot_cut_it_off_in_the_session_that_has_it(self) -> None:
        assert _tool().interruption_mode == "disable_during_tool"

    def test_a_destination_must_be_configured_properly(self) -> None:
        with pytest.raises(ValueError):
            BridgeCall(destinations={})
        with pytest.raises(ValueError):
            BridgeCall(destinations={"operator": {"to": "100", "ringing_timeout_secs": 61}})
        with pytest.raises(ValueError):
            BridgeCall(destinations={"operator": {"to": "100", "number": "200"}})

    def test_it_is_exported_lazily(self) -> None:
        from timbal.tools import BridgeCall as exported

        assert exported is BridgeCall


class TestTheCallsHandle:
    def test_it_is_read_from_the_run_context(self) -> None:
        assert get_call_control(RunContext(call_control=CONTROL)).url == CONTROL["url"]
        assert get_call_control(RunContext(call_control={"url": " ", "token": "t"})) is None
        assert get_call_control(RunContext(call_control={"url": "u"})) is None
        assert get_call_control(RunContext()) is None

    def test_the_token_never_shows_in_its_repr(self) -> None:
        assert "call-token" not in repr(get_call_control(RunContext(call_control=CONTROL)))


class TestWhatItSends:
    async def test_the_destination_on_the_calls_handle_with_its_token(self, platform: dict[str, Any]) -> None:
        await _bridge("operator")
        [request] = platform["requests"]
        assert str(request.url) == "https://platform.test/calls/c1/bridge"
        assert request.headers[CALL_TOKEN_HEADER] == "call-token"
        assert json.loads(request.content) == {"to": "100", "trunk_id": 7, "ringing_timeout_secs": 20}
        # It waits for the ring and the platform's settling.
        assert platform["timeouts"] == [20 + module.SETTLE_SECS]

    async def test_no_trunk_when_none_is_configured(self, platform: dict[str, Any]) -> None:
        await _bridge("emergency")
        assert json.loads(platform["requests"][0].content) == {"to": "+14155550100", "ringing_timeout_secs": 30}

    async def test_nothing_off_a_phone_call(self, platform: dict[str, Any]) -> None:
        result = await _bridge("operator", control=None)
        assert result["status"] == "unavailable"
        assert platform["requests"] == []

    async def test_nothing_for_a_destination_not_configured(self, platform: dict[str, Any]) -> None:
        result = await _bridge("someone else")
        assert result["status"] == "unavailable"
        assert platform["requests"] == []


class TestWhatEachAnswerBecomes:
    @pytest.mark.parametrize("status", ["bridged", "no_answer", "busy", "failed", "call_ended", "unresolved"])
    async def test_the_platforms_outcome(self, platform: dict[str, Any], status: str) -> None:
        platform["reply"] = (200, {"status": status})
        result = await _bridge("operator")
        assert result["status"] == status
        assert result["destination"] == "operator"
        assert result["message"] == module.OUTCOMES[status].format(who="the operator")

    async def test_the_far_ends_answer_is_kept(self, platform: dict[str, Any]) -> None:
        platform["reply"] = (200, {"status": "busy", "sip_status_code": 486, "detail": "Busy Here"})
        result = await _bridge("operator")
        assert (result["sip_status_code"], result["detail"]) == (486, "Busy Here")

    async def test_an_answer_it_cannot_read_is_unresolved(self, platform: dict[str, Any]) -> None:
        for body in ({"status": "transferred"}, {"status": "unavailable"}, ["bridged"]):
            platform["reply"] = (200, body)
            assert (await _bridge("operator"))["status"] == "unresolved"

    @pytest.mark.parametrize("status", [["bridged"], {"result": "bridged"}])
    async def test_a_malformed_status_is_unresolved(self, platform: dict[str, Any], status: Any) -> None:
        platform["reply"] = (200, {"status": status})
        assert (await _bridge("operator"))["status"] == "unresolved"
        assert len(platform["requests"]) == 1

    @pytest.mark.parametrize("code", [201, 202, 204, 303])
    async def test_acceptance_or_redirect_without_a_final_outcome_is_unresolved(
        self, platform: dict[str, Any], code: int
    ) -> None:
        platform["reply"] = (code, None)
        assert (await _bridge("operator"))["status"] == "unresolved"
        assert len(platform["requests"]) == 1

    async def test_a_refusal_before_any_dial_is_unavailable(self, platform: dict[str, Any]) -> None:
        for code in (409, 400, 403):
            platform["reply"] = (code, {"error": "no"})
            assert (await _bridge("operator"))["status"] == "unavailable"

    async def test_a_server_error_is_unresolved_the_dial_may_have_started(self, platform: dict[str, Any]) -> None:
        platform["reply"] = (500, {"error": "boom"})
        assert (await _bridge("operator"))["status"] == "unresolved"

    async def test_no_answer_after_sending_is_unresolved_and_never_retried(self, platform: dict[str, Any]) -> None:
        platform["reply"] = httpx.ReadTimeout("slow")
        assert (await _bridge("operator"))["status"] == "unresolved"
        assert len(platform["requests"]) == 1

    async def test_a_platform_it_cannot_reach_is_failed(self, platform: dict[str, Any]) -> None:
        platform["reply"] = httpx.ConnectError("refused")
        assert (await _bridge("operator"))["status"] == "failed"


class TestStayingToListen:
    @staticmethod
    async def _bridge(**kwargs: Any) -> dict[str, Any]:
        set_run_context(RunContext(call_control=CONTROL))
        try:
            return await BridgeCall(destinations={"operator": {"to": "100"}}, **kwargs).handler(destination="operator")
        finally:
            set_run_context(None)

    async def test_it_is_asked_for_only_when_configured(self, platform: dict[str, Any]) -> None:
        await self._bridge()
        await self._bridge(stay_listening=True)
        without, with_it = (json.loads(request.content) for request in platform["requests"])
        assert "agent" not in without
        assert with_it == {**without, "agent": "listen"}

    async def test_the_model_is_told_it_is_still_there(self, platform: dict[str, Any]) -> None:
        platform["reply"] = (200, {"status": "bridged", "agent": "listening"})
        result = await self._bridge(stay_listening=True)
        assert result["agent"] == "listening"
        assert "still in the call" in result["message"]

    @pytest.mark.parametrize("agent", ["left", None, 7])
    async def test_a_platform_that_took_it_out_or_does_not_say_means_it_left(
        self, platform: dict[str, Any], agent: Any
    ) -> None:
        platform["reply"] = (200, {"status": "bridged", "agent": agent})
        result = await self._bridge(stay_listening=True)
        assert "no longer in the call" in result["message"]

    async def test_a_call_that_was_not_handed_over_reads_as_ever(self, platform: dict[str, Any]) -> None:
        platform["reply"] = (200, {"status": "no_answer", "agent": "listening"})
        assert "still with you" in (await self._bridge(stay_listening=True))["message"]


def test_the_outcomes_after_which_the_agent_says_nothing_more() -> None:
    assert {status for status in module.OUTCOMES if handover_status({"status": status})} == {
        "bridged",
        "call_ended",
        "unresolved",
    }
    assert handover_status("bridged") is None
    assert handover_status(None) is None


@pytest.mark.parametrize("status", [["bridged"], {"result": "bridged"}, None, "transferred"])
def test_a_malformed_remote_bridge_status_keeps_the_agent_silent(status: Any) -> None:
    assert handover_status({"status": status}) == "unresolved"
