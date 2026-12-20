"""Call context and ``report_call_outcome`` on the agent side of a phone call (issue #200)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from timbal import Agent, Workflow
from timbal.core.test_model import TestModel
from timbal.server.livekit_call_control import LivekitCallControl
from timbal.state import RunContext, set_run_context
from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig
from timbal.tools import BridgeCall, bridge_call
from timbal.types.content import ToolUseContent
from timbal.types.events import OutputEvent
from timbal.types.message import Message
from timbal.voice import call_context
from timbal.voice.call import CallControl, current_call_control
from timbal.voice.session import _current_voice_session

from ..platform.voice_platform import FakeVoicePlatform

SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["confirmed", "declined", "callback_requested"]},
        "note": {"type": "string"},
    },
    "required": ["outcome"],
}


@pytest.fixture
def platform(monkeypatch):
    fake = FakeVoicePlatform()
    monkeypatch.setattr("timbal.voice.call._outcome_client", fake.outcome_client())
    return fake


@pytest.fixture(autouse=True)
def _clear_context():
    yield
    set_run_context(None)  # type: ignore[arg-type]


def _report(tool_id: str, **outcome) -> Message:
    return Message(
        role="assistant",
        content=[ToolUseContent(id=tool_id, name="report_call_outcome", input=outcome)],
        stop_reason="tool_use",
    )


def _wire(call_id: str, token: str, schema=SCHEMA) -> dict:
    return {
        "id": "run-1",
        "call_context": {
            "call_id": call_id,
            "direction": "outbound",
            "from": "+34930000000",
            "to": "+34600000001",
            "user_number": "+34600000001",
            "agent_number": "+34930000000",
            "customer_name": "Ada",
            "appointment": {"at": "2026-11-02T10:00"},
        },
        "call_control": {
            "url": f"https://api.timbal.ai/call-control/{call_id}",
            "token": token,
            "outcome_schema": schema,
        },
    }


class TestWireContext:
    def test_call_control_is_kept_out_of_serialized_context(self):
        ctx = RunContext.model_validate(_wire("call_1", "secret-token"))
        assert "call_control" not in ctx.model_dump()
        assert "secret-token" not in json.dumps(ctx.model_dump(), default=str)
        assert "secret-token" not in repr(ctx)
        assert ctx.call_control["url"] == "https://api.timbal.ai/call-control/call_1"
        control = bridge_call.get_call_control(ctx)
        assert isinstance(control, CallControl)
        assert "secret-token" not in repr(control)
        assert "secret-token" not in control.model_dump_json()

    def test_run_context_from_wire_with_run_context_and_non_dict(self):
        from pydantic import ValidationError

        ctx = RunContext.model_validate(_wire("call_1", "secret-token"))
        same = RunContext.model_validate(ctx)
        assert same is ctx
        assert same.call_control is ctx.call_control

        with pytest.raises(ValidationError):
            RunContext.model_validate("not-a-mapping")

    @pytest.mark.parametrize("with_schema", [True, False])
    async def test_report_and_bridge_share_the_platform_call(self, platform, monkeypatch, with_schema):
        call_id, token = platform.seed(SCHEMA)
        ctx = RunContext.model_validate(_wire(call_id, token, SCHEMA if with_schema else None))
        set_run_context(ctx)
        requests = []

        async def bridge(control, body, _timeout_secs):
            requests.append((control.url, control.token, body["to"]))
            return {"status": "bridged"}

        monkeypatch.setattr(bridge_call, "_ask_platform", bridge)
        agent = Agent(name="caller", model=TestModel(responses=["ok"]))
        tools, _ = await agent._resolve_tools(0)
        assert [tool.name for tool in tools] == (["report_call_outcome"] if with_schema else [])
        if with_schema:
            assert await tools[0].handler(outcome="confirmed") == "Outcome recorded."
        result = await BridgeCall(destinations={"desk": {"to": "9800"}}).handler(destination="desk")
        assert result["status"] == "bridged"
        assert requests == [(f"https://api.timbal.ai/call-control/{call_id}", token, "9800")]

    async def test_report_tool_obeys_the_turn_policy(self):
        set_run_context(RunContext.model_validate(_wire("call_1", "t")))
        agent = Agent(name="caller", model=TestModel(responses=["ok"]))
        tools, _ = await agent._resolve_tools(0, tool_policy="read_only")
        assert tools == []

    def test_call_context_from_a_stream_turn(self):
        set_run_context(RunContext.model_validate(_wire("call_1", "t")))
        ctx = call_context()
        assert ctx["user_number"] == "+34600000001"
        assert ctx["appointment"] == {"at": "2026-11-02T10:00"}

    def test_call_context_from_a_voice_session(self):
        token = _current_voice_session.set(SimpleNamespace(call_context={"user_number": "+34611"}, call_control=None))
        try:
            assert call_context() == {"user_number": "+34611"}
        finally:
            _current_voice_session.reset(token)

    def test_outside_a_call(self):
        assert call_context() == {}
        assert current_call_control() is None


class TestReportCallOutcome:
    @pytest.mark.parametrize("base", ["call-control", "https://calls.test/call-control"])
    async def test_livekit_report_resolves_only_relative_urls(self, platform, monkeypatch, base):
        cfg = PlatformConfig(host="platform.test", auth=PlatformAuth(type=PlatformAuthType.BEARER, token="platform"))
        set_run_context(RunContext(platform_config=cfg, tracing_provider=None))
        call_id, token = platform.seed(SCHEMA)
        ctrl = LivekitCallControl(
            room=SimpleNamespace(),
            room_name="room-1",
            caller_identity="sip-1",
            call_id=call_id,
            is_sip=True,
            call_control_url=f"{base}/{{call_id}}/",
            call_control_token=token,
        )

        def send(request):
            relative = base == "call-control"
            host = "platform.test" if relative else "calls.test"
            assert str(request.url) == f"https://{host}/call-control/{call_id}/result"
            assert request.headers.get("Authorization") == ("Bearer platform" if relative else None)
            return platform.handle(request)

        monkeypatch.setattr(
            "timbal.voice.call._outcome_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(send))
        )
        report = ctrl.outcome_control(SCHEMA).report_tool()
        assert "/outcome" in await report.handler(outcome="maybe")
        assert await report.handler(outcome="confirmed") == "Outcome recorded."
        assert platform.calls[call_id]["outcome"] == {"outcome": "confirmed"}

    async def test_relative_url_without_platform_config_does_not_retry(self, platform):
        ctx = RunContext()
        ctx.platform_config = None
        set_run_context(ctx)
        control = CallControl(url="call-control/call_1", token="t", outcome_schema=SCHEMA)
        assert "Do not report again" in await control.report_tool().handler(outcome="confirmed")
        assert platform.requests == []

    @pytest.mark.parametrize("as_step", [False, True])
    async def test_agent_reports_corrects_and_never_traces_the_token(self, platform, as_step):
        call_id, token = platform.seed(SCHEMA)
        seen_prompts: list[str] = []

        def system_prompt() -> str:
            ctx = call_context()
            prompt = f"You call {ctx['customer_name']} at {ctx['user_number']} about {ctx['appointment']['at']}."
            seen_prompts.append(prompt)
            return prompt

        agent = Agent(
            name="caller",
            model=TestModel(
                responses=[
                    _report("t1", outcome="maybe"),
                    _report("t2", outcome="confirmed", note="Viene el lunes"),
                    "Perfecto, hasta el lunes.",
                ]
            ),
            system_prompt=system_prompt,
        )
        ctx = RunContext.model_validate(_wire(call_id, token))
        set_run_context(ctx)
        endpoint = Workflow(name="reception").step(agent) if as_step else agent
        events = [e async for e in endpoint(prompt="Sí, puedo ir")]
        final = events[-1]
        assert final.status.code == "success", final.error

        assert seen_prompts and seen_prompts[0] == "You call Ada at +34600000001 about 2026-11-02T10:00."
        reports = [e for e in events if isinstance(e, OutputEvent) and e.path.endswith("report_call_outcome")]
        assert len(reports) == 2
        assert "rejected" in reports[0].output and "/outcome" in reports[0].output
        assert reports[1].output == "Outcome recorded."
        assert platform.calls[call_id]["outcome"] == {"outcome": "confirmed", "note": "Viene el lunes"}

        dumped = json.dumps(ctx._trace.model_dump(), default=str)
        assert token not in dumped
        assert "report_call_outcome" in dumped

    @pytest.mark.parametrize(
        "owner, expected", [(None, None), ("helper", "declined"), ("caller", "confirmed"), ("missing", None)]
    )
    async def test_only_the_named_agent_can_report_in_a_multi_agent_workflow(self, platform, owner, expected):
        call_id, token = platform.seed(SCHEMA)
        set_run_context(RunContext.model_validate(_wire(call_id, token)))
        workflow = Workflow(name="reception", call_outcome_agent=owner)
        for name, result in (("helper", "declined"), ("caller", "confirmed")):
            model = TestModel(responses=[_report(name, outcome=result), "ok"])
            workflow.step(Agent(name=name, model=model), prompt="yes")

        final = await workflow().collect()
        assert final.status.code == "success", final.error
        assert platform.requests == ([("POST", f"/call-control/{call_id}/result")] if expected else [])
        assert platform.calls[call_id]["outcome"] == ({"outcome": expected} if expected else None)

    async def test_workflow_reporter_obeys_read_only_policy(self, platform):
        call_id, token = platform.seed(SCHEMA)
        ctx = RunContext.model_validate(_wire(call_id, token))
        ctx._tool_policy = "read_only"
        set_run_context(ctx)
        caller = Agent(name="caller", model=TestModel(responses=[_report("t1", outcome="confirmed"), "ok"]))
        final = await Workflow(name="reception").step(caller, prompt="yes")().collect()
        assert final.status.code == "success", final.error
        assert platform.requests == []

    async def test_workflow_caller_cannot_delegate_reporting_to_a_subagent(self, platform):
        call_id, token = platform.seed(SCHEMA)
        set_run_context(RunContext.model_validate(_wire(call_id, token)))
        helper = Agent(name="helper", model=TestModel(responses=[_report("wrong", outcome="declined"), "ok"]))
        delegate = Message(
            role="assistant",
            content=[ToolUseContent(id="ask", name="helper", input={"prompt": "check availability"})],
            stop_reason="tool_use",
        )
        caller = Agent(
            name="caller",
            tools=[helper],
            model=TestModel(responses=[delegate, _report("right", outcome="confirmed"), "ok"]),
        )
        final = await Workflow(name="reception").step(caller, prompt="yes")().collect()
        assert final.status.code == "success", final.error
        assert helper.model.call_count > 0
        assert platform.requests == [("POST", f"/call-control/{call_id}/result")]
        assert platform.calls[call_id]["outcome"] == {"outcome": "confirmed"}

    def test_no_tool_without_an_outcome_schema(self):
        set_run_context(RunContext.model_validate(_wire("call_1", "t", schema=None)))
        control = current_call_control()
        assert control is not None
        assert control.report_tool() is None

    @pytest.mark.asyncio
    async def test_after_final_and_with_a_bad_token(self, platform):
        call_id, token = platform.seed(SCHEMA)
        tool = CallControl(
            url=f"https://api.timbal.ai/call-control/{call_id}", token=token, outcome_schema=SCHEMA
        ).report_tool()
        platform.finish(call_id)
        out = await tool(outcome="confirmed").collect()
        assert "already final" in out.output

        other_id, _ = platform.seed(SCHEMA)
        forged = CallControl(url=f"https://api.timbal.ai/call-control/{other_id}", token="wrong", outcome_schema=SCHEMA)
        out = await forged.report_tool()(outcome="confirmed").collect()
        assert "not available" in out.output
        assert platform.calls[other_id]["outcome"] is None

    def test_the_tool_exposes_the_outcome_schema(self):
        control = CallControl(url="https://x/calls/1", token="t", outcome_schema=SCHEMA)
        tool = control.report_tool()
        assert tool is not control.report_tool(), "fresh Tool instance per call so nest() never mutates shared state"
        other = CallControl(url="https://x/calls/2", token="u", outcome_schema={"type": "object"}).report_tool()
        assert other.anthropic_schema["input_schema"]["properties"] == {}
        assert tool.anthropic_schema["input_schema"]["properties"]["outcome"]["enum"] == [
            "confirmed",
            "declined",
            "callback_requested",
        ]
        assert "BEFORE saying goodbye" in tool.description

    @pytest.mark.asyncio
    async def test_helper_and_nested_agents_do_not_receive_report_tool(self):
        main_agent = Agent(name="caller", model=TestModel(responses=["ok"]))
        filler_agent = Agent(name="voice_filler", model=TestModel(responses=["un segundo"]))
        sub_agent = Agent(name="helper", model=TestModel(responses=["ok"]))
        sub_agent.nest("caller")

        control = CallControl(url="https://x/calls/1", token="t", outcome_schema=SCHEMA)
        token = _current_voice_session.set(
            SimpleNamespace(agent=main_agent, call_context={"user_number": "+34611"}, call_control=control)
        )
        try:
            main_tools, _ = await main_agent._resolve_tools(0)
            filler_tools, _ = await filler_agent._resolve_tools(0)
            sub_tools, _ = await sub_agent._resolve_tools(0)
            assert [t.name for t in main_tools] == ["report_call_outcome"]
            assert filler_tools == []
            assert sub_tools == []
        finally:
            _current_voice_session.reset(token)


class TestTelephonyStartFrame:
    def test_inbound_roles(self):
        from timbal.server.telephony import _call_context_from_start

        ctx = _call_context_from_start({"from": "+34611", "to": "+34930", "call_id": "CA1"}, {"lead": "42"})
        assert ctx["user_number"] == "+34611" and ctx["agent_number"] == "+34930"
        assert ctx["lead"] == "42"

    def test_outbound_roles(self):
        from timbal.server.telephony import _call_context_from_start

        ctx = _call_context_from_start({"from": "+34930", "to": "+34611"}, {"direction": "outbound"})
        assert ctx["user_number"] == "+34611" and ctx["agent_number"] == "+34930"

    def test_outbound_direction_is_preserved_in_call_context(self):
        from timbal.server.telephony import _call_context_from_start

        ctx = _call_context_from_start(
            {"from": "+34930", "to": "+34611", "call_id": "CA2"},
            {"direction": "outbound", "greeting": "Hola"},
        )
        assert ctx["direction"] == "outbound"
        assert "greeting" not in ctx
