import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.evals import display
from timbal.evals.models import Eval
from timbal.evals.runner import run_eval
from timbal.evals.validators.context import ValidationContext
from timbal.evals.validators.llm_base import LLMValidationResult, LLMValidator
from timbal.state import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.state.tracing.trace import Trace
from timbal.types.content import ToolUseContent
from timbal.types.message import Message


def weather(city):
    return {"weather": {"input": {"city": {"eq!": city}}}}


def trace(*cities):
    spans = Trace()
    spans["root"] = dict(call_id="root", parent_call_id=None, path="agent", t0=0, t1=100)
    for i, city in enumerate(cities):
        spans[str(i)] = dict(
            call_id=str(i),
            parent_call_id="root",
            path="agent.weather",
            t0=10 + i,
            t1=50 + i,
            input={"city": city},
            output=f"{city} forecast",
        )
    return spans


def build(flow):
    tool = Tool(name="agent", handler=lambda: None)
    return Eval(path="test.yaml", name="forecast", runnable=tool, **flow)


async def validate(case, spans):
    ctx = ValidationContext(trace=spans)
    assert case._validators and not case._invalid_validators
    for validator in case._validators:
        await validator(ctx)


@pytest.fixture(params=["parallel!", "seq!"])
def group(request):
    def make(steps):
        parallel = {"parallel!": steps}
        return build({"seq!": [parallel]} if request.param == "seq!" else parallel)

    return make


class TestParallel:
    @pytest.mark.parametrize("cities", [("Paris", "London"), ("London", "Paris")])
    async def test_order_does_not_bind_the_argument(self, group, cities):
        await validate(group(["weather", weather("Paris")]), trace(*cities))

    @pytest.mark.parametrize("second", ["weather", weather("Paris")])
    async def test_one_call_cannot_count_twice(self, group, second):
        with pytest.raises(AssertionError, match="weather"):
            await validate(group(["weather", second]), trace("Paris"))

    async def test_no_matching_city(self, group):
        with pytest.raises(AssertionError, match="Paris"):
            await validate(group(["weather", weather("Paris")]), trace("London", "Rome"))

    async def test_input_and_output_belong_to_one_call(self, group):
        step = weather("Paris")
        step["weather"]["output"] = {"eq!": "London forecast"}
        with pytest.raises(AssertionError, match="forecast|Paris"):
            await validate(group([step, "weather"]), trace("Paris", "London"))

    async def test_three_overlapping_expectations(self, group):
        starts_p = {"weather": {"input": {"city": {"starts_with!": "P"}}}}
        await validate(group(["weather", starts_p, weather("Paris")]), trace("Paris", "Porto", "London"))

    async def test_disjoint_calls_and_tolerance(self, group):
        spans = trace("Paris", "London")
        spans["0"].t1 = 10
        steps = ["weather", weather("Paris")]
        with pytest.raises(AssertionError, match="did not run in parallel"):
            await validate(group(steps), spans)
        await validate(group({"tolerance": 1, "spans": steps}), spans)

    async def test_tolerance_keeps_the_argument_check(self, group):
        with pytest.raises(AssertionError, match="Paris"):
            await validate(group({"tolerance": 1, "spans": ["weather", weather("Paris")]}), trace("Rome", "London"))

    async def test_two_constraints_cannot_share_the_only_paris_call(self, group):
        with pytest.raises(AssertionError, match="weather"):
            await validate(group([weather("Paris"), weather("Paris")]), trace("Paris", "London"))

    async def test_reassigns_a_chain_of_matches(self, group):
        prefix = {"weather": {"input": {"city": {"starts_with!": "P"}}}}
        suffix = {"weather": {"input": {"city": {"ends_with!": "o"}}}}
        await validate(group([prefix, suffix, weather("Paris")]), trace("Paris", "Porto", "Oslo"))

    async def test_a_valid_assignment_needs_only_one_judge_per_step(self, group, monkeypatch):
        judged = []

        async def judge(_self, value):
            judged.append(value)
            return LLMValidationResult(passes=True, reason="ok")

        monkeypatch.setattr(LLMValidator, "_evaluate_with_llm", judge)
        step = {"weather": {"output": {"prompt!": "Contains a forecast"}}}
        await validate(group([step, step, step]), trace("Paris", "Porto", "London"))
        assert judged == ["Paris forecast", "Porto forecast", "London forecast"]

    async def test_every_pair_must_overlap(self, group):
        spans = trace("Paris", "London", "Rome")
        spans["0"].t1 = 11
        with pytest.raises(AssertionError, match="did not run in parallel"):
            await validate(group(["weather"] * 3), spans)
        spans["0"].t1 = 12
        await validate(group(["weather"] * 3), spans)
        spans["0"].t1 = None
        await validate(group(["weather"] * 3), spans)

    async def test_reusing_an_eval_does_not_reuse_the_previous_assignment(self, group):
        case = group(["weather", weather("Paris")])
        await validate(case, trace("Paris", "London"))
        with pytest.raises(AssertionError, match="Paris"):
            await validate(case, trace("Rome", "London"))
        await validate(case, trace("London", "Paris"))

    async def test_a_later_unrelated_call_does_not_hide_an_overlapping_pair(self):
        spans = trace("Paris", "London", "Rome")
        spans["2"].t0, spans["2"].t1 = 60, 70
        await validate(build({"parallel!": ["weather", weather("Paris")]}), spans)
        with pytest.raises(AssertionError, match="Rome|parallel"):
            await validate(build({"parallel!": ["weather", weather("Rome")]}), spans)

    async def test_sequence_only_uses_the_calls_in_its_group(self):
        spans = trace("Paris", "Rome", "London", "Oslo")
        spans["0"].t1, spans["3"].t0 = 10, 52
        spec = ["...", {"parallel!": ["weather", weather("Rome")]}, weather("Oslo")]
        await validate(build({"seq!": spec}), spans)
        with pytest.raises(AssertionError, match="Paris|parallel"):
            await validate(build({"seq!": ["weather", {"parallel!": [weather("Paris"), "weather"]}, "weather"]}), spans)

    async def test_sequence_preserves_surrounding_order(self):
        spans = trace("Paris", "London", "Rome", "Oslo")
        spans["0"].path, spans["3"].path = "agent.start", "agent.end"
        pair = {"parallel!": ["weather", weather("London")]}
        await validate(build({"seq!": ["start", pair, "end"]}), spans)
        with pytest.raises(AssertionError, match="sequence"):
            await validate(build({"seq!": ["end", pair, "start"]}), spans)

    async def test_multiple_groups_do_not_reuse_each_others_checks(self):
        first = {"parallel!": ["weather", weather("Paris")]}
        second = {"parallel!": ["weather", weather("Oslo")]}
        case = build({"seq!": [first, second]})
        await validate(case, trace("Paris", "Rome", "Oslo", "London"))
        with pytest.raises(AssertionError, match="Paris"):
            await validate(case, trace("Oslo", "London", "Paris", "Rome"))

    async def test_child_check_stays_with_its_parent_call(self, group):
        spans = trace("Paris", "London")
        for parent, result in [("0", "rain"), ("1", "sun")]:
            spans[result] = dict(
                call_id=result, parent_call_id=parent, path="agent.weather.lookup", t0=15, t1=20, output=result
            )
        step = weather("Paris")
        step["weather"]["lookup"] = {"output": {"eq!": "rain"}}
        await validate(group(["weather", step]), spans)
        step["weather"]["lookup"] = {"output": {"eq!": "sun"}}
        with pytest.raises(AssertionError):
            await validate(group(["weather", step]), spans)

    async def test_missing_child_value_cannot_pass_a_negated_check(self, group):
        spans = trace("Paris")
        spans["x"] = dict(call_id="x", parent_call_id="0", path="agent.weather.lookup", t0=15, t1=20, output="rain")
        check = {"output": {"eq!": {"value": "rain", "negate": True}}}
        with pytest.raises(AssertionError, match="rain"):
            await validate(group([{"weather": {"lookup": check}}]), spans)

    async def test_nested_flow_can_read_grandchildren_stored_before_their_parent(self, group):
        spans = trace("Paris")
        spans["x"] = dict(call_id="x", parent_call_id="p", path="agent.weather.lookup.fetch", t0=17, t1=18)
        spans["p"] = dict(call_id="p", parent_call_id="0", path="agent.weather.lookup", t0=15, t1=20)
        await validate(group([{"weather": {"lookup": {"parallel!": ["fetch"]}}}]), spans)

    @pytest.mark.parametrize("nested", [False, True])
    async def test_runner_reports_selected_output_and_does_not_repeat_the_judge(self, monkeypatch, nested):
        judged = []

        async def judge(_self, value):
            judged.append(value)
            return LLMValidationResult(passes=True, reason="ok")

        async def forecast(city: str) -> str:
            await asyncio.sleep(0)
            return f"{city} forecast"

        monkeypatch.setattr(LLMValidator, "_evaluate_with_llm", judge)
        calls = [ToolUseContent(id=city, name="weather", input={"city": city}) for city in ("Paris", "London")]
        model = TestModel(responses=[Message(role="assistant", content=calls, stop_reason="tool_use"), "done"])
        store = InMemoryTracingProvider.configured(_storage={})
        monkeypatch.setattr("timbal.evals.runner.RunContext", lambda: RunContext(tracing_provider=store))
        agent = Agent(name="agent", model=model, tools=[Tool(name="weather", handler=forecast)], tracing_provider=store)
        step = weather("Paris")
        step["weather"]["output"] = {"prompt!": "Contains a forecast"}
        flow = {"seq!": ["llm", {"parallel!": ["weather", step]}, "llm"]}
        if nested:
            call = ToolUseContent(id="delegate", name="agent", input={"prompt": "go"})
            model = TestModel(responses=[Message(role="assistant", content=[call], stop_reason="tool_use"), "done"])
            agent = Agent(name="team", model=model, tools=[agent], tracing_provider=store)
            flow = {"parallel!": [{"agent": flow}]}
        case = Eval(
            name="cities",
            path="test.yaml",
            runnable=agent,
            params={"prompt": "go"},
            **flow,
        )
        result = await run_eval(case)
        assert result.passed, (result.error, result.validator_results)
        assert judged == ["Paris forecast"]
        expected = ["seq!", "eq!", "prompt!"]
        assert [r.name for r in result.validator_results] == (["parallel!", *expected] if nested else expected)
        assert all(r.evaluated and r.passed for r in result.validator_results)
        assert result.validator_results[-1].actual_value == "Paris forecast"
        with display.console.capture() as output:
            display.print_eval_result(result)
        assert output.get().count("prompt!") == 1
        path = "team.agent.weather" if nested else "agent.weather"
        assert len(next(iter(store._storage.values())).get_path(path)) == 2
