"""A workflow resumes only the winning branch and reuses its completed steps."""

import asyncio

import pytest
from timbal import Tool, Workflow, suspend
from timbal.state import RunContext, get_run_context, set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.approval import Cancel
from timbal.types.events import OutputEvent


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def provider(request, tmp_path):
    if request.param == "memory":
        return InMemoryTracingProvider.configured(_storage={})
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(path=tmp_path / "trace.jsonl")
    return SqliteTracingProvider.configured(path=tmp_path / "trace.db")


def parallel(provider, first, second, effects):
    def step(name, kind):
        def act():
            if kind == "question":
                suspend({"q": name})
            effects.append(name)
            return name

        return Tool(name=name, handler=act, requires_approval=kind == "approval")

    return Workflow(name="flow", tracing_provider=provider).step(step("a", first)).step(step("b", second))


def answers(output):
    return {
        item["runnable_name"]: item[key]
        for field, key in (("pending_interactions", "interaction_id"), ("pending_approvals", "approval_id"))
        for item in output.metadata.get(field, [])
    }


@pytest.mark.parametrize("first", ["question", "approval"])
@pytest.mark.parametrize("second", ["question", "approval"])
async def test_lost_claim_cannot_be_resumed_through_a_sibling(provider, first, second):
    effects = []
    flow = parallel(provider, first, second, effects)
    original = await flow().collect()
    keys = answers(original)
    assert keys.keys() == {"a", "b"}
    decision = {keys["a"]: True}
    winner = await flow(parent_id=original.run_id, resume=decision).collect()
    assert answers(winner) == {"b": keys["b"]}
    assert winner.status.reason == ("input_required" if second == "question" else "approval_required")

    lost = await flow(parent_id=original.run_id, resume=decision).collect()
    reason = "interaction_already_claimed" if first == "question" else "approval_already_claimed"
    assert (lost.status.code, lost.status.reason) == ("cancelled", reason)
    assert not answers(lost)
    assert effects == ["a"]

    # Keep both child spans for the audit trail without advertising sibling B as actionable.
    context = RunContext(parent_id=lost.run_id, tracing_provider=provider)
    context._trace = await provider.get(context)
    assert context._trace.get_path("flow.b")[0].model_dump()["status"]["reason"] == winner.status.reason
    assert context.pending_approvals() == context.pending_interactions() == []

    # A client can still have B's id from the original stream. It cannot reopen the losing branch.
    retry = await flow(parent_id=lost.run_id, resume={keys["b"]: True}).collect()
    assert retry.status.reason == reason and not answers(retry)
    assert effects == ["a"]
    valid = await flow(parent_id=winner.run_id, resume={keys["b"]: True}).collect()
    assert valid.status.code == "success" and not answers(valid)
    assert effects == ["a", "b"]


@pytest.mark.parametrize("first", ["question", "approval"])
async def test_racing_resumes_leave_one_branch_waiting(provider, first):
    effects = []
    flow = parallel(provider, first, "question", effects)
    original = await flow().collect()
    keys = answers(original)

    async def submit():
        set_run_context(None)
        return await flow(parent_id=original.run_id, resume={keys["a"]: True}).collect()

    results = await asyncio.gather(submit(), submit())
    reason = "interaction_already_claimed" if first == "question" else "approval_already_claimed"
    assert {out.status.reason for out in results} == {"input_required", reason}
    assert [answers(out) for out in results if out.status.reason == "input_required"] == [{"b": keys["b"]}]
    assert not answers(next(out for out in results if out.status.reason == reason))
    assert effects == ["a"]


@pytest.mark.parametrize("stop_first", [False, True])
async def test_sibling_pause_cannot_override_a_cancel_in_either_order(stop_first):
    provider = InMemoryTracingProvider.configured(_storage={})
    effects = []
    ready = asyncio.Event()
    delayed = False

    async def a():
        if delayed and not stop_first:
            await ready.wait()
        effects.append(suspend({"q": "a"}))

    async def b():
        if delayed and stop_first:
            await ready.wait()
        effects.append(suspend({"q": "b"}))

    flow = Workflow(name="flow", tracing_provider=provider).step(a).step(b)
    original = await flow().collect()
    delayed = True
    set_run_context(None)
    events = []
    async with asyncio.timeout(5):
        async for event in flow(parent_id=original.run_id, resume={answers(original)["a"]: Cancel(reason="stop")}):
            if isinstance(event, OutputEvent):
                events.append(event)
                ready.set()
    assert events[0].path == ("flow.a" if stop_first else "flow.b")
    assert events[-1].status.reason == "cancelled" and events[-1].status.message == "stop"
    assert not effects and not get_run_context().pending_interactions()


async def test_completed_steps_survive_several_pauses_and_feed_the_join(provider):
    effects = []

    def step(name):
        def ask():
            answer = suspend({"q": name})
            effects.append(name)
            return {"values": [answer]}

        return Tool(name=name, handler=ask)

    def combine(a: dict, b: dict, c: dict):
        effects.append("join")
        return a["values"] + b["values"] + c["values"]

    def build():
        return (
            Workflow(name="flow", tracing_provider=provider)
            .step(step("a"))
            .step(step("b"))
            .step(step("c"))
            .step(
                combine,
                a=lambda: get_run_context().step_span("a").output,
                b=lambda: get_run_context().step_span("b").output,
                c=lambda: get_run_context().step_span("c").output,
            )
        )

    original = await build()().collect()
    keys = answers(original)
    first = await build()(parent_id=original.run_id, resume={keys["b"]: 2}).collect()
    assert answers(first).keys() == {"a", "c"}
    again = await build()(parent_id=first.run_id).collect()
    assert answers(again) == answers(first)
    second = await build()(parent_id=again.run_id, resume={keys["a"]: 1}).collect()
    assert answers(second) == {"c": keys["c"]}
    last = await build()(parent_id=second.run_id, resume={keys["c"]: 3}).collect()
    assert last.status.code == "success" and last.output == [1, 2, 3]
    assert not answers(last) and effects == ["b", "a", "c", "join"]

    retry = await build()(parent_id=second.run_id, resume={keys["c"]: 4}).collect()
    assert retry.status.reason == "interaction_already_claimed"
    assert effects == ["b", "a", "c", "join"]

    fresh = await build()(parent_id=last.run_id).collect()
    assert answers(fresh) == keys


async def test_successful_predecessor_is_reused_and_traced_without_repeating_its_effect(provider):
    effects = []

    def issue():
        effects.append("issued")
        return {"receipt": [42]}

    def confirm(receipt: dict):
        effects.append(receipt["receipt"].pop())
        return "ok"

    flow = (
        Workflow(name="flow", tracing_provider=provider)
        .step(issue)
        .step(
            Tool(handler=confirm, requires_approval=True),
            receipt=lambda: get_run_context().step_span("issue").output,
        )
    )
    first = await flow().collect()
    result = await flow(parent_id=first.run_id, resume={answers(first)["confirm"]: True}).collect()
    assert result.status.code == "success" and result.output == "ok"
    assert effects == ["issued", 42]
    current = get_run_context()
    restored = current._trace.get_path("flow.issue")
    assert len(restored) == 1 and restored[0].parent_call_id == current.root_span().call_id
    assert restored[0].metadata["reused_from"] == first.run_id and not restored[0].usage
    parent = await provider.get(RunContext(parent_id=first.run_id, tracing_provider=provider))
    assert parent.get_path("flow.issue")[0].output == {"receipt": [42]}


@pytest.mark.parametrize("damage", ["input", "output", "metadata", "shape", "lossy", "none"])
async def test_validate_completed_work_before_the_remaining_effects(provider, damage):
    from timbal.guardrails import trace_redactor

    effects = []
    secret = "a@example.com"

    def drop_progress(value):
        if isinstance(value, dict):
            value.pop("workflow_progress", None)
        return value

    if damage in ("output", "none"):
        provider = provider.configured(_trace_redactor=trace_redactor())
    elif damage == "metadata":
        provider = provider.configured(_trace_redactor=drop_progress)

    def issue():
        effects.append("issued")
        if damage == "lossy":
            return (42,)
        return secret if damage == "output" else "receipt"

    def send(account: int):
        effects.append(account)
        return "sent"

    flow = Workflow(name="flow", tracing_provider=provider).step(issue).step(Tool(handler=send, requires_approval=True))
    first = await flow(account=1).collect()
    if damage == "shape":
        flow.step(Tool(name="extra", handler=lambda: effects.append("extra")))
    result = await flow(
        account=2 if damage == "input" else 1, parent_id=first.run_id, resume={answers(first)["send"]: True}
    ).collect()
    if damage == "none":
        assert result.status.code == "success" and effects == ["issued", 1]
    else:
        assert result.status.code == "cancelled" and result.status.reason == "workflow_resume_unavailable"
        assert not answers(result) and effects == ["issued"]
    if damage == "output":
        import json

        parent = await provider.get(RunContext(parent_id=first.run_id, tracing_provider=provider))
        assert secret not in json.dumps(parent.model_dump(), default=str)


async def test_stale_answer_cannot_restart_a_completed_workflow(provider):
    effects = []
    flow = parallel(provider, "question", "approval", effects)
    first = await flow().collect()
    values = dict.fromkeys(answers(first).values(), True)
    done = await flow(parent_id=first.run_id, resume=values).collect()
    assert done.status.code == "success" and sorted(effects) == ["a", "b"]
    retry = await flow(parent_id=done.run_id, resume=values).collect()
    assert retry.status.reason == "workflow_resume_unavailable"
    assert sorted(effects) == ["a", "b"]


@pytest.mark.parametrize("recover", [True, False])
async def test_a_partial_parent_read_must_recover_the_completed_step_before_dispatch(recover):
    from timbal.state.tracing.trace import Trace

    class Projected(InMemoryTracingProvider):
        @classmethod
        async def get(cls, context):
            full = await super().get(context)
            if full is None:
                return None
            return Trace([full[full._root_call_id].model_dump()])

        @classmethod
        async def get_strict(cls, context):
            return await super().get(context) if recover else None

    effects = []
    provider = Projected.configured(_storage={})
    flow = parallel(provider, "approval", "approval", effects)
    first = await flow().collect()
    keys = answers(first)
    partial = await flow(parent_id=first.run_id, resume={keys["a"]: True}).collect()
    assert effects == ["a"]
    result = await flow(parent_id=partial.run_id, resume={keys["b"]: True}).collect()
    if recover:
        assert result.status.code == "success" and effects == ["a", "b"]
    else:
        assert result.status.reason == "workflow_resume_unavailable" and effects == ["a"]


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("parent", ["missing", "legacy", "projected", "root_only"])
@pytest.mark.parametrize("answer", [True, False])
async def test_missing_progress_cannot_repeat_an_effect(provider, kind, parent, answer, monkeypatch):
    from timbal.state.tracing.trace import Trace

    effects = []

    def issue():
        effects.append("issue")

    def confirm():
        if kind == "question":
            suspend({"q": "Proceed?"})
        effects.append("confirm")

    flow = Workflow(name="flow", tracing_provider=provider).step(issue)
    flow.step(Tool(handler=confirm, requires_approval=kind == "approval"), depends_on=["issue"])
    first = await flow().collect()
    assert answers(first).keys() == {"confirm"} and effects == ["issue"]
    values = {answers(first)["confirm"]: True} if answer else {}

    # Before checkpoints, only the full trace showed that issue had already run.
    trace = await provider.get(RunContext(parent_id=first.run_id, tracing_provider=provider))
    root = trace[trace._root_call_id]
    del root.metadata["workflow_progress"]
    projection = Trace([root.model_dump()])

    async def read(_cls, _context):
        if parent == "missing":
            return None
        return trace if parent == "legacy" else projection

    async def strict(_cls, _context):
        if parent == "missing":
            return None
        return projection if parent == "root_only" else trace

    with monkeypatch.context() as patch:
        patch.setattr(provider, "get", classmethod(read))
        patch.setattr(provider, "get_strict", classmethod(strict))
        again = await flow(parent_id=first.run_id, resume=values).collect()
    assert again.status.reason == "workflow_resume_unavailable" and not answers(again)
    assert effects == ["issue"]
    fresh = await flow().collect()
    assert answers(fresh) and effects == ["issue", "issue"]


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize("case", ["crash", "untyped", "custom", "nested", "early_exit", "resolved_root"])
async def test_legacy_pause_requires_evidence_that_no_step_finished(case, answer):
    from timbal.errors import EarlyExit
    from timbal.state.tracing.trace import Trace

    provider = InMemoryTracingProvider.configured(_storage={})
    effects = []

    def issue():
        effects.append("issue")
        if case == "early_exit":
            raise EarlyExit(propagate=False)

    def confirm():
        effects.append("confirm")

    flow = Workflow(name="flow", tracing_provider=provider, requires_approval=case == "resolved_root")
    if case == "custom":
        flow.metadata["type"] = "BillingFlow"
    steps = flow
    if case == "nested":
        steps = Workflow(name="inner")
    steps.step(issue).step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"])
    if case == "nested":
        flow.step(steps)

    values = {}
    if case == "resolved_root":
        gate = await flow().collect()
        values[answers(gate)["flow"]] = True
        paused = await flow(parent_id=gate.run_id, resume=values).collect()
    else:
        paused = await flow().collect()
    values[answers(paused)["confirm"]] = True
    assert effects == ["issue"]

    # Simulate the records available from a writer that predates workflow checkpoints.
    trace = provider._storage[paused.run_id]
    records = trace.model_dump()
    root = records[0]
    root["metadata"].pop("workflow_progress", None)
    root["metadata"].pop("workflow_empty", None)
    if case == "untyped":
        root["metadata"].pop("type", None)
    if case in ("crash", "untyped"):
        # The worker died after the predecessor was saved, before publishing the root.
        root.update(status=None, t1=None, output=None)
        records = records[:2]
    elif case == "resolved_root":
        # The root gate had been approved. The root is now waiting on its child's gate.
        records = records[:1]
    provider._storage[paused.run_id] = Trace(records)
    result = await flow(parent_id=paused.run_id, resume=values if answer else {}).collect()
    assert effects == ["issue"]
    assert result.status.reason == "workflow_resume_unavailable" and not answers(result)


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("prior", [False, True])
async def test_root_gate_cannot_replace_the_checkpoint_with_an_empty_pause(provider, kind, prior):
    effects = []

    def issue():
        effects.append("issue")
        return "receipt"

    def confirm(receipt: str):
        if kind == "question":
            suspend({"q": "Proceed?"})
        effects.append(receipt)

    flow = Workflow(name="flow", tracing_provider=provider, requires_approval=True)
    if prior:
        flow.step(issue)
    flow.step(
        Tool(handler=confirm, requires_approval=kind == "approval"),
        receipt=(lambda: get_run_context().step_span("issue").output) if prior else "receipt",
    )
    gate = await flow().collect()
    root = answers(gate)["flow"]
    paused = await flow(parent_id=gate.run_id, resume={root: True}).collect()
    child = answers(paused)["confirm"]
    before = ["issue"] if prior else []
    assert effects == before
    both = {root: True, child: True}

    # A new root gate must never become a way to start the completed predecessor again.
    partial = await flow(parent_id=paused.run_id, resume={child: True}).collect()
    retry = await flow(parent_id=partial.run_id, resume=both).collect()
    reask = await flow(parent_id=partial.run_id).collect()
    assert reask.status.reason == "workflow_resume_unavailable" and not answers(reask)
    assert effects == before
    assert partial.status.reason == retry.status.reason == "workflow_resume_unavailable"
    assert not answers(partial) and not answers(retry)

    # The original checkpoint and both decisions must still be usable once.
    valid = await flow(parent_id=paused.run_id, resume=both).collect()
    duplicate = await flow(parent_id=paused.run_id, resume=both).collect()
    assert valid.status.code == "success" and duplicate.status.code == "cancelled"
    assert effects == before + ["receipt"]


@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("prior", [False, True])
async def test_nested_pause_only_restarts_when_no_inner_step_completed(provider, prior, sibling):
    effects = []

    def issue():
        effects.append("issue")

    def confirm():
        effects.append("confirm")

    def other():
        effects.append("other")

    inner = Workflow(name="inner")
    if prior:
        inner.step(issue)
    inner.step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"] if prior else [])
    flow = Workflow(name="outer", tracing_provider=provider).step(inner)
    if sibling:
        flow.step(other)

    paused = await flow().collect()
    before = effects.copy()
    result = await flow(parent_id=paused.run_id, resume={answers(paused)["confirm"]: True}).collect()
    if prior:
        assert result.status.reason == "workflow_resume_unavailable" and effects == before
    else:
        assert result.status.code == "success" and effects == before + ["confirm"]


@pytest.mark.parametrize("answer", [True, False])
async def test_missing_nested_pause_cannot_repeat_an_effect(provider, monkeypatch, answer):
    from timbal.core._workflow_resume import _graph
    from timbal.state.tracing.trace import Trace

    effects = []

    def issue():
        effects.append("issue")

    def confirm():
        effects.append("confirm")

    def sibling():
        effects.append("sibling")

    inner = Workflow(name="inner").step(issue)
    inner.step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"])
    flow = Workflow(name="outer", tracing_provider=provider).step(inner).step(sibling)
    paused = await flow().collect()
    values = {answers(paused)["confirm"]: True} if answer else {}
    before = effects.copy()
    assert sorted(before) == ["issue", "sibling"]

    # Older writers checkpointed the sibling even though the nested workflow had completed work.
    trace = await provider.get(RunContext(parent_id=paused.run_id, tracing_provider=provider))
    root = trace[trace._root_call_id].model_dump()
    saved = trace.get_path("outer.sibling")[0]
    root["metadata"]["workflow_progress"] = {"graph": _graph(flow._steps), "completed": {"sibling": saved.call_id}}
    partial = Trace([root, saved.model_dump()])

    async def read(_cls, _context):
        return partial

    monkeypatch.setattr(provider, "get", classmethod(read))
    monkeypatch.setattr(provider, "get_strict", classmethod(read))
    result = await flow(parent_id=paused.run_id, resume=values).collect()
    assert result.status.reason == "workflow_resume_unavailable" and not answers(result)
    assert effects == before


@pytest.mark.parametrize("skipped", [True, False])
async def test_unstarted_nested_workflow_can_resume(provider, skipped):
    effects = []

    def issue():
        effects.append("issue")

    def confirm():
        effects.append("confirm")

    def finish():
        effects.append("finish")

    flow = Workflow(name="outer", tracing_provider=provider).step(issue)
    flow.step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"])
    inner = Workflow(name="inner").step(finish)
    if skipped:
        flow.step(inner, when=lambda: False)
    else:
        flow.step(inner, depends_on=["confirm"])
    paused = await flow().collect()
    result = await flow(parent_id=paused.run_id, resume={answers(paused)["confirm"]: True}).collect()
    assert result.status.code == "success"
    assert effects == (["issue", "confirm"] if skipped else ["issue", "confirm", "finish"])


@pytest.mark.parametrize("old_type", ["subclass", "BillingFlow", "Agent", "Tool"])
@pytest.mark.parametrize("unfinished", [False, True])
async def test_reasking_after_a_workflow_type_change_cannot_replay_work(provider, old_type, unfinished, monkeypatch):
    from timbal.state.tracing.trace import Trace

    class InvoiceFlow(Workflow):
        pass

    effects = []

    def issue():
        effects.append("issue")

    def confirm():
        effects.append("confirm")

    def build(cls=Workflow, **kwargs):
        flow = cls(name="invoice", tracing_provider=provider, **kwargs).step(issue)
        return flow.step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"])

    old = build(InvoiceFlow) if old_type == "subclass" else build(metadata={"type": old_type})
    paused = await old().collect()
    assert effects == ["issue"] and answers(paused).keys() == {"confirm"}

    # A previous deployment left completed work under a different display name for the runnable type.
    trace = await provider.get(RunContext(parent_id=paused.run_id, tracing_provider=provider))
    records = trace.model_dump()
    root = records[0]
    root["metadata"].pop("workflow_progress")
    if unfinished:
        root.update(status=None, t1=None, output=None)
        records = records[:2]
    full = Trace(records)
    projection = Trace([root])

    async def read(_cls, _context):
        return projection

    async def strict(_cls, _context):
        return full

    monkeypatch.setattr(provider, "get", classmethod(read))
    monkeypatch.setattr(provider, "get_strict", classmethod(strict))
    again = await build()(parent_id=paused.run_id).collect()
    assert effects == ["issue"]
    assert again.status.reason == "workflow_resume_unavailable" and not answers(again)


@pytest.mark.parametrize("gated", [False, True])
async def test_paused_agent_does_not_block_same_name_workflow(provider, gated):
    from timbal import Agent
    from timbal.core.test_model import TestModel
    from timbal.types.content import ToolUseContent
    from timbal.types.message import Message

    effects = []

    def charge():
        effects.append("charge")

    def report():
        effects.append("report")

    call = ToolUseContent(id="t1", name="charge", input={})
    request = Message(role="assistant", content=[call], stop_reason="tool_use")
    agent = Agent(
        name="billing",
        model=TestModel(responses=[request, "done"]),
        tools=[Tool(handler=charge, requires_approval=True)],
        tracing_provider=provider,
    )
    paused = await agent(prompt="charge").collect()
    assert answers(paused).keys() == {"charge"}

    flow = Workflow(name="billing", tracing_provider=provider, requires_approval=gated).step(report)
    fresh = await flow().collect()  # Inherits the session, including the agent's parent ID.
    if gated:
        assert fresh.status.reason == "approval_required" and not effects
        fresh = await flow(parent_id=fresh.run_id, resume={answers(fresh)["billing"]: True}).collect()
    assert fresh.status.code == "success" and effects == ["report"]

    # The workflow has not consumed the agent's original approval.
    await agent(prompt="charge", parent_id=paused.run_id, resume={answers(paused)["charge"]: True}).collect()
    assert effects == ["report", "charge"]


@pytest.mark.parametrize("decision", [False, Cancel()])
async def test_same_name_workflow_can_chain_from_stopped_tool(provider, decision):
    def charge():
        raise AssertionError("The denied tool must not run")

    def report():
        return "ok"

    tool = Tool(name="billing", handler=charge, requires_approval=True, tracing_provider=provider)
    first = await tool().collect()
    stopped = await tool(parent_id=first.run_id, resume={answers(first)["billing"]: decision}).collect()
    assert stopped.status.reason in ("approval_denied", "cancelled")
    result = await Workflow(name="billing", tracing_provider=provider).step(report)(parent_id=stopped.run_id).collect()
    assert result.status.code == "success" and result.output == "ok"


async def test_same_name_workflow_can_chain_from_unfinished_tool(provider):
    from timbal.state.tracing.span import Span

    parent = RunContext(tracing_provider=provider)
    parent._trace["tool"] = Span(path="billing", call_id="tool", t0=1, metadata={"type": "Tool"})
    await provider.put(parent)

    def report():
        return "ok"

    flow = Workflow(name="billing", tracing_provider=provider).step(report)
    result = await flow(parent_id=parent.id).collect()
    assert result.status.code == "success" and result.output == "ok"


async def test_fresh_workflow_after_denied_root_approval(provider):
    effects = []

    def send(item: str):
        effects.append(item)

    flow = Workflow(name="flow", tracing_provider=provider, requires_approval=True).step(send)
    first = await flow(item="one").collect()
    denied = await flow(item="one", parent_id=first.run_id, resume={answers(first)["flow"]: False}).collect()
    assert denied.status.reason == "approval_denied"

    fresh = await flow(item="two").collect()
    assert fresh.status.reason == "approval_required" and not effects
    done = await flow(item="two", parent_id=fresh.run_id, resume={answers(fresh)["flow"]: True}).collect()
    assert done.status.code == "success" and effects == ["two"]


async def test_root_gate_reask_before_any_steps_uses_only_the_session_and_claim_reads():
    reads = []

    class Store(InMemoryTracingProvider):
        @classmethod
        async def get(cls, context):
            reads.append(context.parent_id)
            return await super().get(context)

    effects = []

    def send():
        effects.append("sent")

    flow = Workflow(name="flow", tracing_provider=Store.configured(_storage={}), requires_approval=True).step(send)
    first = await flow().collect()
    key = answers(first)["flow"]
    again = await flow(parent_id=first.run_id).collect()
    assert answers(again) == {"flow": key} and not effects
    done = await flow(parent_id=again.run_id, resume={key: True}).collect()
    assert done.status.code == "success" and effects == ["sent"]
    assert reads == [first.run_id, first.run_id, again.run_id, again.run_id]
    duplicate = await flow(parent_id=first.run_id, resume={key: True}).collect()
    assert duplicate.status.reason == "approval_already_claimed" and effects == ["sent"]


@pytest.mark.parametrize("gate_on_root", [True, False])
async def test_legacy_first_approval_can_resume_without_completed_steps(provider, gate_on_root, monkeypatch):
    effects = []

    def send():
        effects.append("sent")

    flow = Workflow(name="flow", tracing_provider=provider, requires_approval=gate_on_root)
    flow.step(Tool(handler=send, requires_approval=not gate_on_root))
    first = await flow().collect()
    trace = await provider.get(RunContext(parent_id=first.run_id, tracing_provider=provider))
    trace[trace._root_call_id].metadata.pop("workflow_empty", None)

    async def legacy(_cls, _context):
        return trace

    monkeypatch.setattr(provider, "get", classmethod(legacy))
    monkeypatch.setattr(provider, "get_strict", classmethod(legacy))
    key = answers(first)["flow" if gate_on_root else "send"]
    result = await flow(parent_id=first.run_id, resume={key: True}).collect()
    assert result.status.code == "success" and effects == ["sent"]


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("lossy", [False, True])
async def test_later_step_mutated_a_completed_result_before_pause(provider, kind, lossy):
    effects = []

    def issue():
        effects.append("issue")
        # A rounded float must still block replay even if it is popped before the pause.
        return {"receipts": [1.123456789012 if lossy else "r42", "r43"]}

    def take(batch: dict):
        effects.append("take")
        return str(batch["receipts"].pop(0))

    def confirm(receipt: str):
        if kind == "question":
            suspend({"q": "Proceed?"})
        effects.append(receipt)
        return "ok"

    flow = Workflow(name="flow", tracing_provider=provider).step(issue)
    flow.step(take, batch=lambda: get_run_context().step_span("issue").output)
    flow.step(
        Tool(handler=confirm, requires_approval=kind == "approval"),
        receipt=lambda: get_run_context().step_span("take").output,
    )
    first = await flow().collect()
    result = await flow(parent_id=first.run_id, resume={answers(first)["confirm"]: True}).collect()
    if lossy:
        assert result.status.reason == "workflow_resume_unavailable" and effects == ["issue", "take"]
        return
    assert result.status.code == "success" and effects == ["issue", "take", "r42"]
    trace = get_run_context()._trace
    expected = {"receipts": ["r42", "r43"]}
    assert trace.get_path("flow.issue")[0].output == expected
    assert trace.get_path("flow.take")[0].input == {"batch": expected}


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("case", ["rounded", "cycle"])
async def test_completed_input_checked_before_mutation(provider, kind, case, caplog):
    # Exercise OutputEvent serialization even when no earlier test configured logging.
    caplog.set_level("INFO", logger="timbal.core.runnable")
    effects = []

    def issue(batch: dict):
        effects.append(batch["rows"].pop())
        return {"payload": []}

    def amend(data: dict):
        if case == "cycle":
            data["payload"].append(data["payload"])
        return "ready"

    def confirm():
        if kind == "question":
            suspend({"q": "Proceed?"})
        effects.append(get_run_context().step_span("issue").input["batch"]["rows"][0])

    amount = 1.123456789012 if case == "rounded" else 1.0
    flow = Workflow(name="flow", tracing_provider=provider)
    flow.step(issue, batch=lambda: {"rows": [amount]})
    flow.step(amend, data=lambda: get_run_context().step_span("issue").output)
    flow.step(Tool(handler=confirm, requires_approval=kind == "approval"), depends_on=["amend"])
    first = await flow().collect()
    assert first.status.code == "cancelled" and answers(first).keys() == {"confirm"}
    result = await flow(parent_id=first.run_id, resume={answers(first)["confirm"]: True}).collect()
    if case == "rounded":
        assert result.status.reason == "workflow_resume_unavailable" and effects == [amount]
    else:
        assert result.status.code == "success" and effects == [amount, amount]
        assert get_run_context()._trace.get_path("flow.issue")[0].output == {"payload": []}


@pytest.mark.parametrize("where", ["input", "output"])
@pytest.mark.parametrize("kind", ["counter", "defaultdict", "ordered", "list", "plain"])
async def test_equal_but_lossy_nested_containers_are_not_replayed(provider, where, kind):
    from collections import Counter, OrderedDict, defaultdict

    class Rows(list):
        pass

    effects = []

    def data():
        item = {
            "counter": Counter(x=1),
            "defaultdict": defaultdict(int, x=1),
            "ordered": OrderedDict(x=1),
            "list": Rows([1]),
            "plain": {"x": 1},
        }[kind]
        return {"rows": [item]}

    def issue(batch: dict):
        effects.append("issued")
        return data() if where == "output" else len(batch["rows"])

    def confirm():
        span = get_run_context().step_span("issue")
        batch = span.input["batch"] if where == "input" else span.output
        effects.append(type(batch["rows"][0]))

    flow = Workflow(name="flow", tracing_provider=provider)
    flow.step(issue, batch=lambda: data() if where == "input" else {})
    flow.step(Tool(handler=confirm, requires_approval=True), depends_on=["issue"])
    first = await flow().collect()
    result = await flow(parent_id=first.run_id, resume={answers(first)["confirm"]: True}).collect()
    if kind == "plain":
        assert result.status.code == "success" and effects == ["issued", dict]
    else:
        assert result.status.reason == "workflow_resume_unavailable" and effects == ["issued"]


async def test_an_explicit_resume_cannot_restart_steps_when_the_parent_is_missing():
    effects = []
    provider = InMemoryTracingProvider.configured(_storage={})
    flow = parallel(provider, "approval", "approval", effects)
    first = await flow().collect()
    provider._storage.clear()
    result = await flow(parent_id=first.run_id, resume={answers(first)["a"]: True}).collect()
    assert result.status.reason == "workflow_resume_unavailable" and effects == []


async def test_changed_question_identity_stops_workflow_before_reissuing_a_sibling(provider):
    effects = []

    def redact(value):
        if isinstance(value, dict) and value.get("suspension", {}).get("payload") == {"q": "a"}:
            del value["suspension"]
        return value

    flow = parallel(provider.configured(_trace_redactor=redact), "question", "question", effects)
    original = await flow().collect()
    keys = answers(original)
    refused = await flow(parent_id=original.run_id, resume={keys["a"]: True}).collect()
    assert refused.status.reason == "resume_input_changed"
    assert not effects and not answers(refused)
    stale = await flow(parent_id=refused.run_id, resume={keys["b"]: True}).collect()
    assert stale.status.reason == "resume_input_changed"
    assert not effects and not answers(stale)


@pytest.mark.parametrize("early", [False, True])
async def test_completed_agent_supplies_a_message_after_resume(provider, early):
    from timbal import Agent
    from timbal.core.test_model import TestModel
    from timbal.types.message import Message

    effects = []
    model = TestModel(responses=["data"])

    def charge(key: str):
        effects.append(key)
        return "ok"

    def build():
        return (
            Workflow(name="flow", tracing_provider=provider)
            .step(Agent(name="issue", model=model), prompt="go")
            .step(
                Tool(handler=charge, requires_approval=True),
                key=lambda: get_run_context().step_span("issue").output.content[0].text,
            )
        )

    if early:
        run_id, key = await close_on_card(build())
    else:
        first = await build()().collect()
        run_id, key = first.run_id, answers(first)["charge"]

    # A second pause must carry the type and the original gate into another run.
    again = await build()(parent_id=run_id).collect()
    assert again.status.reason == "approval_required" and answers(again) == {"charge": key}
    result = await build()(parent_id=again.run_id, resume={key: True}).collect()
    assert result.status.code == "success" and result.output == "ok"
    restored = get_run_context()._trace.get_path("flow.issue")[0]
    assert isinstance(restored.output, Message) and restored.output.collect_text() == "data"
    assert restored.output.stop_reason == "end_turn"
    assert restored.metadata["reused_from"] == again.run_id and not restored.usage
    assert restored.model_dump()["output"]["content"][0]["text"] == "data"
    retry = await build()(parent_id=run_id, resume={key: True}).collect()
    assert retry.status.reason == "approval_already_claimed"
    assert model.call_count == 1 and effects == ["data"]


async def close_on_card(flow):
    from timbal.types.events import ApprovalEvent, InteractionEvent

    stream = flow()
    try:
        async for event in stream:
            if isinstance(event, ApprovalEvent):
                return event.run_id, event.approval_id
            if isinstance(event, InteractionEvent):
                return event.run_id, event.interaction_id
        pytest.fail("No approval or question was emitted")
    finally:
        await stream.aclose()


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("parallel", [False, True])
async def test_closing_at_a_card_retains_completed_steps(provider, kind, parallel):
    effects = []

    def issue():
        effects.append("issue")
        return {"role": "assistant", "content": "data"}

    def charge(key: str):
        if kind == "question":
            suspend({"q": "Proceed?"})
        effects.append(key)
        return "ok"

    flow = Workflow(name="flow", tracing_provider=provider).step(issue)
    if parallel:
        flow.step(Tool(name="sibling", handler=lambda: "done"))
    flow.step(
        Tool(handler=charge, requires_approval=kind == "approval"),
        key=lambda: get_run_context().step_span("issue").output["content"],
    )
    run_id, key = await close_on_card(flow)
    assert effects == ["issue"]
    parent = await provider.get(RunContext(parent_id=run_id, tracing_provider=provider))
    progress = parent[parent._root_call_id].metadata["workflow_progress"]
    assert progress["completed"]["issue"] == parent.get_path("flow.issue")[0].call_id
    result = await flow(parent_id=run_id, resume={key: True}).collect()
    assert result.status.code == "success"
    assert get_run_context()._trace.get_path("flow.issue")[0].metadata["reused_from"] == run_id
    retry = await flow(parent_id=run_id, resume={key: True}).collect()
    assert retry.status.reason == ("approval_already_claimed" if kind == "approval" else "interaction_already_claimed")
    assert effects == ["issue", "data"]


async def test_redacted_agent_output_cannot_be_restored_on_early_close(provider):
    import json

    from timbal import Agent
    from timbal.core.test_model import TestModel
    from timbal.guardrails import trace_redactor

    provider = provider.configured(_trace_redactor=trace_redactor())
    model = TestModel(responses=["a@example.com"])
    effects = []

    def send():
        effects.append("sent")

    flow = (
        Workflow(name="flow", tracing_provider=provider)
        .step(Agent(name="issue", model=model), prompt="go")
        .step(Tool(handler=send, requires_approval=True), depends_on=["issue"])
    )
    run_id, key = await close_on_card(flow)
    parent = await provider.get(RunContext(parent_id=run_id, tracing_provider=provider))
    assert "a@example.com" not in json.dumps(parent.model_dump(), default=str)
    result = await flow(parent_id=run_id, resume={key: True}).collect()
    assert result.status.reason == "workflow_resume_unavailable"
    assert model.call_count == 1 and not effects


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("queued", [False, True])
async def test_closing_on_a_sibling_card_preserves_a_lost_claim(provider, kind, queued, monkeypatch):
    from timbal.types.events import ApprovalEvent, InteractionEvent

    effects = []
    flow = parallel(provider, kind, kind, effects)
    original = await flow().collect()
    keys = answers(original)
    winner = await flow(parent_id=original.run_id, resume={keys["a"]: True}).collect()
    assert effects == ["a"]

    # Finish A before B's card. Either deliver A's events first, or leave them behind B in the queue.
    finished = asyncio.Event()
    enqueue = Workflow._enqueue_step_events
    held = asyncio.Queue()

    async def ordered(self, step, queue, statuses, **kwargs):
        if step.name == "a":
            await enqueue(self, step, held if queued else queue, statuses, **kwargs)
            finished.set()
        else:
            await finished.wait()
            await enqueue(self, step, queue, statuses, **kwargs)
            while not held.empty():
                queue.put_nowait(held.get_nowait())

    reason = "approval_already_claimed" if kind == "approval" else "interaction_already_claimed"
    seen = []
    with monkeypatch.context() as patch:
        patch.setattr(Workflow, "_enqueue_step_events", ordered)
        stream = flow(parent_id=original.run_id, resume={keys["a"]: True})
        try:
            async for event in stream:
                if isinstance(event, OutputEvent):
                    seen.append(event.status.reason)
                if isinstance(event, (ApprovalEvent, InteractionEvent)):
                    lost_id = event.run_id
                    break
            else:
                pytest.fail("No sibling card")
        finally:
            await stream.aclose()
    assert (reason in seen) == (not queued)

    retry = await flow(parent_id=lost_id, resume={keys["a"]: True, keys["b"]: True}).collect()
    assert retry.status.reason == reason and not answers(retry)
    assert effects == ["a"]
    valid = await flow(parent_id=winner.run_id, resume={keys["b"]: True}).collect()
    assert valid.status.code == "success" and effects == ["a", "b"]


async def test_workflow_repeated_pause_and_independent_runs(provider):
    effects = []

    def ask():
        return suspend({"question": "Name?"})

    def after(value: str):
        effects.append(value)
        return value

    workflow = (
        Workflow(name="wf", tracing_provider=provider)
        .step(ask)
        .step(after, value=lambda: get_run_context().step_span("ask").output)
    )
    original = await workflow().collect()
    key = original.metadata["pending_interactions"][0]["interaction_id"]
    again = await workflow(parent_id=original.run_id).collect()
    last = await workflow(parent_id=again.run_id).collect()
    assert last.status.reason == "input_required"

    winner = await workflow(parent_id=last.run_id, resume={key: "Ada"}).collect()
    assert winner.status.code == "success"
    retry = await workflow(parent_id=original.run_id, resume={key: "Grace"}).collect()
    assert retry.status.reason == "interaction_already_claimed"
    assert effects == ["Ada"]

    # A new pause with the same deterministic ID has a different original run.
    fresh = await workflow(parent_id=winner.run_id).collect()
    assert fresh.metadata["pending_interactions"][0]["interaction_id"] == key
    result = await workflow(parent_id=fresh.run_id, resume={key: "Grace"}).collect()
    assert result.status.code == "success"
    assert effects == ["Ada", "Grace"]
