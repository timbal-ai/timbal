"""Foreground cleanup and context ownership across threads and background tasks."""

import asyncio
import weakref

import pytest
from timbal import Tool
from timbal.state import get_call_id, get_parent_call_id, get_run_context, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.state.tracing.span import Span


async def test_retained_run_context_releases_its_finished_driver():
    async def handler() -> str:
        return "ok"

    async def drive():
        ctx = RunContext(tracing_provider=None)
        set_run_context(ctx)
        await Tool(name="probe", handler=handler)().collect()
        return ctx

    task = asyncio.create_task(drive())
    ref = weakref.ref(task)
    ctx = await task
    del task
    await asyncio.sleep(0)  # let the loop release its wakeup callback
    assert ctx.root_span() is not None
    assert ref() is None


@pytest.mark.parametrize("interrupt", [False, True])
async def test_resume_values_and_handoff_released_before_end_hooks(interrupt):
    seen = []

    class Store(InMemoryTracingProvider):
        @classmethod
        async def _store(cls, run_context):
            seen.append(("save", get_call_id(), tuple(run_context._resume_values)))
            if interrupt:
                raise asyncio.CancelledError
            await super()._store(run_context)

    async def handler() -> str:
        assert get_run_context() is ctx
        ctx.on_end(lambda: seen.append(("hook", get_call_id(), tuple(ctx._resume_values))))
        return "ok"

    prior = get_run_context()
    ctx = RunContext(tracing_provider=Store)
    set_run_context(ctx)
    try:
        tool = Tool(name="test", handler=handler, background_mode="auto")
        run = tool(resume={"decision": True})
        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await run.collect()
        else:
            assert (await run.collect()).output == "ok"

        root = ctx.root_span()
        assert seen == [("save", root.call_id, ("decision",)), ("hook", root.call_id, ())]
        assert not ctx._resume_values
        assert getattr(ctx, "_background_handoff_control", None) is None
        assert get_call_id() is None and get_parent_call_id() is None
    finally:
        set_run_context(prior)
        Store._storage.pop(ctx.id, None)


def test_span_initialization_preserves_subclass_assignments_and_extra_fields():
    seen = []

    class CustomSpan(Span):
        def __setattr__(self, name, value):
            seen.append(name)
            super().__setattr__(name, value)

    custom = CustomSpan(path="call", call_id="1", t0=0, tag="value")
    assert "path" in seen and "usage" in seen
    ordinary = Span(path="call", call_id="1", t0=0, tag="value")
    assert ordinary.tag == custom.tag == "value"
    ordinary.new = "added"
    assert ordinary.model_dump()["new"] == "added"


def test_stored_extra_fields_cannot_supply_live_replay_state():
    fields = {"_state": {"_reapproval": "stale"}, "_binding": "other", "_arguments_invalid": True}
    span = Span(path="tool", call_id="1", t0=0, **fields)
    assert span._reapproval is None
    assert not hasattr(span, "_binding") and not hasattr(span, "_arguments_invalid")
    assert fields.items() <= span.model_dump().items()
    span._binding = "current"
    assert span._binding == "current"
    assert span.model_dump()["_binding"] == "other"


def test_span_state_keeps_unset_distinct_from_none_and_copy_writes_local():
    import pickle
    from copy import copy, deepcopy

    empty = Span(path="tool", call_id="1", t0=0)
    for span in (copy(empty), deepcopy(empty), pickle.loads(pickle.dumps(empty))):
        assert span.memory is span.session is span.error is None
        assert not hasattr(span, "_parent_read") and not hasattr(span, "_memory_dump")
        span._parent_read = None
        span._memory_dump = None
        assert span._parent_read is None and span.model_dump()["memory"] is None
    assert not hasattr(empty, "_parent_read") and "memory" not in empty.model_dump()

    original = Span(path="agent", call_id="2", t0=1, memory=["live"], session={}, error="failed", tag=42)
    original._memory_dump = ["saved"]
    original._session_dump = {"step": 3}
    for span in (copy(original), deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert span.model_dump() == original.model_dump() and span.tag == 42
        span._memory_dump = []
        span.error = None
        span._reapproval = "new"
        assert original.model_dump()["memory"] == ["saved"]
        assert original.error == "failed" and original._reapproval is None


def test_span_export_does_not_visit_raw_values_when_snapshots_exist():
    class Live:
        def __str__(self):
            raise AssertionError("raw value accessed")

    span = Span(path="tool", call_id="1", t0=0, input=Live(), output=Live())
    span._input_dump = {"saved": True}
    span._output_dump = None
    record = span.model_dump(mode="json")
    assert record["input"] == {"saved": True} and record["output"] is None


async def test_offloaded_policy_and_handler_inherit_the_same_call_without_sharing_writes():
    from contextvars import ContextVar
    from threading import get_ident

    marker = ContextVar("marker", default="caller")
    thread = get_ident()
    seen = []

    def policy(func: str) -> bool:
        seen.append((get_call_id(), marker.get(), get_ident() != thread, func))
        marker.set("policy")
        return False

    def handler(func: str) -> str:
        seen.append((get_call_id(), marker.get(), get_ident() != thread, func))
        marker.set("handler")
        return func

    tool = Tool(
        handler=handler, requires_approval=policy, offload_blocking=True, tracing_provider=InMemoryTracingProvider
    )
    result = await tool(func="work").collect()
    assert result.status.code == "success" and result.output == "work"
    assert seen == [(result.call_id, "caller", True, "work")] * 2
    assert marker.get() == "caller"


@pytest.mark.parametrize("eager", [False, True])
async def test_background_task_owns_its_record_before_its_first_instruction(eager):
    """The child can run inside create_task on Python 3.12+. Its record must already be usable."""
    from timbal.state.background import current_background_task_id

    if eager and not hasattr(asyncio, "eager_task_factory"):
        pytest.skip("Eager task factories require Python 3.12")

    calls = []

    async def work() -> str:
        calls.append((get_call_id(), current_background_task_id()))
        return "done"

    child = Tool(name="child", handler=work, background_mode="always")
    child.nest("parent")

    async def launch():
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        try:
            if eager:
                loop.set_task_factory(asyncio.eager_task_factory)
            return (await child().collect()).output
        finally:
            loop.set_task_factory(previous)

    parent = Tool(name="parent", handler=launch, tracing_provider=InMemoryTracingProvider)
    result = await parent().collect()
    assert result.status.code == "success"
    task_id = result.output["task_id"]
    finished = await parent.wait_for_background(task_id, timeout=5)
    assert finished["status"] == "completed" and finished["result"] == "done"
    ctx = get_run_context()
    assert calls == [(next(s.call_id for s in ctx._trace.values() if s.parent_call_id == result.call_id), task_id)]
    assert ctx._live_background == 0 and current_background_task_id() is None
