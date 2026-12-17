"""Workflow cancellation and trace publication at step boundaries."""

import asyncio

import pytest
from timbal import Workflow
from timbal.state import get_run_context
from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider
from timbal.types.events import DeltaEvent


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_cancellation_queued_by_resolver_precedes_handler(parallel):
    effects = []

    def source() -> int:
        return 2

    def resolve():
        asyncio.get_running_loop().call_soon(parent.cancel)
        return get_run_context().step_span("source").output

    def action(x: int) -> int:
        effects.append(x)
        return x

    def sibling() -> int:
        return 4

    workflow = Workflow(name="flow", tracing_provider=InMemoryTracingProvider).step(source).step(action, x=resolve)
    if parallel:
        workflow.step(sibling)
    parent = asyncio.create_task(workflow().collect())
    result = await parent
    assert (result.status.code, result.status.reason) == ("cancelled", "interrupted")
    assert effects == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change_mode", [False, True])
async def test_trace_policy_is_read_per_save_and_final_write_is_awaited(change_mode):
    snapshots = []

    class Store(InMemoryTracingProvider):
        durability = "sync"
        _storage = {}

        @classmethod
        async def _store(cls, run_context):
            await asyncio.sleep(0)
            await super()._store(run_context)
            snapshots.append(sum(span.t1 is not None for span in run_context._trace.values()))
            if change_mode:
                cls.durability = "end"

    def source() -> int:
        return 2

    def double(x: int) -> int:
        return x * 2

    workflow = Workflow(name="flow", tracing_provider=Store).step(source)
    workflow.step(double, x=lambda: get_run_context().step_span("source").output)
    result = await workflow().collect()
    assert result.status.code == "success"
    assert result.output == 4
    assert snapshots == ([1, 3] if change_mode else [1, 2, 3])


@pytest.mark.asyncio
async def test_parallel_events_keep_order_across_a_slow_reader_and_an_empty_queue():
    release_right = asyncio.Event()
    right_finished = asyncio.Event()
    release_left = asyncio.Event()

    async def left():
        yield "a"
        await release_left.wait()
        yield "d"

    async def right():
        await release_right.wait()
        yield "b"
        yield "c"
        right_finished.set()

    class Store(InMemoryTracingProvider):
        _storage = {}

    flow = Workflow(name="flow", tracing_provider=Store).step(left).step(right)
    chunks = []
    async with asyncio.timeout(5):
        async for event in flow():
            if isinstance(event, DeltaEvent):
                chunks.append((event.path, event.item.data))
                if event.item.data == "a":
                    # Let both chunks queue while the consumer is suspended at a yield.
                    release_right.set()
                    await right_finished.wait()
                elif event.item.data == "c":
                    # The reader must wait for another wake after draining the burst.
                    release_left.set()

    assert chunks == [("flow.left", "a"), ("flow.right", "b"), ("flow.right", "c"), ("flow.left", "d")]
    assert event.status.code == "success"
    trace = Store._storage[event.run_id]
    assert len(trace) == 3
    assert {s.path for s in trace.values() if s.parent_call_id == event.call_id} == {"flow.left", "flow.right"}
