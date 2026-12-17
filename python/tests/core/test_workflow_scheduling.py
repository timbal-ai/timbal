"""Workflow cancellation and trace publication at step boundaries."""

import asyncio

import pytest
from timbal import Workflow
from timbal.state import get_run_context
from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider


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
