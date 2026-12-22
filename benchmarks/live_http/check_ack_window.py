"""Deterministic checks for the benchmark-only trace admission queue."""

import asyncio
from types import SimpleNamespace

from ack_probe import Window


def context(status):
    root = SimpleNamespace(status=status, t1=1 if status else None)
    return SimpleNamespace(root_span=lambda: root)


async def check():
    async def write(label, ctx, *, first=False):
        async with window.slot(ctx, first):
            order.append(label)

    for mode in ("fifo", "priority", "protected", "terminal"):
        order = []
        window = Window(1, mode)
        done = context({"code": "success"})
        stopping = context(None)
        async with window.slot(done, False):
            writes = [
                asyncio.create_task(write("normal", done)),
                asyncio.create_task(write("stop", stopping)),
                asyncio.create_task(write("first", context(None), first=True)),
                asyncio.create_task(write("intermediate", context(None))),
            ]
            await asyncio.sleep(0)
            stopping.root_span().status = SimpleNamespace(code="cancelled")
            failed = asyncio.create_task(write("withdrawn", done))
            await asyncio.sleep(0)
            failed.cancel()
            await asyncio.gather(failed, return_exceptions=True)
            assert window.active == 1
        await asyncio.gather(*writes)
        assert not window.active and not window.pending
        assert (
            order
            == {
                "fifo": ["normal", "stop", "first", "intermediate"],
                "priority": ["stop", "normal", "first", "intermediate"],
                "protected": ["first", "stop", "normal", "intermediate"],
                "terminal": ["stop", "first", "intermediate", "normal"],
            }[mode]
        ), (mode, order)

    window = Window(1, "adaptive")
    async with window.slot(done, True):
        # A first write or a healthy prior request never waits for admission.
        async with window.slot(done, True, 2):
            assert window.active == 2
        async with window.slot(done, False, 0.5):
            assert window.active == 2

        async def slower():
            async with window.slot(done, False, 0.51):
                assert window.active == 1

        task = asyncio.create_task(slower())
        await asyncio.sleep(0)
        assert not task.done() and len(window.pending) == 1
    await task
    assert not window.active and not window.pending

    # A waiter can be cancelled after receiving the slot, before the task resumes.
    window = Window(1, "protected")
    order = []
    async with window.slot(done, False):
        first = asyncio.create_task(write("aborted", done))
        next_task = asyncio.create_task(write("next", done))
        await asyncio.sleep(0)
    first.cancel()
    result = await asyncio.gather(first, next_task, return_exceptions=True)
    assert isinstance(result[0], asyncio.CancelledError)
    assert order == ["next"] and not window.active and not window.pending


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(check(), 3))
