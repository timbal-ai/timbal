"""Deterministic checks for the benchmark-only trace admission queue."""

import asyncio
from types import SimpleNamespace

from ack_probe import Window, first_text_overlap


def context(status):
    root = SimpleNamespace(status=status, t1=1 if status else None)
    return SimpleNamespace(root_span=lambda: root)


def check_overlap():
    firsts = [{"first_at": 1.0}, {"first_at": 2.0}]
    # Exactly 500 ms never qualifies. A prior queue wait must not count.
    fast = [{"ready": 0.1, "start": 2.0, "ack": 2.5}, {"ready": 2.6}]
    assert first_text_overlap(firsts, [fast], ready="ready", sent="start") == {
        "eligible": 0,
        "firsts_after_eligible": 0,
        "margin_ms": None,
    }
    # The earliest eligible request may belong to a different stream.
    early = [{"ready": 0.1, "start": 0.2, "ack": 1.4}, {"ready": 1.5}]
    late = [{"ready": 0.1, "start": 0.2, "ack": 2.1}, {"ready": 2.25}]
    assert first_text_overlap(firsts, [late, early], ready="ready", sent="start") == {
        "eligible": 2,
        "firsts_after_eligible": 1,
        "margin_ms": -500.0,
    }
    assert first_text_overlap(firsts, [late], ready="ready", sent="start")["margin_ms"] == 250.0


async def check():
    check_overlap()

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
