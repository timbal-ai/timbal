"""Timeouts cover provider reads. Slow consumers and external cancellation keep their own semantics."""

import asyncio

import pytest
from timbal.core.llm.retry import _IdleWatchdog, _retry_on_error
from timbal.errors import ModelStreamStalled


async def test_one_timer_covers_fast_reads_and_closes_with_the_stream(monkeypatch):
    timers = []
    loop = asyncio.get_running_loop()
    call_later = loop.call_later

    def track(delay, callback, *args, **kwargs):
        handle = call_later(delay, callback, *args, **kwargs)
        if isinstance(getattr(callback, "__self__", None), _IdleWatchdog):
            timers.append(handle)
        return handle

    async def tokens():
        for i in range(100):
            yield i

    monkeypatch.setattr(loop, "call_later", track)
    stream = _retry_on_error(tokens, 0, 0, "test", idle_timeout=300)
    assert [await anext(stream) for _ in range(100)] == list(range(100))
    assert len(timers) == 1 and not timers[0].cancelled()
    await stream.aclose()
    assert timers[0].cancelled()


async def test_watchdog_ignores_consumer_delay_then_catches_a_stall():
    async def tokens():
        yield 1
        yield 2
        await asyncio.Future()

    stream = _retry_on_error(tokens, 0, 0, "test", idle_timeout=0.05)
    async with asyncio.timeout(2):
        assert await anext(stream) == 1
        await asyncio.sleep(0.1)
        assert await anext(stream) == 2
        with pytest.raises(ModelStreamStalled) as error:
            await anext(stream)
        assert error.value.after_output


async def test_cancellation_during_a_read_closes_provider_without_retrying():
    waiting = asyncio.Event()
    closed = []

    async def tokens():
        try:
            waiting.set()
            await asyncio.Future()
            yield 1
        finally:
            closed.append(True)

    stream = _retry_on_error(tokens, 2, 0, "test", idle_timeout=300)
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(waiting.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed == [True]
