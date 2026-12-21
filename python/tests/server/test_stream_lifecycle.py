"""The HTTP reader can disappear while the underlying job continues to run."""

import asyncio

import pytest
from starlette.background import BackgroundTask
from timbal.server.http import _event_streamer, _EventStreamResponse
from timbal.server.jobs import Job, JobStore


async def test_compact_replay_across_trim_and_multiple_readers():
    async def stream():
        for i in range(6):
            yield i

    store = JobStore(max_events=4, max_bytes=3)
    _, job = store.create_job(stream, {}, encode_event=str)
    await job.task
    assert job.forgotten_through == 3
    assert job.read(2) == ([], 2, True, True)
    assert job.read(3, limit=1) == ([(4, "3")], 4, False, False)
    assert job.read(4) == ([(5, "4"), (6, "5")], 6, True, False)
    expected = [(4, "3"), (5, "4"), (6, "5")]
    assert job.events == expected
    assert [entry async for entry in job.follow(3)] == expected
    assert [entry async for entry in job.follow(4)] == expected[1:]


async def test_buffered_follow_never_allocates_a_waiter(monkeypatch):
    job = Job(compact=True)
    job.append("a")
    job.finish()
    monkeypatch.setattr(job, "_waiter", lambda: pytest.fail("unnecessary wait"))
    assert [entry async for entry in job.follow()] == [(1, "a")]


@pytest.mark.parametrize(
    "exit_mode", ["disconnect", "blocked_send", "cancel", "receive_failure", "send_failure", "finish"]
)
async def test_reader_teardown(exit_mode):
    job = Job(compact=True)
    job.append("a")
    listening = asyncio.Event()
    started = asyncio.Event()
    stopped = asyncio.Event()
    background = asyncio.Event()
    sent = []

    async def receive():
        listening.set()
        try:
            await started.wait()
            if exit_mode == "receive_failure":
                raise ValueError("receive failed")
            if exit_mode in {"disconnect", "blocked_send"}:
                return {"type": "http.disconnect"}
            await asyncio.Future()
        finally:
            stopped.set()

    async def send(message):
        sent.append(message)
        if message.get("body"):
            await listening.wait()
            started.set()
            if exit_mode == "blocked_send":
                await asyncio.Future()
            if exit_mode == "send_failure":
                raise OSError("send failed")

    response = _EventStreamResponse(_event_streamer("id", job), background=BackgroundTask(mark, background))
    reader = asyncio.create_task(response({"asgi": {"spec_version": "2.3"}}, receive, send))
    async with asyncio.timeout(2):
        await started.wait()
        if exit_mode == "cancel":
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader
        elif exit_mode == "send_failure":
            with pytest.raises(OSError, match="send failed"):
                await reader
        elif exit_mode == "receive_failure":
            with pytest.raises(ValueError, match="receive failed"):
                await reader
        else:
            if exit_mode == "finish":
                job.finish()
            await reader
    assert stopped.is_set()
    assert not job._waiters
    assert background.is_set() == (exit_mode in {"disconnect", "blocked_send", "finish"})
    assert sent[1]["body"] == b"id: 1\ndata: a\n\n"
    if exit_mode == "finish":
        assert sent[-1]["more_body"] is False
    else:
        assert not job.done
        job.append("b")
        job.finish()
        assert job.read(1) == ([(2, "b")], 2, True, False)


async def mark(event):
    event.set()


async def test_asgi_24_keeps_starlette_disconnect_handling(monkeypatch):
    from starlette.responses import StreamingResponse

    calls = []

    async def dispatch(self, scope, receive, send):
        calls.append((self, scope, receive, send))

    monkeypatch.setattr(StreamingResponse, "__call__", dispatch)
    scope = {"asgi": {"spec_version": "2.4"}}
    response = _EventStreamResponse(_event_streamer("id", Job()))
    await response(scope, None, None)
    assert calls == [(response, scope, None, None)]
