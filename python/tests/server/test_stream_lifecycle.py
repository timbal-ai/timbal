"""The HTTP reader can disappear while the underlying job continues to run."""

import asyncio
import os

import pytest
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import StreamingResponse
from timbal.server.http import _compressed_events, _event_streamer, _stream_encoder
from timbal.server.jobs import Job, JobStore


async def test_zstd_flushes_first_token_and_finishes_a_single_frame():
    zstd = pytest.importorskip("zstandard")
    request = Request({"type": "http", "headers": [(b"accept-encoding", b"zstd")]})
    job = Job(compact=True)
    job.append('{"type": "DELTA", "text": "first"}')
    stream = _compressed_events(_event_streamer("id", job), _stream_encoder(request))
    decoder = zstd.ZstdDecompressor().decompressobj()
    # No second event or EOF to force out a buffered first token.
    async with asyncio.timeout(2):
        assert decoder.decompress(await anext(stream)) == b'id: 1\ndata: {"type": "DELTA", "text": "first"}\n\n'
    assert not decoder.eof
    large = os.urandom(64000).hex()
    job.append(f'"{large}"')
    job.finish()
    assert b"".join([decoder.decompress(chunk) async for chunk in stream]) == f'id: 2\ndata: "{large}"\n\n'.encode()
    assert decoder.eof and not decoder.unused_data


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
@pytest.mark.parametrize("compressed", [False, True])
async def test_reader_teardown(exit_mode, compressed):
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

    events = _event_streamer("id", job)
    if compressed:
        zstd = pytest.importorskip("zstandard")
        request = Request({"type": "http", "headers": [(b"accept-encoding", b"zstd")]})
        events = _compressed_events(events, _stream_encoder(request))
    response = StreamingResponse(events, background=BackgroundTask(mark, background))
    scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
    reader = asyncio.create_task(response(scope, receive, send))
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
    first = sent[1]["body"]
    if compressed:
        first = zstd.ZstdDecompressor().decompressobj().decompress(first)
    assert first == b"id: 1\ndata: a\n\n"
    if exit_mode == "finish":
        assert sent[-1]["more_body"] is False
    else:
        assert not job.done
        job.append("b")
        job.finish()
        assert job.read(1) == ([(2, "b")], 2, True, False)


async def mark(event):
    event.set()


@pytest.mark.parametrize("max_bytes", [0, 1_000_000])
async def test_shared_replay_prefix_is_lossless_for_mixed_payloads(max_bytes):
    job = Job(compact=True, max_bytes=max_bytes)
    prefix = '{"id":"' + "ñ" * 256 + '","text":'
    values = [b"bytes", prefix + '"abc"}', prefix + '"🎵"}', "", "different" * 48, prefix + '"x"}']
    for value in values:
        job.append(value)
    job.finish()
    expected = list(enumerate(values, 1))
    assert job.events == expected
    assert job.read(2, 2) == (expected[2:4], 4, False, False)
    assert [entry async for entry in job.follow(1)] == expected[1:]
    assert job.events == expected


@pytest.mark.parametrize("cap", ["events", "bytes"])
async def test_prefix_sharing_preserves_original_limits_and_expires_with_last_suffix(cap):
    prefix = "a" * 250
    job = Job(compact=True, max_events=2) if cap == "events" else Job(compact=True, max_bytes=502)
    for suffix in "123":
        job.append(prefix + suffix)
    assert len(job._entries[0]) < len(prefix)
    assert job.read(0) == ([], 0, True, True)
    assert job.events == [(2, prefix + "2"), (3, prefix + "3")]
    job.append("b" * 251)
    assert job.read(2, 1) == ([(3, prefix + "3")], 3, False, False)
    job.append("c" * 251)
    assert not job._prefix
    assert job.events == [(4, "b" * 251), (5, "c" * 251)]
    job.append("c" * 250 + "d")
    job.finish()
    assert [item async for item in job.follow(4)] == [(5, "c" * 251), (6, "c" * 250 + "d")]


async def test_compact_replay_matches_full_log_across_repeated_eviction():
    compact = Job(compact=True, max_bytes=2048, max_events=6)
    reference = Job(max_bytes=2048, max_events=6)
    prefix = "p" * 250
    for i in range(256):
        length = 70000 if i % 47 == 0 else (i * 13) % 320
        value = prefix + "x" * length
        compact.append(value)
        reference.append(value)
        assert compact._nbytes == reference._nbytes
        assert compact.forgotten_through == reference.forgotten_through
        assert compact.events == reference.events
        assert compact.read(reference.forgotten_through, 3) == reference.read(reference.forgotten_through, 3)
    compact.finish()
    assert [row async for row in compact.follow(reference.forgotten_through)] == reference.events
