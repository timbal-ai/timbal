"""Lossless HTTP replay while large completed jobs change representation."""

import asyncio
import json
import sys
import threading

import pytest
from timbal.server import _replay, jobs
from timbal.server.http import _event_streamer
from timbal.server.jobs import JobStore


@pytest.fixture
async def store():
    pytest.importorskip("zstandard")
    store = JobStore(max_events=7)
    task = asyncio.create_task(store.pack_finished())
    await asyncio.sleep(0)
    try:
        yield store
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert store._pack_queue is None


async def stream(rows):
    for row in rows:
        yield row


async def test_no_optional_codec_keeps_the_original_log(monkeypatch):
    monkeypatch.setitem(sys.modules, "zstandard", None)
    store = JobStore()
    await asyncio.wait_for(store.pack_finished(), 2)
    assert store._pack_queue is None
    rows = ["a" * 40000, "last"]
    _, job = store.create_job(stream, {"rows": rows}, encode_event=str)
    await job.task
    assert job._packed is None
    assert job.read(0) == (list(enumerate(rows, 1)), 2, True, False)


async def test_lossless_after_trim_across_blocks(store, monkeypatch):
    monkeypatch.setattr(_replay, "BLOCK_BYTES", 16 * 1024)
    rows = [json.dumps({"history": "abcdefgh" * 1500, "message": f"{i}🎵\n"}) for i in range(6)]
    rows.extend(["", "a" * 32_000, "last"])
    _, job = store.create_job(stream, {"rows": rows}, encode_event=str)
    await job.task
    await asyncio.wait_for(store._pack_queue.join(), 5)
    assert job._packed is not None and not job._entries
    assert len(job._packed.blocks) > 2
    assert job._prefix
    assert job.forgotten_through == 2
    assert job._nbytes == sum(map(len, rows[2:]))
    assert job.read(1) == ([], 1, True, True)
    expected = list(enumerate(rows, 1))
    assert job.events == expected[2:]
    for start in range(2, len(rows) + 2):
        for limit in (1, 3, 10):
            page = expected[start : start + limit]
            cursor = start + len(page)
            assert job.read(start, limit) == (page, cursor, cursor >= len(rows), False)
        assert [row async for row in job.follow(start)] == expected[start:]
    job.append("tail")
    assert job.events == [*expected[3:], (10, "tail")]


async def test_partial_reader_during_pack_and_reused_id(store, monkeypatch):
    begun = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    pack = jobs.pack

    def slow_pack(entries):
        loop.call_soon_threadsafe(begun.set)
        assert release.wait(5)
        return pack(entries)

    monkeypatch.setattr(jobs, "pack", slow_pack)
    monkeypatch.setattr(jobs, "MAX_READ_LIMIT", 2)
    rows = ["a" * 20_000, "b" * 20_000, "xyz", "last"]
    key, job = store.create_job(stream, {"rows": rows}, encode_event=str)
    try:
        await asyncio.wait_for(begun.wait(), 5)
        assert job.done and job._packed is None
        reader = _event_streamer(key, job)
        first = await anext(reader)
        assert job.read(2)[0] == [(3, "xyz"), (4, "last")]
        _, other = store.create_job(stream, {"rows": ["new"]}, job_id=key, encode_event=str)
        await other.task
    finally:
        release.set()
    await asyncio.wait_for(store._pack_queue.join(), 5)
    assert job._packed is not None
    wire = [f"id: {n}\ndata: {row}\n\n" for n, row in enumerate(rows, 1)]
    assert [first, *[event async for event in reader]] == wire
    assert [event async for event in _event_streamer(key, job)] == wire
    assert store.get_job(key) is other and other.events == [(1, "new")]
    assert other._packed is None
    store.reap(now=other.finished_at + 301)
    assert store.get_job(key) is None


async def test_cancelled_job_keeps_oversized_tip(store):
    store._max_bytes = 1024
    started = asyncio.Event()

    async def hang():
        yield "trimmed"
        yield "x" * 40000
        started.set()
        await asyncio.Future()

    key, job = store.create_job(hang, {}, encode_event=str)
    await started.wait()
    assert job._packed is None
    assert store.cancel_job(key)
    with pytest.raises(asyncio.CancelledError):
        await job.task
    await asyncio.wait_for(store._pack_queue.join(), 5)
    assert job._packed is not None
    assert job.read(0) == ([], 0, True, True)
    assert job.read(1) == ([(2, "x" * 40000)], 2, True, False)


async def test_failure_retains_payload_and_worker_recovers(store, monkeypatch):
    def fail(_entries):
        raise RuntimeError("codec unavailable")

    rows = ["a" * 40000]
    with monkeypatch.context() as mp:
        mp.setattr(jobs, "pack", fail)
        _, failed = store.create_job(stream, {"rows": rows}, encode_event=str)
        await failed.task
        await asyncio.wait_for(store._pack_queue.join(), 5)
        assert failed._packed is None and failed.events == [(1, rows[0])]
    _, ok = store.create_job(stream, {"rows": rows}, encode_event=str)
    await ok.task
    await asyncio.wait_for(store._pack_queue.join(), 5)
    assert ok._packed is not None and ok.events == failed.events


def test_skip_non_http_and_unprofitable_logs():
    pytest.importorskip("zstandard")
    assert _replay.pack([]) is None
    assert _replay.pack(["a"]) is None
    assert _replay.pack(["🎵" * 40000]) is None
    assert _replay.pack([b"abc" * 40000]) is None


async def test_busy_packer_does_not_block_finish_or_keep_expired_jobs():
    import weakref

    store = JobStore()
    store._pack_queue = asyncio.Queue(maxsize=1)
    rows = ["a" * 40000]
    for i in range(2):
        _, job = store.create_job(stream, {"rows": rows}, job_id=str(i), encode_event=str)
        await asyncio.wait_for(job.task, 2)
        assert job.events == [(1, rows[0])]
    assert store._pack_queue.qsize() == 1
    ref, size = store._pack_queue.get_nowait()
    assert size == len(rows[0])
    assert isinstance(ref, weakref.ReferenceType)
    assert ref() is store.get_job("0")
    store.reap(now=job.finished_at + 301)
    await asyncio.sleep(0)
    assert ref() is None


async def test_skip_non_replayable_and_unencoded_jobs(store):
    rows = ["a" * 40000]
    _, direct = store.create_job(stream, {"rows": rows}, encode_event=str, replayable=False)
    _, raw = store.create_job(stream, {"rows": rows})
    await asyncio.gather(direct.task, raw.task)
    await store._pack_queue.join()
    assert direct._packed is raw._packed is None
    assert raw.events == direct.events == [(1, rows[0])]


def test_page_decodes_only_its_blocks(monkeypatch):
    pytest.importorskip("zstandard")
    monkeypatch.setattr(_replay, "BLOCK_EVENTS", 2)
    entries = [str(n) * 5000 for n in range(10)]
    packed = _replay.pack(entries)
    assert len(packed.blocks) == 5
    decode = _replay._decompress
    seen = []

    def record(block):
        seen.append(block)
        return decode(block)

    monkeypatch.setattr(_replay, "_decompress", record)
    assert packed.read(5, 2) == entries[5:7]
    assert seen == packed.blocks[2:4]
    assert packed.read(10, 1) == []
    assert seen == packed.blocks[2:4]


async def test_late_append_cannot_be_overwritten_by_stale_snapshot(store, monkeypatch):
    pack = jobs.pack
    loop = asyncio.get_running_loop()
    seen = asyncio.Event()
    release = threading.Event()

    def hold(entries):
        loop.call_soon_threadsafe(seen.set)
        assert release.wait(5)
        return pack(entries)

    monkeypatch.setattr(jobs, "pack", hold)
    rows = ["a" * 40000]
    _, job = store.create_job(stream, {"rows": rows}, encode_event=str)
    try:
        await asyncio.wait_for(seen.wait(), 5)
        job.append("late")
    finally:
        release.set()
    await asyncio.wait_for(store._pack_queue.join(), 5)
    assert job._packed is None
    assert job.events == [(1, rows[0]), (2, "late")]
