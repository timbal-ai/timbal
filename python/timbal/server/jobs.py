import asyncio
import logging
import time
import weakref
from array import array
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from importlib.util import find_spec
from typing import Any

from uuid_extensions import uuid7

from ._replay import MIN_BYTES, PackedReplay, pack

# How long a finished job stays readable before the store forgets it. The window
# is what makes reconnection work at the edges: a consumer that dropped just
# before the run ended still has this long to come back for the tail.
DEFAULT_RETENTION_SECS = 300.0

# Batch ceilings for `Job.read`, mirroring the platform's other `/events`
# endpoints so a client written against one is written against both.
DEFAULT_READ_LIMIT = 500
MAX_READ_LIMIT = 2000

# Ring-buffer cap on a replayable log. `None` (or 0) means unlimited. A single
# event larger than `max_bytes` is kept — dropping the tip would lose the live
# stream, not just the reconnect backlog.
DEFAULT_MAX_EVENTS = 50_000
DEFAULT_MAX_BYTES = 32 * 1024 * 1024

# Repeated HTTP deltas share a JSON envelope (run id, path, call id, ...).
# Bound the per-job prefix and avoid parsing or depending on the wire schema.
_PREFIX_CHARS = 192


class RunIdInUse(Exception):
    """A caller supplied a run id that a still-running job already owns.

    Run ids come from the client (`context.id`), so a collision is reachable
    from the outside. Overwriting the entry would leave the first run executing
    with nothing pointing at it: unreadable, uncancellable, and invisible to
    the reaper.
    """

    def __init__(self, job_id: str, *, finished: bool = False) -> None:
        state = "a finished job (require_new)" if finished else "a running job"
        super().__init__(f"run id {job_id!r} is already in use by {state}")
        self.job_id = job_id
        self.finished = finished


class Job:
    """A running (or recently finished) run, plus its replayable event log.

    Events are appended to a log and addressed by a 1-based monotonic ``seq``,
    not handed out through a queue. A queue can only be read once, so the first
    consumer to disconnect takes the events with it. With a log every reader
    holds its own cursor, so reconnecting is just asking for everything after
    the last ``seq`` it saw, and two readers can watch one run without racing
    each other for events.

    ``replayable=False`` opts out of keeping the log: events are forgotten as
    the single attached reader passes them. That is what `/run` wants — it reads
    to completion in one pass, discards everything but the final event, and
    nothing can reconnect to it — and it keeps that path O(unread) rather than
    holding an entire run's deltas until the retention window lapses.

    A replayable log is a ring: once ``max_events`` / ``max_bytes`` is exceeded
    the oldest entries are dropped and ``forgotten_through`` advances. Reconnect
    from a cursor still inside the window works; ``after < forgotten_through``
    is a gap — the same class of lie ``expired`` exists to catch — not a silent
    skip to the new head.
    """

    def __init__(
        self,
        task: asyncio.Task | None = None,
        *,
        replayable: bool = True,
        max_events: int | None = DEFAULT_MAX_EVENTS,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
        compact: bool = False,
    ) -> None:
        self.task = task
        self.replayable = replayable
        self._max_events = max_events or 0
        self._max_bytes = max_bytes or 0
        # The HTTP log keeps only JSON strings. Sequence numbers are
        # contiguous even after a trim, so readers can derive them without
        # retaining a tracked tuple per delta. Keep standalone logs as-is.
        self._compact = compact
        self._prefix = ""
        self._last_suffix_seq = 0
        self._entries: list[Any] = []
        self._packed: PackedReplay | None = None
        # Compact replay stores ASCII payload lengths, often just above
        # Python's small-int cache. Keep one unboxed length per entry.
        # A single oversized event is allowed, so use a 64-bit counter.
        self._sizes: array[int] | list[int] = array("Q") if compact else []
        self._nbytes = 0
        self.forgotten_through = 0
        self.next_seq = 1
        self.done = False
        self.finished_at: float | None = None
        self._waiters: list[asyncio.Future] = []

    @property
    def events(self) -> list[tuple[int, Any]]:
        """All retained entries. Compact logs materialize this snapshot on demand."""
        if self._compact:
            return self._snapshot(0, len(self._sizes))
        return self._entries

    def _snapshot(self, offset: int, limit: int) -> list[tuple[int, Any]]:
        batch = self._entries[offset : offset + limit] if self._packed is None else self._packed.read(offset, limit)
        if not self._compact:
            return batch
        # The ring always accounts for the original length. A shorter
        # string is a suffix, without a separate marker object per event.
        if self._prefix:
            for i, item in enumerate(batch):
                if type(item) is str and len(item) < self._sizes[offset + i]:
                    batch[i] = self._prefix + item
        return list(enumerate(batch, self.forgotten_through + offset + 1))

    @property
    def last_seq(self) -> int:
        """Highest seq appended so far (0 before the first event)."""
        return self.next_seq - 1

    def append(self, event: Any) -> None:
        if self._packed is not None:
            self._entries = self._packed.read(0, len(self._sizes))
            self._packed = None
        # HTTP replay passes the already encoded payload, so the byte limit
        # and the live stream can share a single serialization.
        nbytes = _event_nbytes(event) if self._max_bytes > 0 else 0
        if self._compact and nbytes >= _PREFIX_CHARS and type(event) is str:
            if not self._prefix and self._entries:
                previous = self._entries[-1]
                if (
                    type(previous) is str
                    and len(previous) >= _PREFIX_CHARS
                    and event.startswith(previous[:_PREFIX_CHARS])
                ):
                    self._prefix = previous[:_PREFIX_CHARS]
            if self._prefix and event.startswith(self._prefix):
                event = event[_PREFIX_CHARS:]
                self._last_suffix_seq = self.next_seq
        self._entries.append(event if self._compact else (self.next_seq, event))
        self._sizes.append(nbytes)
        self._nbytes += nbytes
        self.next_seq += 1
        self._trim()
        self._wake()

    def _skip_event(self) -> None:
        """A missing snapshot breaks the contiguous log just like a trim past its sequence."""
        self._drop(len(self._entries))
        self._nbytes = 0
        self.forgotten_through = self.next_seq
        self.next_seq += 1
        self._wake()

    def finish(self) -> None:
        self.done = True
        self.finished_at = time.monotonic()
        self._wake()

    def expired(self, retention_secs: float, now: float | None = None) -> bool:
        """Whether this job's retention window has lapsed."""
        if self.finished_at is None:
            return False
        now = time.monotonic() if now is None else now
        return now - self.finished_at >= retention_secs

    def _wake(self) -> None:
        """Release every long-poll waiter.

        Deliberately synchronous, which is why `append` and `finish` are too:
        the producer calls `finish` from a ``finally`` that may already be
        unwinding a cancellation, and awaiting a lock there is how you get a
        cancelled run whose readers hang until their timeout.
        """
        for waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)
        self._waiters.clear()

    def read(
        self,
        after: int = 0,
        limit: int = DEFAULT_READ_LIMIT,
    ) -> tuple[list[tuple[int, Any]], int, bool, bool]:
        """``(events, next_cursor, done, gapped)`` for the events after ``after``.

        ``next_cursor`` is the last seq in the batch, or ``after`` untouched
        when the batch is empty, so it can always be fed straight back in.
        ``done`` means the run finished *and* this batch reached the end: a
        terminal run whose events don't fit in one page reports ``False`` so
        the caller keeps paging instead of stopping on the flag.
        ``gapped`` means ``after`` is behind the retained window — the events
        between the cursor and the floor were dropped. The caller must treat
        that as ``expired``, not skip to the new head.
        """
        if after < self.forgotten_through:
            return [], after, True, True
        limit = max(1, min(limit, MAX_READ_LIMIT))
        start = max(after, 0)
        offset = start - self.forgotten_through
        batch = self._snapshot(offset, limit)
        next_cursor = batch[-1][0] if batch else after
        return batch, next_cursor, self.done and next_cursor >= self.last_seq, False

    async def wait(self, after: int = 0, timeout: float = 0.0) -> None:
        """Block until something lands past ``after``, the run ends, or timeout.

        Returns rather than raising on timeout — the caller re-reads either way.
        """
        if timeout <= 0 or after < self.forgotten_through:
            return
        waiter = self._waiter()
        try:
            if self.done or self.last_seq > after:
                return
            await asyncio.wait_for(waiter, timeout)
        except TimeoutError:
            pass
        finally:
            self._discard(waiter)

    async def follow(self, after: int = 0) -> AsyncGenerator[tuple[int, Any], None]:
        """Yield ``(seq, event)`` from ``after`` until the run is done.

        The streaming face of `read`, for SSE. Starting at a non-zero ``after``
        replays the backlog first and then continues live, so a reconnecting
        stream and a fresh one are the same code path.
        """
        cursor = after
        while True:
            batch, cursor, done, gapped = self.read(cursor, limit=MAX_READ_LIMIT)
            if gapped:
                return
            if not batch and not done:
                # Allocate only when we may sleep. Recheck after registration
                # so the last append or finish can never leave a reader stuck.
                waiter = self._waiter()
                try:
                    if not self.done and self.last_seq <= cursor:
                        await waiter
                finally:
                    self._discard(waiter)
                continue

            for entry in batch:
                yield entry
            if not self.replayable:
                self._forget_through(cursor)
            if done:
                return

    def _waiter(self) -> asyncio.Future:
        waiter = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        return waiter

    def _discard(self, waiter: asyncio.Future) -> None:
        if waiter in self._waiters:
            self._waiters.remove(waiter)

    def _forget_through(self, seq: int) -> None:
        """Drop the log up to ``seq``. Only sound with a single reader."""
        keep = seq - self.forgotten_through
        if keep > 0:
            self._nbytes -= sum(self._sizes[:keep])
            self._drop(keep)

    def _drop(self, count: int) -> None:
        del self._entries[:count]
        del self._sizes[:count]
        self.forgotten_through += count
        if self.forgotten_through >= self._last_suffix_seq:
            self._prefix = ""

    def _over_cap(self, n: int, nbytes: int) -> bool:
        return (self._max_events > 0 and n > self._max_events) or (self._max_bytes > 0 and nbytes > self._max_bytes)

    def _trim(self) -> None:
        """Drop the oldest events until the ring fits. Never drops the tip.

        Applies to non-replayable logs too. Those are normally kept small by
        `follow` forgetting each batch as it is consumed, but that only happens
        while a reader is attached — and the run deliberately outlives its
        reader, so a `/run` whose handler went away (shutdown, an outer
        timeout) would otherwise append into an unbounded list for the rest of
        the run. Forgetting stays the fast path; this is the backstop.
        """
        drop = 0
        n = len(self._entries)
        nbytes = self._nbytes
        while n - drop > 1 and self._over_cap(n - drop, nbytes):
            nbytes -= self._sizes[drop]
            drop += 1
        if drop:
            self._drop(drop)
            self._nbytes = nbytes


def _event_nbytes(event: Any) -> int:
    dump_json = getattr(event, "model_dump_json", None)
    if callable(dump_json):
        return len(dump_json())
    if isinstance(event, str):
        return len(event)
    if isinstance(event, (bytes, bytearray)):
        return len(event)
    return len(repr(event))


class JobStore:
    def __init__(
        self,
        retention_secs: float = DEFAULT_RETENTION_SECS,
        max_events: int | None = DEFAULT_MAX_EVENTS,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
        *,
        retain_tasks: bool = True,
        share_trace_pool: bool = False,
    ) -> None:
        self._jobs: dict[str, Job] = {}
        self._pack_queue: asyncio.Queue[tuple[weakref.ReferenceType[Job], int]] | None = None
        # All jobs have the same retention window. Track them in completion
        # order so a new request only pays for ids that actually expired.
        # Non-replayable jobs keep only this entry for the require_new check.
        self._finished_ids: OrderedDict[str, float] = OrderedDict()
        self._retain_tasks = retain_tasks
        self._share_trace_pool = share_trace_pool
        # Limit synchronous parent decodes per loop turn, even when idle sockets have been reaped.
        self._cache_reads = asyncio.Semaphore(24) if share_trace_pool else None
        self._retention_secs = retention_secs
        self._max_events = max_events
        self._max_bytes = max_bytes

    def create_job(
        self,
        runnable,
        params,
        job_id: str | None = None,
        replayable: bool = True,
        require_new: bool = False,
        *,
        encode_event: Callable[[Any], str] | None = None,
    ) -> tuple[str, Job]:
        """Start ``runnable`` on its own task, tracked under ``job_id``.

        Raises `RunIdInUse` if a running job already holds that id, or, with
        ``require_new``, any job this store still knows (finished ones within the
        retention window: a caller retrying after a lost response must not start
        the run twice). Pass ``replayable=False`` for a consumer that reads the
        run to completion in one pass and needs no reconnection (see `Job`).
        With ``encode_event``, readers get the encoded snapshot instead of
        the original object, so the log need not retain its object graph.
        """
        _job_id: str = job_id if job_id is not None else uuid7(as_type="hex")  # type: ignore
        # `get_job` expires lazily, one id at a time; sweep here as well so the
        # dict itself stays bounded when finished jobs are never read back.
        self.reap()
        existing = self.get_job(_job_id)
        if existing is not None and (not existing.done or require_new):
            raise RunIdInUse(_job_id, finished=existing.done)
        if require_new and _job_id in self._finished_ids:
            raise RunIdInUse(_job_id, finished=True)

        job = Job(
            replayable=replayable,
            max_events=self._max_events,
            max_bytes=self._max_bytes,
            compact=encode_event is not None,
        )
        task = asyncio.create_task(self._run(runnable, params, job, _job_id, encode_event))
        job.task = task
        self._finished_ids.pop(_job_id, None)
        self._jobs[_job_id] = job
        # An eager task can finish before the store registers it.
        if job.done:
            self._index_finished(_job_id, job)
        # A task cancelled before its coroutine starts never runs _run's finally.
        task.add_done_callback(lambda _: self._task_done(_job_id, job))
        return _job_id, job

    def get_job(self, job_id: str, now: float | None = None) -> Job | None:
        """The job, or ``None`` once its window has lapsed (or it never existed here).

        Expiry is evaluated here rather than only in `reap`, so the retention
        window holds on an idle server too — otherwise a job's lifetime depends
        on whether more traffic happens to arrive.

        Callers must not read ``None`` as "finished cleanly": it also covers a
        run this process never had. Both mean the log is unavailable, which is
        what the `/events` route reports as ``expired``.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.expired(self._retention_secs, now):
            del self._jobs[job_id]
            self._finished_ids.pop(job_id, None)
            return None
        return job

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job by its ID.

        Returns True if the job was found and cancelled, False otherwise —
        including for a job that is merely being retained after finishing,
        which is not cancellable however addressable it still is.
        """
        job = self._jobs.get(job_id)
        if job is None or job.done:
            return False
        return job.task.cancel() if job.task is not None else False

    def reap(self, now: float | None = None) -> None:
        """Forget every job whose retention window has passed."""
        now = time.monotonic() if now is None else now
        while self._finished_ids:
            oldest = next(iter(self._finished_ids))
            if now - self._finished_ids[oldest] < self._retention_secs:
                break
            self._finished_ids.popitem(last=False)
            self._jobs.pop(oldest, None)

    def _task_done(self, job_id: str, job: Job) -> None:
        if not job.done:
            job.finish()
            self._index_finished(job_id, job)
        if not self._retain_tasks:
            # Keep replay events while releasing the task context and any
            # cancellation traceback that still references the request.
            job.task = None

    def _index_finished(self, job_id: str, job: Job) -> None:
        if self._jobs.get(job_id) is not job:
            return  # The id was already reused or expired.
        assert job.finished_at is not None
        self._finished_ids[job_id] = job.finished_at
        if not job.replayable:
            del self._jobs[job_id]
        elif job._compact and MIN_BYTES <= job._nbytes <= DEFAULT_MAX_BYTES:
            queue = self._pack_queue
            if queue is not None and not queue.full():
                queue.put_nowait((weakref.ref(job), job._nbytes))

    async def pack_finished(self) -> None:
        """One consumer per HTTP lifespan. Excess work stays readable in plain form."""
        # Standard-library DEFLATE competed with first text under sustained load.
        # Leave the original log untouched on installs without the optional codec.
        if find_spec("zstandard") is None:
            return
        queue = self._pack_queue = asyncio.Queue(maxsize=1024)
        try:
            while True:
                # Amortize executor handoffs for bursts without waiting for more jobs.
                first, size = await queue.get()
                refs = [first]
                # Stop collecting once a batch reaches 8 MiB. A single large job
                # may exceed that, but never combine a burst of 32 MiB logs.
                while size < 8 * 1024 * 1024 and len(refs) < 16 and not queue.empty():
                    ref, nbytes = queue.get_nowait()
                    refs.append(ref)
                    size += nbytes
                try:
                    await self._pack_batch(refs)
                except Exception:
                    # An optional space saving must never affect job completion or replay.
                    logging.getLogger(__name__).exception("Failed to compress replay logs")
                finally:
                    for _ in refs:
                        queue.task_done()
        finally:
            self._pack_queue = None

    async def _pack_batch(self, refs: list[weakref.ReferenceType[Job]]) -> None:
        batch = []
        for ref in refs:
            job = ref()
            if job is not None and not job.expired(self._retention_secs):
                batch.append((job, job.next_seq, job._entries.copy()))
        if not batch:
            return

        def compress():
            return [pack(entries) for _, _, entries in batch]

        results = await asyncio.to_thread(compress)
        for (job, seq, _), packed in zip(batch, results, strict=True):
            if packed is not None and seq == job.next_seq:
                # Readers already have their own batch. Publish on the event loop in
                # one step, preserving the original sizes, prefix and cursor floor.
                job._packed = packed
                job._entries = []

    async def _run(self, runnable, params, job: Job, job_id: str, encode_event):
        from ..platform._http_session import platform_http_session

        try:
            async with platform_http_session(share_trace_pool=self._share_trace_pool, cache_reads=self._cache_reads):
                async for event in runnable(**params):
                    if encode_event is not None:
                        try:
                            event = encode_event(event)
                        except Exception as exc:
                            # Serialization belongs to the reader. A bad event must not
                            # abort the producer or look like a successful end of stream.
                            logging.getLogger(__name__).warning("Could not encode stream event: %s", type(exc).__name__)
                            job._skip_event()
                            continue
                    job.append(event)
        finally:
            job.finish()
            self._index_finished(job_id, job)
