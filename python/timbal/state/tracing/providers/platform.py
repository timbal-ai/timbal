from __future__ import annotations

import asyncio
import atexit
import contextlib
import contextvars
import functools
import gzip
import hashlib
import itertools
import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from time import perf_counter_ns, time_ns
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import structlog
from pydantic_core import from_json

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from .. import uploads
from ..trace import Trace
from .base import TracingProvider, _inputs_changed

if TYPE_CHECKING:
    from collections.abc import Callable

    from ....platform._http_session import _ServerTraceSession, _Session
    from ...config import PlatformConfig
    from ...context import RunContext

logger = structlog.get_logger(__name__)
_RecentEntry = tuple[float, bytes, str | None]


@functools.lru_cache(maxsize=16)
def _parse_cache_limits(
    raw_capacity: str | None, raw_ttl: str | None, default_capacity: int, default_ttl: float
) -> tuple[int, float]:
    """Memoized per raw value, so an invalid setting warns once instead of on every store."""
    capacity, ttl = default_capacity, default_ttl
    if raw_capacity is not None:
        try:
            capacity = int(raw_capacity)
            if capacity < 0:
                raise ValueError
        except ValueError:
            logger.warning("invalid_trace_cache_capacity", value=raw_capacity, default=default_capacity)
            capacity = default_capacity
    if raw_ttl is not None:
        try:
            ttl = float(raw_ttl)
            if not math.isfinite(ttl) or ttl < 0:
                raise ValueError
        except ValueError:
            logger.warning("invalid_trace_cache_ttl", value=raw_ttl, default=default_ttl)
            ttl = default_ttl
    return capacity, ttl


class _Saves:
    """One run's saves in flight, and the newest snapshot among its saves that finished."""

    __slots__ = ("newest", "pending")

    def __init__(self) -> None:
        # snapshot -> resolved when that save finishes, successfully or not
        self.pending: dict[int, asyncio.Future[None]] = {}
        self.newest = -1


_MAX_ON_WIRE = 2
_UNSAVED_MAX = 256


class _Round:
    """One PATCH can serve several writers. Cancelling one writer only cancels its own wait."""

    __slots__ = ("completion", "task", "writers")

    def __init__(self, loop: asyncio.AbstractEventLoop, writer: asyncio.Future[None]) -> None:
        self.completion = loop.create_future()  # readers and shutdown wait even if all writers have left
        self.task: asyncio.Task[None]  # keep the queued upload alive independently of its callers
        self.writers = [writer]

    def active(self) -> bool:
        # Shutdown can request cancellation before the sender's done callback gets to retire it.
        return not self.task.done() and not self.task.cancelling()

    def finish(self, error: BaseException | None = None) -> None:
        self.completion.set_result(None)
        for writer in self.writers:
            if writer.done():
                continue
            if error is None:
                writer.set_result(None)
            elif isinstance(error, asyncio.CancelledError):
                writer.cancel()
            else:
                writer.set_exception(error)


class _Flight:
    """Track a run's queued round, its PATCHes on the wire and which round covers the latest save."""

    __slots__ = (
        "arrival",
        "context",
        "key",
        "latest",
        "loop",
        "next",
        "on_wire",
        "provider",
        "sent",
    )

    def __init__(self, key: str, loop: asyncio.AbstractEventLoop) -> None:
        self.key = key
        # The provider class that saved last: a resend must keep its configuration (compress=, deltas=, ...).
        self.provider: type[PlatformTracingProvider] | None = None
        self.loop = loop
        self.context: RunContext | None = None
        self.next: _Round | None = None
        self.sent: list[_Round] = []
        self.on_wire: dict[asyncio.Task, float] = {}  # save -> loop time it went out
        self.arrival: asyncio.Future[None] | None = None  # wakes the queued round when a save joins
        self.latest: _Round  # the newest round, even if an older PATCH outlives it

    def waits(self) -> list[asyncio.Future[None]]:
        """The rounds not settled yet: a read of this run must not overtake them."""
        rounds = [r.completion for r in self.sent]
        if self.next is not None:
            rounds.append(self.next.completion)
        return rounds

    def terminal(self) -> bool:
        return _ended(self.context)

    def retire(self, joined: _Round, task: asyncio.Task) -> bool:
        """Drop the sender. A newer PATCH may already have settled this round while it stalled."""
        self.on_wire.pop(task, None)
        if self.next is joined:
            self.next = None
            self.arrival = None
        flights = PlatformTracingProvider._flights
        if not self.on_wire and self.next is None and flights.get(self.key) is self:
            del flights[self.key]
        return not joined.completion.done()


def _ended(run_context: RunContext | None) -> bool:
    """The run's root finished: its next save is the end of the run."""
    root = run_context.root_span() if run_context is not None else None
    return root is not None and root.t1 is not None


def _retrieve(future: asyncio.Future) -> None:
    """Mark a round's error seen: every caller of it may have been cancelled."""
    if not future.cancelled():
        future.exception()


def _owner(run_context: RunContext, default: type[PlatformTracingProvider]) -> type[PlatformTracingProvider]:
    """The provider class a run saves with (a configured subclass), for resending it from its context alone."""
    provider = getattr(run_context, "_tracing_provider", None)
    if isinstance(provider, type) and issubclass(provider, PlatformTracingProvider):
        return provider
    return default


def _transient(exc: BaseException) -> bool:
    """A failure worth sending the same save again for: 429, 5xx, a timeout or a dropped connection
    (what ``_request`` already retried a few times), not a request the platform turned down."""
    import httpx

    from ....errors import PlatformError

    if isinstance(exc, PlatformError):
        status = exc.status_code
        return status is None or status == 429 or status >= 500
    return isinstance(exc, httpx.TransportError | OSError | TimeoutError)


def _send_done(flight: _Flight, joined: _Round, task: asyncio.Task[None]) -> None:
    """Deliver any failure, including cancellation before the sender even ran."""
    error = asyncio.CancelledError() if task.cancelled() else task.exception()
    if error is None:
        return  # success wakes writers inline, without an extra event-loop turn
    if not flight.retire(joined, task):
        return
    if joined in flight.sent:
        flight.sent.remove(joined)
    if _transient(error) and flight.terminal():
        # Start the retry before waking a caller that may immediately flush and cancel it.
        (flight.provider or PlatformTracingProvider)._schedule_retry(flight)
    joined.finish(error)


def _flush_timeout() -> float:
    raw = os.environ.get("TIMBAL_TRACE_FLUSH_TIMEOUT_SECS")
    try:
        value = float(raw) if raw is not None else 5.0
        if not math.isfinite(value) or value < 0:
            raise ValueError
    except ValueError:
        logger.warning("invalid_trace_flush_timeout", value=raw, default=5.0)
        value = 5.0
    return value


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError
    except ValueError:
        logger.warning("invalid_trace_setting", name=name, value=raw, default=default)
        return default
    return value


# Set in the task a keep-alive save runs in: it is no progress of the run's own.
_KEEPALIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("timbal_trace_keepalive", default=False)
# Set by get_strict around its get(): that read asks for the whole trace, never the select=resume projection.
# A context variable, not an argument: a subclass that overrides get() is still the one get_strict calls.
_WHOLE_TRACE: contextvars.ContextVar[bool] = contextvars.ContextVar("timbal_trace_whole_read", default=False)
_KEEPALIVES_MAX = 2048


class _KeepAlive:
    """A run in flight: when it last saved for itself, and the timer for its next keep-alive save."""

    __slots__ = ("context", "handle", "loop", "progress", "provider")

    def __init__(self, context: RunContext, provider: type, loop: asyncio.AbstractEventLoop, progress: float):
        self.context = context
        self.provider = provider
        self.loop = loop
        self.progress = progress
        self.handle: asyncio.TimerHandle | None = None

    def cancel(self) -> None:
        if self.handle is not None:
            self.handle.cancel()
            self.handle = None


def _keepalive_done(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        # The next save of the run, or the next keep-alive (the timer was re-armed when it started), tries again.
        logger.warning("platform_trace_keepalive_failed", error=str(error))


def _flush_at_exit(loop_factory: Callable[[], asyncio.AbstractEventLoop]) -> None:
    """Scripts: ``asyncio.run`` cancels saves still pending when its coroutine returns. Resend those runs'
    latest state on a fresh loop. A server flushes in its lifespan shutdown, before this runs."""
    if not PlatformTracingProvider._unsaved:
        return
    try:
        asyncio.get_running_loop()
        return  # still inside a loop in this thread: nothing here can block on it
    except RuntimeError:
        pass
    # At atexit the default thread pool has stopped. Use the platform helper's daemon workers
    # for DNS and gzip so a stuck lookup cannot hold the process past the flush deadline.
    with contextlib.suppress(Exception), asyncio.Runner(loop_factory=loop_factory) as runner:
        runner.run(PlatformTracingProvider.flush())


DELTA_MEDIA_TYPE = "application/vnd.timbal.trace-delta+json"
_DELTA_RUNS_MAX = 2048
# Entries of each kind kept in the capability cache besides the hosts of app runs (``_host_caps``): declared
# families (one per org, say) and runs' own destinations (one per run), each bounded on its own.
_CAPS_FAMILIES_MAX = 1024
# Saves and reads run on event loops in more than one thread (a worker per thread, the flush at exit): the
# capability cache is read, filled, refreshed and evicted under this lock.
_CAPS_LOCK = threading.Lock()
_COMPRESS_INLINE_MAX = 256 * 1024


def _compress_sync(body: bytes, encoding: str) -> bytes:
    if encoding == "zstd":
        from zstandard import ZstdCompressor

        # Keep a right-sized allocation for the cache, as for completed replay blocks.
        return memoryview(ZstdCompressor(level=3).compress(body)).tobytes()
    return gzip.compress(body, 5)


async def _compress(body: bytes, encoding: str) -> bytes:
    """Create and release the compressor on the worker for large traces."""
    if len(body) <= _COMPRESS_INLINE_MAX:
        return _compress_sync(body, encoding)
    return await asyncio.to_thread(_compress_sync, body, encoding)


class _HostCaps:
    """What a platform host advertised it accepts (learned from its responses), and what it turned down."""

    __slots__ = ("delta", "delta_rejected", "gzip", "gzip_rejected", "select_resume", "zstd", "zstd_rejected")

    def __init__(self) -> None:
        self.gzip = False
        self.zstd = False
        self.zstd_rejected = False
        self.delta = False
        # A rejection outlives later advertisements (a proxy may pass the header but not the body) and
        # overrides a forced format, so one bad host never drops saves.
        self.gzip_rejected = False
        self.delta_rejected = False
        self.select_resume = False

    def learn(self, headers) -> None:
        found = _header_items(headers)
        encodings = found.get("accept-encoding", "").lower().split(",")
        for item in encodings:
            if item.strip() == "gzip":
                self.gzip = True
            elif item.strip() == "zstd":
                self.zstd = True
        if DELTA_MEDIA_TYPE in found.get("accept-patch", "").lower():
            self.delta = True
        if "resume" in found.get(SELECT_HEADER, "").lower():
            self.select_resume = True
        stored = found.get(SNAPSHOT_HEADER, "").strip()
        if stored.isdigit():
            _observe_snapshot(int(stored))


class RunPath(str):
    """A run path that says which runs share its endpoint: what ``_run_path`` returns when it knows.

    ``family`` names the endpoint and is a prefix of the path, so a declaration is tied to the route it
    declares, e.g. ``RunPath(f"orgs/{org}/chat/runs/{run_id}", family=f"orgs/{org}/chat/runs")``. What that
    endpoint advertised (compression, span deltas, ``select=resume``) and refused is then learned once for all its
    runs. A plain string declares nothing: that run's destination keeps its own, which is always right (one
    destination is one endpoint) and costs relearning per run, including one refused save per run for a format
    the endpoint advertises (or is forced) and then refuses. Whoever computes the path declares it: a subclass
    or ``configured()`` copy that returns another path declares again or keeps the default. A family shared
    by routes that are not one endpoint (one too short a prefix) is the author's declaration, and trusted.
    """

    family: str

    def __new__(cls, path: str, family: str) -> RunPath:
        if not isinstance(path, str):
            raise TypeError("RunPath's path is a string")
        if not isinstance(family, str) or not family:
            raise TypeError("RunPath(family=...) is a non-empty string: the name every run of its endpoint shares")
        if not path.startswith(family):
            raise ValueError(f"RunPath family {family!r} is not a prefix of its path {path!r}")
        run_path = super().__new__(cls, path)
        run_path.family = family
        return run_path

    def __getnewargs__(self) -> tuple[str, str]:
        return str(self), self.family  # copy and pickle rebuild it with its family


class RunNotStored(LookupError):
    """Raised by a ``_run_path`` for a run this provider does not store (a registry that does not know it).

    Reads answer it as not stored (``None``), as they do a 404; saves fail on it. Only this exception: any other
    one ``_run_path`` raises, a ``KeyError`` included, is a bug or a misconfiguration and goes to the caller (read
    as "not stored", an HTTP resume would run without the tool policy of the run it resumes).
    """


def _header_items(headers) -> dict[str, str]:
    items = getattr(headers, "items", None)
    if items is None:
        return {}
    return {str(name).lower(): value for name, value in items() if isinstance(value, str)}


_TRACE_POOLS: dict[asyncio.AbstractEventLoop, _Session] = {}
# A plain get() on the same loop must not determine how later server bursts are pooled.
_SERVER_TRACE_POOLS: dict[asyncio.AbstractEventLoop, _ServerTraceSession] = {}


@contextlib.contextmanager
def _as_run(run_context: RunContext):
    """Make ``run_context`` the current run for one request: ``_request`` takes host and credentials from the
    current run, and a save can be sent from outside its run (a shutdown flush, a resend at exit)."""
    from ... import get_run_context, set_run_context

    previous = get_run_context()
    if previous is run_context:
        yield
        return
    set_run_context(run_context)
    try:
        yield
    finally:
        set_run_context(previous)


@contextlib.contextmanager
def _pooled():
    """Trace requests on this loop share one connection pool, so a save does not pay a TLS handshake each time.

    Uses the platform HTTP session (no response cookies, per loop and process); an explicit caller scope
    keeps its own pool. Server jobs opt into the loop pool for traces only.
    The idle reaper and :meth:`PlatformTracingProvider.flush` close the pool.
    """
    from ....platform._http_session import _SESSION, _ServerTraceSession, _Session

    current = _SESSION.get()
    server = False
    if current is not None and current.usable():
        if not current.share_trace_pool:
            yield
            return
        server = True
    loop = asyncio.get_running_loop()
    pools = _SERVER_TRACE_POOLS if server else _TRACE_POOLS
    for stale in [other for other in pools if other.is_closed()]:
        del pools[stale]
    session = pools.get(loop)
    if session is None or not session.usable():
        session = pools[loop] = _ServerTraceSession() if server else _Session()
    token = _SESSION.set(session)
    try:
        yield
    finally:
        _SESSION.reset(token)


async def close_idle_trace_pool(idle_seconds: float) -> None:
    """Retire an idle trace pool even when no further request comes to expire the sockets."""
    loop = asyncio.get_running_loop()
    session = _SERVER_TRACE_POOLS.get(loop)
    if session is None:
        return
    cutoff = loop.time() - idle_seconds
    if not session.borrowers and session.idle_since <= cutoff:
        del _SERVER_TRACE_POOLS[loop]
        session.retired = True
    try:
        await session.close_idle_pools(cutoff)
    except Exception as exc:
        # A close failure must not stop reaping jobs and other clients.
        logger.warning("trace_pool_close_failed", error_type=type(exc).__name__)


async def _close_pool() -> None:
    loop = asyncio.get_running_loop()
    for pools in (_SERVER_TRACE_POOLS, _TRACE_POOLS):
        session = pools.pop(loop, None)
        if session is not None:
            session.retired = True
            await session.close_if_idle()


SNAPSHOT_HEADER = "x-timbal-snapshot"
APPLIED_HEADER = "x-timbal-snapshot-applied"
SELECT_HEADER = "x-timbal-select"
_last_snapshot = 0
# Event loops in other threads save too: two equal numbers would make the platform drop the second as stale.
_snapshot_lock = threading.Lock()
# time_ns() - perf_counter_ns(), taken at an edge of the wall clock's tick (see _epoch_ns); None until first use.
_epoch_offset_ns: int | None = None


def _epoch_ns() -> int:
    """ns since the epoch with ``perf_counter``'s resolution.

    Before Python 3.13, Windows' ``time_ns()`` ticks every 15.6 ms: a process continuing a run in the same
    tick as the last save of another would send the same number, and the platform would drop it as stale.
    The offset to ``perf_counter_ns()`` (fine everywhere) is taken once, right as the wall clock ticks over,
    so it is exact; waiting for that edge costs at most one tick, once per process (nothing where the
    wall clock is fine).
    """
    global _epoch_offset_ns
    if _epoch_offset_ns is None:
        start = time_ns()
        while (now := time_ns()) == start:
            pass
        _epoch_offset_ns = now - perf_counter_ns()
    return _epoch_offset_ns + perf_counter_ns()


def _next_snapshot() -> int:
    """Strictly increasing within the process and, by the clock, across processes (ns since the epoch).

    The platform ignores a save whose snapshot is not newer than the last it applied to the run, and a
    run can be continued by another process (an approval resumed elsewhere): a per-process counter
    would restart below what the first process sent.
    """
    global _last_snapshot
    with _snapshot_lock:
        _last_snapshot = max(_last_snapshot + 1, _epoch_ns())
        return _last_snapshot


def _observe_snapshot(stored: int) -> None:
    """The platform said it holds ``stored``: number later saves above it, whatever this clock says."""
    global _last_snapshot
    with _snapshot_lock:
        _last_snapshot = max(_last_snapshot, stored)


class _DeltaRun:
    """Spans of one run the platform acknowledged, by fingerprint, and each span's start index (root = 0).

    ``root_stored``: the platform acknowledged a full root carrying ``memory`` (see ``_delta_body``).
    """

    __slots__ = ("acked", "root_stored", "seq")

    def __init__(self) -> None:
        self.acked: dict[str, str] = {}
        self.seq: dict[str, int] = {}
        self.root_stored = False


class PlatformTracingProvider(TracingProvider):
    """Platform tracing provider using platform-wide storage.

    Can be configured with an explicit ``PlatformConfig`` via ``configured()``::

        from timbal.state.config import PlatformConfig, PlatformAuth, PlatformAuthType, PlatformSubject

        provider = PlatformTracingProvider.configured(
            platform_config=PlatformConfig(
                host="api.timbal.ai",
                auth=PlatformAuth(type=PlatformAuthType.BEARER, token="t2_..."),
                subject=PlatformSubject(org_id="1", app_id="400"),
            )
        )
        agent = Agent(model="...", tracing_provider=provider)

    When ``platform_config`` is not set, credentials are resolved from the
    run context and, as a last resort, from environment variables
    (``TIMBAL_API_KEY``, ``TIMBAL_ORG_ID``, ``TIMBAL_APP_ID``).

    The traces this process stored most recently are read back from memory:
    a voice call starts each turn from the one before it, in the same process,
    a moment after storing it, and would otherwise fetch it over the network
    twice (memory and session data) before the model is called.

    ``TIMBAL_TRACE_CACHE_MAX_ENTRIES`` (default 256) and
    ``TIMBAL_TRACE_CACHE_TTL_SECS`` (default 300) control this process-wide
    cache. Either set to zero disables caching. The cache also holds at most
    64 MiB of serialized traces. Expired entries are removed on cache reads
    and writes; there is no background cleanup task.

    Reading a run this process is still saving waits for those saves first,
    up to ``_save_wait_s`` (default 2 s), cache or no cache: until the PATCH
    lands, the platform may answer 404 or an older snapshot.
    """

    platform_config: PlatformConfig | None = None
    """The platform config of runs that use this provider, and of their traces: a run started without one
    takes it (``RunContext``), and its model router, tools and files use it too."""

    trace_platform_config: PlatformConfig | None = None
    """Credentials for the traces alone (``configured(trace_platform_config=...)``): every request of this
    provider uses it, and it never becomes a run's config, which stays what the run resolved for itself
    (passed, ``platform_config`` above, or the environment). For a provider that stores runs somewhere other
    than an app's runs (:meth:`_run_path`), or with a token of its own."""

    default_durability = "buffered"
    """A save is a PATCH round trip: awaiting one per finished span adds seconds to a long turn. Saves while
    the run goes are stored in the background instead; its end, and every other barrier, still waits.
    ``durability="sync"`` or ``TIMBAL_TRACE_DURABILITY=sync`` awaits every save again."""

    overlapping_saves = True
    """``_store`` keeps a run's saves in order itself: one PATCH on the wire per run, the saves asked for
    meanwhile folded into the next, each numbered (``X-Timbal-Snapshot``) so the host drops one that is not
    newer than the last it applied. Queued one behind the other they would each be a round trip.

    Known gaps, older than this flag and tracked apart from it: a PATCH sent again after an answer asking for it
    ("too large", a refused format, an unconfirmed delta, stale), a shutdown flush on another event loop, and a
    background resend carry the copy of the run they were given, which with a ``_trace_redactor`` can be older
    than what a later save sent."""

    compress: bool | None = None
    """True forces gzip, False sends plain JSON. By default honor TIMBAL_TRACE_GZIP,
    then prefer Zstandard when installed and advertised by the endpoint, then negotiated gzip."""

    deltas: bool | None = None
    """Send span deltas instead of whole traces (``Content-Type: application/vnd.timbal.trace-delta+json``):
    a save carries the finished spans the platform has not acknowledged and a root header; the run's end
    carries the full root. ``None``: once the endpoint advertised it (``Accept-Patch``, RFC 5789). An endpoint
    that rejects either format (400/415/422) while it takes the same save without it falls back to whole
    uncompressed traces for good, forced or not (per endpoint: the host, for an app's runs; see ``_family``)."""

    keepalive_s: float | None = None
    """While a run is in flight and has not saved for this long (a long tool call, a slow model), it saves
    again, so the platform never takes it for dead: past ``RUN_TIMEOUT_MINUTES`` (30 on the platform) without
    a save, a running run reads ``timeout``. With deltas the save is the root header alone. ``None``:
    ``TIMBAL_TRACE_KEEPALIVE_SECS``, default 300; 0 turns it off. Runs that save only at their end
    (``durability="end"``) never keep alive. Keep-alive saves are not the run's progress: one that has not
    saved for itself in ``TIMBAL_TRACE_KEEPALIVE_MAX_SECS`` (default 4 h; a hung tool) stops, and reads
    ``timeout`` again."""

    # host (app runs) or "host family" -> what it advertised and refused. Families are bounded (_CAPS_FAMILIES_MAX).
    _caps: ClassVar[OrderedDict[str, _HostCaps]] = OrderedDict()
    _delta_runs: ClassVar[OrderedDict[str, _DeltaRun]] = OrderedDict()
    # run key -> its keep-alive timer, while the run is in flight and has saved at least once.
    _keepalives: ClassVar[OrderedDict[str, _KeepAlive]] = OrderedDict()

    # run key -> (monotonic save time, self-contained snapshot, content encoding)
    _recent: ClassVar[OrderedDict[str, _RecentEntry]] = OrderedDict()
    # Snapshots are numbered as they are taken (_next_snapshot): saves of one run overlap (parallel
    # tools, background children) and their PATCHes can finish in any order.
    # run key -> the run's saves in flight. Kept apart from _recent so eviction cannot lose it, and dropped
    # with the run's last save in flight: any later save takes a higher number.
    _saving: ClassVar[dict[str, _Saves]] = {}
    # run key -> its single-flight state while a round is queued or on the wire.
    _flights: ClassVar[dict[str, _Flight]] = {}
    # How long a run's end waits behind a PATCH still on the wire before going anyway.
    _stall_s: ClassVar[float] = 10.0
    # run key -> its latest context, while a save asked for has not landed (failed, or still on its way).
    _unsaved: ClassVar[OrderedDict[str, RunContext]] = OrderedDict()
    # run key -> the snapshots this process sent for it (0.1: a newer stored one that is not ours is a takeover).
    _own_snapshots: ClassVar[OrderedDict[str, deque[int]]] = OrderedDict()
    _closing: ClassVar[bool] = False
    _exit_hook: ClassVar[bool] = False
    # run key -> the background task resending an ended run whose last save failed on a transient error.
    _retries: ClassVar[dict[str, asyncio.Task]] = {}
    # run key -> runs the platform refused as too large (413): saved whole with long strings cut from then on.
    _oversized: ClassVar[OrderedDict[str, None]] = OrderedDict()
    # Waits between those resends (the last repeats), and how long to keep trying before giving up.
    _retry_delays_s: ClassVar[tuple[float, ...]] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
    _retry_window_s: ClassVar[float] = 600.0
    # The PATCH read timeout when the client has none (its default): the platform parses the trace first.
    _patch_read_timeout_s: ClassVar[float] = 120.0
    # How long a read waits for saves of that run already in flight before asking the platform.
    _save_wait_s: ClassVar[float] = 2.0
    # One entry per live conversation: concurrent calls sharing a process must not evict each other between turns.
    _recent_max: ClassVar[int] = 256
    _recent_max_bytes: ClassVar[int] = 64 * 1024 * 1024
    # Another process may write the same run later (an approval resumed
    # elsewhere); past this, the platform's copy is the one to trust.
    _recent_ttl_s: ClassVar[float] = 300.0

    @classmethod
    def _run_path(cls, platform_config: PlatformConfig, run_id: str) -> str:
        """Where the run ``run_id`` is stored and read: ``orgs/{org_id}/apps/{app_id}/runs/{run_id}``, an app's runs.

        A subclass that stores runs somewhere else on the platform (runs that belong to no app) overrides this,
        and ``_resolve_config`` for its credentials, and gets the whole save pipeline as it is: span deltas,
        gzip, snapshot ordering, keep-alive saves, single flight, retries, reads. Every request and every
        per-run key of this provider comes from it. What a host advertises is learned per host for an app's
        runs (as before), and for any other run per destination, unless the path it returns is a
        :class:`RunPath` that declares the family its runs share (:meth:`_family`). A run it cannot place (a registry that does
        not know it) raises :class:`RunNotStored`: reads answer it as not stored (``None``, as a 404), saves
        fail. Anything else it raises is a bug or a configuration error and goes to the caller.
        """
        subject = platform_config.subject
        if subject is None:
            raise RuntimeError("PlatformTracingProvider requires a subject (org_id + app_id) in platform_config.")
        if not subject.app_id:
            raise ValueError("Cannot use platform tracing provider without an app or project subject")
        return f"orgs/{subject.org_id}/apps/{subject.app_id}/runs/{run_id}"

    @staticmethod
    def _recent_key(platform_config: PlatformConfig, run_path: str) -> str:
        """A run is read back only by the credentials that stored it, at the path it was stored at,
        so memory never answers a request the platform would have refused."""
        token = hashlib.sha256(platform_config.auth.token.get_secret_value().encode()).hexdigest()
        return f"{platform_config.host}/{run_path}#{token}"

    @classmethod
    def _recent_limits(cls) -> tuple[int, float]:
        """Read process settings; invalid values fall back to the defaults."""
        return _parse_cache_limits(
            os.environ.get("TIMBAL_TRACE_CACHE_MAX_ENTRIES"),
            os.environ.get("TIMBAL_TRACE_CACHE_TTL_SECS"),
            cls._recent_max,
            cls._recent_ttl_s,
        )

    @classmethod
    def _prune_recent(cls, now: float, capacity: int, ttl: float) -> None:
        recent = PlatformTracingProvider._recent
        size = sum(len(body) for _, body, _ in recent.values())
        # Entries are ordered by their last successful save, oldest first.
        # Purge expired entries even when the requested key is absent.
        while recent:
            saved_at, body, _ = next(iter(recent.values()))
            if len(recent) <= capacity and size <= cls._recent_max_bytes and now - saved_at < ttl:
                break
            recent.popitem(last=False)
            size -= len(body)

    @classmethod
    def _remember(cls, key: str, snapshot: int, body: bytes | None, encoding: str | None = None) -> None:
        """Settle a finished save of ``snapshot``; ``body`` is None when the save failed."""
        capacity, ttl = cls._recent_limits()
        now = time.monotonic()
        newest = -1
        saves = PlatformTracingProvider._saving.get(key)
        if saves is not None:
            settled = saves.pending.pop(snapshot, None)
            if settled is not None and not settled.done():
                settled.set_result(None)
            if not saves.pending:
                del PlatformTracingProvider._saving[key]
            newest, saves.newest = saves.newest, max(saves.newest, snapshot)
        # An older snapshot finishing after a newer one leaves the cache as the newer one left it.
        if snapshot > newest:
            recent = PlatformTracingProvider._recent
            # Popped even when the body is not kept: the platform may hold this snapshot now.
            recent.pop(key, None)
            if body is not None and len(body) <= cls._recent_max_bytes:
                recent[key] = (now, body, encoding)
        cls._prune_recent(now, capacity, ttl)

    @classmethod
    def _recall(cls, key: str, read: _ParentRead | None = None) -> Trace | None:
        capacity, ttl = cls._recent_limits()
        cls._prune_recent(time.monotonic(), capacity, ttl)
        entry = PlatformTracingProvider._recent.get(key)
        if entry is None:
            return None
        # Session inspection may hand its decode to history only while the
        # exact acknowledged snapshot is still current, after pending saves.
        if read is not None and read.snapshot is not None and read.snapshot[0] is entry:
            return read.snapshot[1]
        _, body, encoding = entry
        if encoding == "gzip":
            body = gzip.decompress(body)
        elif encoding == "zstd":
            from zstandard import ZstdDecompressor

            body = ZstdDecompressor().decompress(body)
        try:
            stored = from_json(body, cache_strings="keys")
        except ValueError:
            # The standard decoder accepts deeper nesting than pydantic-core.
            stored = json.loads(body)
        trace = Trace(stored["trace"], parent_id=stored.get("parent_id"))
        if read is not None and read.snapshot is None:
            read.snapshot = (entry, trace)
            asyncio.get_running_loop().call_soon(read.expire)
        return trace

    @staticmethod
    def _host_caps(host: str, family: str = "", *, create: bool = True) -> _HostCaps:
        """What ``host`` advertised for the runs of ``family`` (:meth:`_family`; ``""``: an app's runs).

        ``create=False``: a family not seen yet is answered with nothing learned and not stored. App runs keep
        one entry per host. Declared families (``=``) and runs' own destinations (``@``) are each the least
        recently used ``_CAPS_FAMILIES_MAX``, bounded apart, so thousands of runs never push out the endpoint
        every one of them leans on, nor the reverse (one evicted learns again what its endpoint takes, and may
        have one save refused again).
        """
        caps_by_key = PlatformTracingProvider._caps
        key = f"{host} {family}" if family else host
        with _CAPS_LOCK:
            caps = caps_by_key.get(key)
            if caps is None:
                caps = _HostCaps()
                if not create:
                    return caps
                caps_by_key[key] = caps
                if family and len(caps_by_key) > _CAPS_FAMILIES_MAX:
                    # "=" declared, "@" a run's own destination: the character after the host (hosts have no
                    # space), not a substring of the name, which may contain anything.
                    same = [known for known in caps_by_key if known.partition(" ")[2][:1] == family[0]]
                    for oldest in same[: max(0, len(same) - _CAPS_FAMILIES_MAX)]:
                        del caps_by_key[oldest]
            elif family:
                caps_by_key.move_to_end(key)
        return caps

    @classmethod
    def _family(cls, run_path: str | None) -> str | None:
        """The key a run's capabilities are kept under besides its host.

        What a host advertised and refused is kept per endpoint (one may take deltas, gzip or the
        ``select=resume`` projection while another does not yet, and a refusal is for good, see ``_HostCaps``),
        and the provider does not guess which paths share one:

        - ``""`` for an app's runs (the default ``_run_path``): their host's entry, as before;
        - ``"=" + family`` for a :class:`RunPath` that declares it: every run of that endpoint shares it;
        - ``"@" + run_path`` otherwise: the run's own destination, one endpoint whatever routes there. Each run
          then learns on its own: its first save goes whole, a format the endpoint advertises (or is forced)
          and then refuses costs one refused save per run, a parent read in another process rarely gets the
          projection (bytes, never a wrong format; the cache's bound keeps the memory flat). So does a
          subclass whose ``_run_path`` only wraps ``super()._run_path``: it is not the default one;
        - ``None`` without a run (``takes_deltas``) for any run path but the default: no destination.
        """
        if getattr(cls._run_path, "__func__", None) is _DEFAULT_RUN_PATH:
            return ""
        if run_path is None:
            return None
        family = getattr(run_path, "family", None)
        return f"={family}" if family else f"@{run_path}"

    @classmethod
    def _family_log(cls, run_path: str) -> dict[str, str]:
        """The family a log line names: none for an app's runs, whose lines stay as they were."""
        family = cls._family(run_path)
        return {"family": family} if family else {}

    @classmethod
    def _family_caps(
        cls, platform_config: PlatformConfig, run_path: str | None = None, *, create: bool = True
    ) -> _HostCaps:
        """What the endpoint of ``run_path`` on ``platform_config``'s host advertised, and what it turned down
        (:meth:`_family`). Nothing learned, and nothing stored, without a run for a non-default ``_run_path``."""
        family = cls._family(run_path)
        if family is None:
            return _HostCaps()
        return cls._host_caps(platform_config.host, family, create=create)

    @classmethod
    def _encoding(cls, caps: _HostCaps, allow_zstd: bool) -> str | None:
        if cls.compress is False:
            return None
        force_gzip = cls.compress is True or os.getenv("TIMBAL_TRACE_GZIP", "").strip().lower() in ("1", "true", "yes")
        if not force_gzip and allow_zstd and caps.zstd and not caps.zstd_rejected:
            from importlib.util import find_spec

            if find_spec("zstandard") is not None:
                return "zstd"
        if not caps.gzip_rejected and (force_gzip or caps.gzip):
            return "gzip"
        return None

    @classmethod
    def _sending_deltas(cls, caps: _HostCaps) -> bool:
        if caps.delta_rejected:
            return False
        return cls.deltas if cls.deltas is not None else caps.delta

    @classmethod
    def takes_deltas(cls, platform_config: PlatformConfig | None = None) -> bool:
        """Whether saves to this provider's endpoint go out as span deltas right now (each save is then small).

        For the config a save of a run whose own config is ``platform_config`` would use: ``_resolve_config``
        is asked with a stand-in run holding only that (so ``trace_platform_config`` comes first, then
        ``platform_config``, then the class's, then the environment's, and a subclass's own
        ``_resolve_config`` is followed; one that needs more of the run than its config answers False). False
        when it finds none. Asking stores nothing. For a ``_run_path`` other than the default there is no
        destination without a run: only a forced ``deltas=True`` answers True, whatever an endpoint refused.
        """
        try:
            cfg = cls._resolve_config(SimpleNamespace(platform_config=platform_config))
        except Exception:
            return False
        return cfg is not None and cls._sending_deltas(cls._family_caps(cfg, create=False))

    @staticmethod
    def _delta_run(key: str) -> _DeltaRun:
        runs = PlatformTracingProvider._delta_runs
        run = runs.get(key)
        if run is None:
            run = runs[key] = _DeltaRun()
            while len(runs) > _DELTA_RUNS_MAX:  # a run whose process died never ends
                runs.popitem(last=False)
        else:
            runs.move_to_end(key)
        return run

    @classmethod
    def _resolve_config(cls, run_context: RunContext):
        """Return platform_config, with the following priority:

        0. cls.trace_platform_config    — the traces' own credentials; returned as is, never written back
        1. run_context.platform_config  — set by auto-detection or a previous call
        2. cls.platform_config          — set explicitly via configured()
        3. env vars / config file       — resolved lazily, written back to run_context

        The resolved config is written back to run_context, so the run's other
        platform calls find it too. This provider's own requests carry the config
        this returns. Credentials for the traces alone go in
        ``trace_platform_config`` (or a subclass returns its own here, without
        writing them onto the run): the run keeps its config for its model
        router, tools and files.
        """
        if cls.trace_platform_config is not None:
            return cls.trace_platform_config  # for the traces alone: never written onto the run
        cfg = run_context.platform_config or cls.platform_config
        if cfg is None:
            from ....state.config_loader import resolve_platform_config

            cfg = resolve_platform_config(None)
            if cfg is None:
                raise RuntimeError(
                    "PlatformTracingProvider requires platform credentials. "
                    "Set TIMBAL_API_KEY, TIMBAL_ORG_ID, and TIMBAL_APP_ID environment variables, "
                    "or pass platform_config=... to configured()."
                )
        run_context.platform_config = cfg
        return cfg

    @classmethod
    @override
    async def get_strict(cls, run_context: RunContext) -> Trace | None:
        """See base class: a 404 is a run the platform does not have; other failures raise.

        Always the whole trace, never the ``select=resume`` projection ``get`` asks for (the root and the agent
        spans, what the next turn's memory needs). Strict reads are the ones that decide what a stored run
        left: restoring a session (``ChatSession``: the approvals and questions it waits for are on the tool
        spans), recovering a dead turn (which calls completed, by their tool spans and model calls), the tool
        policy a resume keeps (nested agents note theirs on the call's span), and the approval claims of a
        provider that makes them (this one does not, yet).
        """
        import httpx

        from ....errors import PlatformError

        whole = _WHOLE_TRACE.set(True)
        try:
            return await cls.get(run_context)
        except PlatformError as error:
            # _request turns a 4xx (but 429) into PlatformError before get() sees the response.
            if error.status_code == 404:
                return None
            raise
        except httpx.HTTPStatusError as error:
            if error.response is not None and error.response.status_code == 404:
                return None
            raise
        finally:
            _WHOLE_TRACE.reset(whole)

    @classmethod
    @override
    async def get(cls, run_context: RunContext | _ParentRead) -> Trace | None:
        """See base class."""
        from ....platform.utils import _request

        read = None
        if isinstance(run_context, _ParentRead):
            read = run_context
            assert read.context is not None
            run_context = read.context
        platform_config = cls._resolve_config(run_context)
        try:
            run_path = cls._run_path(platform_config, run_context.parent_id)
        except RunNotStored:
            return None  # _run_path does not know the run (a registry miss): not stored here, as a 404
        key = cls._recent_key(platform_config, run_path)
        if key in PlatformTracingProvider._recent and (read is None or read.snapshot is None):
            from ....platform._http_session import _SESSION

            session = _SESSION.get()
            if session is not None and session.cache_reads is not None and session.usable():
                await session.cache_reads.acquire()
                session.loop.call_soon(session.cache_reads.release)
        saves = PlatformTracingProvider._saving.get(key)
        flight = PlatformTracingProvider._flights.get(key)
        waits = list(saves.pending.values()) if saves is not None else []
        if flight is not None and flight.loop is asyncio.get_running_loop():
            waits += flight.waits()  # a round queued behind one on the wire is a save already asked for
        if waits:
            # The parent's save is still in flight (a voice turn's shielded save racing the next turn): the
            # platform could answer 404, or an older snapshot. Only saves already asked for are awaited, so a
            # parent that keeps saving (background children) does not hold every read for the full bound.
            await asyncio.wait(waits, timeout=cls._save_wait_s)
        recalled = cls._recall(key, read)
        if recalled is not None:
            return recalled
        caps = cls._family_caps(platform_config, run_path)
        with _pooled(), _as_run(run_context):
            res = await _request(
                method="GET",
                path=run_path,
                platform_config=platform_config,
                # The root and the agent spans: what resuming reads, without the LLM and tool spans' bytes. Not
                # for a strict read (get_strict), which needs the tool spans too.
                params={"select": "resume"} if caps.select_resume and not _WHOLE_TRACE.get() else None,
            )
        res.raise_for_status()
        caps.learn(getattr(res, "headers", None))
        res_json = res.json()
        trace = res_json.get("trace")
        if not trace:
            return None
        # `parent_id` is the parent's row id; `parent_idempotency_key` (newer hosts) is the run id this SDK
        # chained with, which its caches and in-flight saves are keyed by. A GET by either works.
        return Trace(trace, parent_id=res_json.get("parent_idempotency_key") or res_json.get("parent_id"))

    @classmethod
    @override
    async def _store(cls, run_context: RunContext) -> None:
        """See base class. Single-flight per run: a save that arrives while one is on the wire joins the
        next round, which goes out once, from the latest state, when that one is back (or has stalled
        for ``_stall_s``). The caller waits for the round carrying its state; cancelling it does not
        cancel the save."""
        _, _, key = cls._target(run_context)
        loop = asyncio.get_running_loop()
        cls._arm_keepalive(key, run_context, loop)
        flights = PlatformTracingProvider._flights
        flight = flights.get(key)
        if flight is None or flight.loop is not loop:
            flight = flights[key] = _Flight(key, loop)
        flight.context = run_context
        flight.provider = cls
        unsaved = PlatformTracingProvider._unsaved
        unsaved[key] = run_context
        unsaved.move_to_end(key)
        while len(unsaved) > _UNSAVED_MAX:
            _, dropped = unsaved.popitem(last=False)
            # A shutdown flush can no longer send or report it.
            logger.error("platform_trace_unsaved_evicted", run_id=dropped.id, max_runs=_UNSAVED_MAX)
        if not PlatformTracingProvider._exit_hook:
            # Load the executor before shutdown, even if the first sender is cancelled before it starts.
            from ....platform.utils import _sync_helper_loop

            PlatformTracingProvider._exit_hook = True
            atexit.register(_flush_at_exit, _sync_helper_loop)
        writer = loop.create_future()
        joined = flight.next
        if joined is None or not joined.active():
            flight.latest = flight.next = joined = _Round(loop, writer)
            joined.task = loop.create_task(cls._send(flight, joined))
            joined.task.add_done_callback(functools.partial(_send_done, flight, joined))
        else:
            joined.writers.append(writer)
            if flight.arrival is not None and not flight.arrival.done():
                flight.arrival.set_result(None)
        try:
            await writer
        except asyncio.CancelledError:
            joined.writers.remove(writer)
            raise

    @classmethod
    def _keepalive_interval(cls) -> float:
        if cls.keepalive_s is not None:
            return cls.keepalive_s
        return _env_seconds("TIMBAL_TRACE_KEEPALIVE_SECS", 300.0)

    @classmethod
    def _arm_keepalive(cls, key: str, run_context: RunContext, loop: asyncio.AbstractEventLoop) -> None:
        """(Re)start the run's keep-alive timer from this save; an ended run, or one hung too long, drops it."""
        keepalives = PlatformTracingProvider._keepalives
        entry = keepalives.pop(key, None)
        if entry is not None:
            entry.cancel()
        interval = cls._keepalive_interval()
        if not interval or _ended(run_context) or PlatformTracingProvider._closing:
            return
        now = loop.time()
        progress = now
        if _KEEPALIVE.get() and entry is not None:
            progress = entry.progress
            if now - progress >= _env_seconds("TIMBAL_TRACE_KEEPALIVE_MAX_SECS", 4 * 3600.0):
                logger.warning("platform_trace_keepalive_stopped", run_id=run_context.id, idle_s=round(now - progress))
                return
        entry = keepalives[key] = _KeepAlive(run_context, cls, loop, progress)
        entry.handle = loop.call_later(interval, PlatformTracingProvider._keep_alive, key)
        while len(keepalives) > _KEEPALIVES_MAX:
            _, dropped = keepalives.popitem(last=False)
            dropped.cancel()

    @staticmethod
    def _keep_alive(key: str) -> None:
        entry = PlatformTracingProvider._keepalives.get(key)
        if entry is None or PlatformTracingProvider._closing or entry.loop.is_closed():
            return
        entry.handle = None
        if _ended(entry.context):
            PlatformTracingProvider._keepalives.pop(key, None)  # its end is being saved, or was
            return
        context = contextvars.copy_context()
        context.run(_KEEPALIVE.set, True)
        task = entry.loop.create_task(entry.provider._store(entry.context), context=context)
        task.add_done_callback(_keepalive_done)

    @classmethod
    def _send_in(cls, flight: _Flight, now: float) -> float:
        """Seconds until the next round may go out (0: now; inf: only once something changes)."""
        # A second PATCH only for the run's end, and only past a stalled one: mid-run rounds are superseded
        # anyway, and more overlap when the platform is slow would feed the slowness.
        if len(flight.on_wire) >= _MAX_ON_WIRE or not flight.terminal():
            return math.inf
        if PlatformTracingProvider._closing:
            return 0.0
        return max(0.0, min(flight.on_wire.values()) + cls._stall_s - now)

    @classmethod
    async def _send(cls, flight: _Flight, joined: _Round) -> None:
        """One task per round. Only overlapping saves need a wait for a free slot or a stalled PATCH."""
        loop = flight.loop
        task = asyncio.current_task()
        assert task is not None
        while flight.on_wire:
            wait = cls._send_in(flight, loop.time())
            if wait == 0:
                break
            flight.arrival = loop.create_future()
            await asyncio.wait(
                {*flight.on_wire, flight.arrival},
                timeout=None if math.isinf(wait) else wait,
                return_when=asyncio.FIRST_COMPLETED,
            )
            flight.arrival = None
        flight.next = None
        flight.sent.append(joined)
        flight.on_wire[task] = loop.time()
        await cls._save(flight.context)
        if not flight.retire(joined, task):
            return
        if flight.latest is joined:
            PlatformTracingProvider._unsaved.pop(flight.key, None)
        # This PATCH also carried the state of any earlier, stalled round.
        while flight.sent:
            saved = flight.sent.pop(0)
            saved.finish()
            if saved is joined:
                break

    @classmethod
    def _schedule_retry(cls, flight: _Flight) -> None:
        """Keep resending an ended run whose save failed on a transient error, in the background, until one
        lands, a shutdown flush takes over, or ``_retry_window_s`` runs out. ``_request``'s own retries span
        under a second: a platform restart outlasts them, and the run would stay ``running`` until this
        process exits."""
        retries = PlatformTracingProvider._retries
        task = retries.get(flight.key)
        if (task is not None and not task.done()) or PlatformTracingProvider._closing or flight.loop.is_closed():
            return
        retries[flight.key] = flight.loop.create_task(cls._retry(flight.key))

    @classmethod
    async def _retry(cls, key: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + cls._retry_window_s
        delays = cls._retry_delays_s
        try:
            for attempt in itertools.count():
                delay = delays[min(attempt, len(delays) - 1)]
                if loop.time() + delay > deadline:
                    break
                await asyncio.sleep(delay)
                context = PlatformTracingProvider._unsaved.get(key)
                if context is None or PlatformTracingProvider._closing:
                    return  # landed with another save, or a shutdown flush is sending it
                if uploads.tracked(context):
                    continue  # buffered uploads hold the run and retry it themselves; check again later
                try:
                    await cls._store(context)
                    logger.info("platform_trace_retry_landed", run_id=context.id, attempts=attempt + 1)
                    return
                except Exception as e:
                    if not _transient(e):
                        logger.error("platform_trace_retry_rejected", run_id=context.id, error=str(e))
                        return
                    logger.warning("platform_trace_retry_failed", run_id=context.id, attempt=attempt + 1, error=str(e))
            context = PlatformTracingProvider._unsaved.get(key)
            if context is not None and uploads.tracked(context):
                # Every turn was skipped for buffered uploads: they own the run, nothing was given up.
                logger.info("platform_trace_retry_handed_to_uploads", run_id=context.id)
            elif context is not None:
                logger.error("platform_trace_retry_exhausted", run_id=context.id, window_s=cls._retry_window_s)
        finally:
            if PlatformTracingProvider._retries.get(key) is asyncio.current_task():
                del PlatformTracingProvider._retries[key]

    @classmethod
    async def flush(cls, timeout: float | None = None) -> list[str]:
        """Send every save this process still owes the platform, and wait for them (process shutdown).

        Runs' ends go first and no longer wait out a stalled PATCH; runs whose last save failed, or died
        with an earlier event loop, are sent again from their latest state. Bounded by ``timeout``
        (default ``TIMBAL_TRACE_FLUSH_TIMEOUT_SECS``, 5 s: inside a pod's grace period). Returns, and
        logs, the run ids whose saves did not land.
        """
        if timeout is None:
            timeout = _flush_timeout()
        loop = asyncio.get_running_loop()
        PlatformTracingProvider._closing = True
        keepalives = PlatformTracingProvider._keepalives
        for key in [key for key, entry in keepalives.items() if entry.loop is loop or entry.loop.is_closed()]:
            keepalives.pop(key).cancel()
        try:
            for task in list(PlatformTracingProvider._retries.values()):
                if task.get_loop() is loop:
                    task.cancel()  # the flush sends their runs now, within its bound
            flights = PlatformTracingProvider._flights
            for flight in flights.values():
                if flight.loop is loop and flight.arrival is not None and not flight.arrival.done():
                    flight.arrival.set_result(None)  # re-evaluate with _closing set
            # A cancelled or failed round can leave an older PATCH running without the latest state.
            orphans = [
                context
                for key, context in PlatformTracingProvider._unsaved.items()
                if (flight := flights.get(key)) is None or flight.loop is not loop or not flight.latest.active()
            ]
            orphans.sort(key=lambda context: not _ended(context))
            resends = [loop.create_task(_owner(context, cls)._store(context)) for context in orphans]
            for task in resends:
                task.add_done_callback(_retrieve)
            waits = [*resends, *(r for f in flights.values() if f.loop is loop for r in f.waits())]
            if waits:
                await asyncio.wait(waits, timeout=timeout)
            left = [context.id for context in PlatformTracingProvider._unsaved.values()]
            if left:
                logger.error("platform_trace_flush_incomplete", run_ids=left, timeout_s=timeout)
            return left
        finally:
            PlatformTracingProvider._closing = False
            await _close_pool()

    @staticmethod
    def _own(key: str) -> deque[int]:
        owned = PlatformTracingProvider._own_snapshots
        snapshots = owned.get(key)
        if snapshots is None:
            snapshots = owned[key] = deque(maxlen=64)
            while len(owned) > _DELTA_RUNS_MAX:
                owned.popitem(last=False)
        else:
            owned.move_to_end(key)
        return snapshots

    @classmethod
    def _patch_timeout(cls):
        """The client's timeouts, with the read bounded when it is not: no save may stay on the wire
        forever now that callers do not cancel it. ``TIMBAL_HTTP_READ_TIMEOUT`` still wins."""
        import httpx

        from ....platform.utils import _default_timeout

        timeout = _default_timeout()
        if timeout.read is not None or os.environ.get("TIMBAL_HTTP_READ_TIMEOUT"):
            return timeout
        return httpx.Timeout(
            connect=timeout.connect, read=cls._patch_read_timeout_s, write=timeout.write, pool=timeout.pool
        )

    @classmethod
    def _target(cls, run_context: RunContext):
        """The config, the run path and the per-run key of the run ``run_context`` saves."""
        platform_config = cls._resolve_config(run_context)
        run_path = cls._run_path(platform_config, run_context.id)
        return platform_config, run_path, cls._recent_key(platform_config, run_path)

    @classmethod
    async def _save(
        cls, run_context: RunContext, *, plain: bool = False, resend: bool = True, allow_zstd: bool = True
    ) -> None:
        """One PATCH. ``plain``: whole and uncompressed whatever the host advertised. ``resend``: send it
        again, numbered above, if the platform kept a newer snapshot this process did not write."""
        from ....errors import PlatformError
        from ....platform.utils import _request

        platform_config, run_path, key = cls._target(run_context)
        # A run stored somewhere other than an app's runs (a subclass's _run_path) may have no subject.
        rev = platform_config.subject.rev if platform_config.subject is not None else None
        caps = cls._family_caps(platform_config, run_path)
        # A run the platform refused as too large goes whole with long strings cut, so its end still lands.
        shrink = key in PlatformTracingProvider._oversized
        delta = not plain and not shrink and cls._sending_deltas(caps)
        # Taken with no await before model_dump(), so numbers follow snapshot order.
        snapshot = _next_snapshot()
        # Serialized before the await: model_dump() shares the agent's live memory list, which keeps growing
        # while the PATCH is in flight. Same encoding httpx applies to json=.
        root_stored = False
        cache_body = None
        if delta:
            body, cache_body, sent, root_stored = cls._delta_body(run_context, rev, key, snapshot)
        else:
            trace = run_context._trace.model_dump()
            payload = {"parent_id": run_context.parent_id, "trace": _shrink(trace) if shrink else trace}
            if rev is not None:
                payload["rev"] = rev
            body = _encode(payload)
            sent = {}
        saves = PlatformTracingProvider._saving.setdefault(key, _Saves())
        saves.pending[snapshot] = asyncio.get_running_loop().create_future()
        cls._own(key).append(snapshot)
        headers = {
            "Prefer": "return=minimal",  # RFC 7240
            "Content-Type": DELTA_MEDIA_TYPE if delta else "application/json",
            # Lets the platform drop a save that lands after a newer one (it acks it): saves overlap
            # across processes, retries and stalls.
            "X-Timbal-Snapshot": str(snapshot),
        }
        encoding = None if plain else cls._encoding(caps, allow_zstd)
        if encoding:
            headers["Content-Encoding"] = encoding
        body_size = len(body)
        try:
            if encoding:
                # Release both plain buffers before waiting for the platform. A delta needs
                # its own complete snapshot for the next turn, including previously sent spans.
                body = await _compress(body, encoding)
                if cache_body is not None:
                    try:
                        cache_body = await _compress(cache_body, encoding)
                    except Exception:
                        # A local cache failure must never prevent the durable PATCH.
                        cache_body = None
                        logger.warning("platform_trace_cache_compression_failed", run_id=run_context.id)
            with _pooled(), _as_run(run_context):
                res = await _request(
                    method="PATCH",
                    path=run_path,
                    platform_config=platform_config,
                    headers=headers,
                    content=body,
                    timeout=cls._patch_timeout(),
                )
            res.raise_for_status()
        except PlatformError as e:
            cls._remember(key, snapshot, None)
            if getattr(e, "status_code", None) == 413 and not shrink:
                # Over the platform's size limit: every later save of the run would carry the same span and be
                # refused too, so the run would never store its end. From now on it goes whole and cut down.
                oversized = PlatformTracingProvider._oversized
                oversized[key] = None
                while len(oversized) > _DELTA_RUNS_MAX:
                    oversized.popitem(last=False)
                logger.warning("platform_trace_too_large", run_id=run_context.id, bytes=body_size)
                await cls._save(run_context, plain=plain, resend=resend, allow_zstd=allow_zstd)
                return
            if not (delta or encoding) or getattr(e, "status_code", None) not in (400, 415, 422):
                raise
            if encoding == "zstd":
                # Only remember a refusal if the same save succeeded without Zstandard.
                await cls._save(run_context, resend=resend, allow_zstd=False)
                caps.zstd_rejected = True
                return
            # Today's server answers a gzip body with 400 (its JSON extractor cannot parse it), a server
            # with the layer with 415. The same save whole and uncompressed tells a rejected format from
            # a bad save: only when that one lands is the format off for this endpoint, starting now.
            await cls._save(run_context, plain=True, resend=resend)
            caps.delta_rejected = caps.delta_rejected or delta
            caps.gzip_rejected = caps.gzip_rejected or encoding == "gzip"
            logger.warning(
                "platform_trace_format_rejected",
                host=platform_config.host,
                status=e.status_code,
                deltas=delta,
                gzip=encoding == "gzip",
                **cls._family_log(run_path),
            )
            return
        except BaseException:
            # The write may have landed anyway (timeout after commit): never keep serving the older snapshot.
            cls._remember(key, snapshot, None)
            raise
        caps.learn(getattr(res, "headers", None))  # also lifts the counter above the stored snapshot
        found = _header_items(getattr(res, "headers", None))
        stored = found.get(SNAPSHOT_HEADER, "").strip()
        if delta and not stored.isdigit():
            # A server that takes deltas orders saves by snapshot and echoes it. Without the echo the body was
            # not understood: today's API reads a delta as a PATCH with no `trace` and answers 204, so the
            # spans did not land. Same handling as a rejected format.
            cls._remember(key, snapshot, None)
            await cls._save(run_context, plain=True, resend=resend)
            caps.delta_rejected = True
            logger.warning(
                "platform_trace_delta_unconfirmed",
                host=platform_config.host,
                **cls._family_log(run_path),
            )
            return
        if (
            found.get(APPLIED_HEADER, "").strip().lower() == "false"
            and stored.isdigit()
            and int(stored) > snapshot
            and int(stored) not in cls._own(key)
        ):
            # Another process wrote this run with a clock ahead of ours (a takeover that read nothing
            # first): this save was dropped as stale. Within this process the newer write was ours.
            cls._remember(key, snapshot, None)
            if not resend:
                # Still behind after numbering above it: another process is writing this run right now.
                logger.warning("platform_trace_save_superseded", run_id=run_context.id, stored=int(stored))
                return
            logger.info("platform_trace_save_stale", run_id=run_context.id, sent=snapshot, stored=int(stored))
            await cls._save(run_context, plain=plain, resend=False, allow_zstd=allow_zstd)
            return
        if sent:
            cls._delta_run(key).acked.update(sent)
        if root_stored:
            cls._delta_run(key).root_stored = True
        elif not delta and key in PlatformTracingProvider._delta_runs:
            # A whole trace replaces the platform's span rows: what they acknowledged is gone.
            PlatformTracingProvider._delta_runs[key].acked.clear()
        cls._remember(key, snapshot, cache_body if delta else body, encoding)

    @classmethod
    def _delta_body(
        cls, run_context: RunContext, rev: str | None, key: str, snapshot: int
    ) -> tuple[bytes, bytes | None, dict, bool]:
        """A delta save: the spans the platform has not acknowledged, and the whole trace once the root ended.

        While the run goes, finished spans only (they no longer change) and a root header; the root's
        end sends the full root and every span whose content changed since it was acknowledged (a
        background child's late output). Until the platform has acknowledged a full root carrying
        ``memory``, the running root goes whole instead of as a header: a process that dies mid-turn
        then still leaves the turn's input, history and session data stored (one copy per run; a root
        with no memory, like a workflow's, stays small). Returns the body, the full-trace body to
        cache (only once the root ended: that is what the next turn reads back), the fingerprints
        sent, and whether this body stores the root whole with its memory.
        """
        run = cls._delta_run(key)
        spans = run_context._trace.as_records()
        root = next((span for span in spans if span.parent_call_id is None), None)
        ended = root is not None and root.t1 is not None
        out: list[dict] = []
        sent: dict[str, str] = {}
        full: list[dict] = []
        # The root header carries no seq: the platform puts the root at 0, so no other span may take 0, even
        # when a child precedes the root in the trace or the root is not there yet.
        if root is not None:
            run.seq.setdefault(root.call_id, 0)
        for span in spans:
            if span is root:
                continue
            run.seq.setdefault(span.call_id, len(run.seq) + (root is None or root.call_id not in run.seq))
            if not ended and (span.t1 is None or span.call_id in run.acked):
                continue
            dumped = span.model_dump()
            fingerprint = hashlib.blake2b(_encode(dumped), digest_size=16).hexdigest()
            if ended:
                full.append(dumped)
                if run.acked.get(span.call_id) == fingerprint:
                    continue
            out.append({"seq": run.seq[span.call_id], "span": dumped})
            if span.t1 is not None:
                sent[span.call_id] = fingerprint
        root_stored = False
        if root is None:
            root_part = None
        elif ended or not run.root_stored:
            root_part = root.model_dump()
            root_stored = not ended and root_part.get("memory") is not None
        else:
            root_part = {"call_id": root.call_id, "path": root.path, "parent_call_id": None, "t0": root.t0}
        payload = {
            "parent_id": run_context.parent_id,
            "snapshot": snapshot,
            "ended": ended,
            "root": root_part,
            "spans": out,
        }
        if rev is not None:
            payload["rev"] = rev
        cache_body = None
        if ended and all(cls._recent_limits()):
            cache_body = _encode({"parent_id": run_context.parent_id, "trace": [root_part, *full]})
        return _encode(payload), cache_body, sent, root_stored


# Longest strings kept in a trace the platform refused as too large, tried in order until it fits under
# the target (the platform's limit is 50 MB decompressed).
_SHRINK_CAPS = (64 * 1024, 4 * 1024, 512)
_SHRINK_TARGET_BYTES = 40 * 1024 * 1024


def _shrink(trace: list) -> list:
    """A copy of ``trace`` with long strings cut until it fits, the root marked ``metadata.trace_truncated``.

    Walks the whole structure, so it is also the copy taken before the PATCH awaits (``model_dump`` shares
    the agent's live memory). What the platform then stores is what a later read gets back.
    """
    for cap in _SHRINK_CAPS:
        cut = 0

        def walk(value, cap=cap):
            nonlocal cut
            if isinstance(value, str):
                if len(value) <= cap:
                    return value
                cut += 1
                return (
                    f"{value[:cap]}… [{len(value) - cap} characters cut: the trace was over the platform's size limit]"
                )
            if isinstance(value, dict):
                return {k: walk(v) for k, v in value.items()}
            if isinstance(value, list):
                return [walk(v) for v in value]
            return value

        shrunk = walk(trace)
        if len(_encode(shrunk)) <= _SHRINK_TARGET_BYTES:
            break
    for original, stored in zip(trace, shrunk, strict=True):
        if not isinstance(stored, dict) or stored.get("parent_call_id") is not None:
            continue
        metadata = {**(stored.get("metadata") or {}), "trace_truncated": {"max_chars": cap, "strings_cut": cut}}
        # Redaction may already have changed the call before the platform rejected the trace.
        if "memory" in stored:
            changed = _inputs_changed(original["memory"], stored["memory"])
            metadata["resume_input_changed"] = bool(metadata.get("resume_input_changed") or changed)
        stored["metadata"] = metadata
        break
    return shrunk


# The default run path (an app's runs): a provider whose ``_run_path`` is this one shares what a host
# advertised by host alone (``_family``).
_DEFAULT_RUN_PATH = PlatformTracingProvider._run_path.__func__


def _new_locks_after_fork() -> None:
    """In a forked child: a lock another thread of the parent held is copied held, with no thread left to let
    it go, and the child's first save or read would wait for it for good."""
    global _CAPS_LOCK, _snapshot_lock
    _CAPS_LOCK = threading.Lock()
    _snapshot_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_locks_after_fork)


def _encode(payload) -> bytes:
    from ....utils.serialization import compact_json_bytes

    # Model spans include a few floats for timeouts and timing measurements.
    encoded = compact_json_bytes(payload, max_floats=32)
    if encoded is not None:
        return encoded
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


_GET = PlatformTracingProvider.get.__func__


class _ParentRead:
    """One startup read, shared by session inspection and the next history lookup."""

    __slots__ = ("context", "parent_id", "provider", "snapshot")

    def __init__(self, context: RunContext):
        self.context: RunContext | None = context
        self.provider = context._tracing_provider
        self.parent_id = context.parent_id
        self.snapshot: tuple[_RecentEntry, Trace] | None = None

    @staticmethod
    def supported(provider: type[TracingProvider]) -> bool:
        # Overridden readers must still receive the real RunContext on both reads.
        return getattr(provider.get, "__func__", None) is _GET

    def matches(self, context: RunContext) -> bool:
        return (
            self.snapshot is not None
            and self.context is context
            and self.provider is context._tracing_provider
            and self.parent_id == context.parent_id
            and self.supported(self.provider)
        )

    def expire(self) -> None:
        self.snapshot = None
        self.context = None
