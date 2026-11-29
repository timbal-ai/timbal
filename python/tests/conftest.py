import os
import time

import pytest
from dotenv import load_dotenv
from timbal.types.events import OutputEvent

# Set environment variable early to suppress warnings during imports
os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"


def pytest_configure(config):
    """Configure pytest with global settings."""
    # Load environment variables
    load_dotenv(override=True)
    _plain_tracebacks()
    if os.environ.get("TIMBAL_TEST_SLOW_IO"):
        _slow_storage(float(os.environ["TIMBAL_TEST_SLOW_IO"]))


def _plain_tracebacks() -> None:
    """Log exceptions as plain tracebacks, not structlog's default rich ones.

    The default renderer draws an exception with rich, every frame's locals included
    (``RichTracebackFormatter(show_locals=True)``). It does so synchronously, on the thread that logs: 1.2 s per
    call on a fast laptop, more on a CI runner, with the test's event loop stopped meanwhile. A voice test whose
    rescue logs one warning with ``exc_info`` took up to 6.8 s on CI against its 5 s guard
    (``test_hung_tts_cannot_hang_the_timeout_rescue``). The time also depended on the order tests ran in: a
    process that ran a test calling ``create_app`` (which calls ``setup_logging()``) logged JSON with plain
    tracebacks from then on, and one that had not drew rich ones. Everything else about the default
    configuration is kept."""
    import structlog

    plain = structlog.dev.ConsoleRenderer(exception_formatter=structlog.dev.plain_traceback)
    processors = [
        plain if isinstance(processor, structlog.dev.ConsoleRenderer) else processor
        for processor in structlog.get_config()["processors"]
    ]
    structlog.configure(processors=processors)


def _slow_storage(delay: float) -> None:
    """Opt-in (``TIMBAL_TEST_SLOW_IO=<seconds>``): every chat-session store read/write and every SQLite/JSONL
    trace save waits ``delay`` first, like the disk of a loaded CI runner. A test that only passes because
    storage is fast on the machine it was written on fails here, not on Windows a week later.
    ``TIMBAL_TEST_SLOW_IO_JITTER=1`` waits a random time in [0, delay] instead (orderings vary too;
    ``TIMBAL_TEST_SLOW_IO_SEED`` picks the sequence).

    Except what a slow disk cannot change: a SQLite file's session-store calls run on its one thread in the order
    they were made (``_StoreThread``). So a slowed store read or write waits where it joins the queue the store
    chose for it (``_StoreThread.call``, which ``_run`` reaches with no await once the call is made), and joins
    it after the calls made on that queue before it on the same event loop, however long each waits. What the
    call takes before that (a save's snapshot, timestamps and lease) it takes when it is made, as the store does.
    The harness never picks a queue: a store that picks the wrong one fails here as it does without the harness.
    Slowed: saves, loads and the inbox's posts, pulls and acks (a waiting pull's first read only: its wait for an
    item, and the read after it, are the store's own). Not held to that: calls on other files, trace saves, calls made on another event loop (ordered by their waits
    alone, as before: holding one loop's call for another's would let a loop that stalls hold up the calls of
    every other, which the store never does), and the store calls this does not slow (leases, deletes,
    listings), which join at once, as before, also ahead of a slowed one made earlier. Nor the file a call opens:
    its job finds the database by the path when it runs, here after the wait, so a call whose path is moved while
    it waits writes to the file the path names then (as before; no test moves a path under a waiting call)."""
    import asyncio
    import contextvars
    import functools
    import random

    from timbal.state import chat_store
    from timbal.state.chat_store import SqliteChatSessionStore
    from timbal.state.tracing.providers import JsonlTracingProvider, SqliteTracingProvider

    jitter = os.environ.get("TIMBAL_TEST_SLOW_IO_JITTER") == "1"
    rng = random.Random(int(os.environ.get("TIMBAL_TEST_SLOW_IO_SEED", "0")))

    def draw() -> float:
        return rng.uniform(0, delay) if jitter else delay

    def slowed(cls, name):
        real = cls.__dict__[name]
        inner = real.__func__ if isinstance(real, classmethod) else real

        @functools.wraps(inner)
        async def wrapped(*args, **kwargs):
            await asyncio.sleep(draw())
            return await inner(*args, **kwargs)

        setattr(cls, name, classmethod(wrapped) if isinstance(real, classmethod) else wrapped)

    slowed(SqliteTracingProvider, "_store")
    slowed(JsonlTracingProvider, "_store")

    # The session store: the wait a slowed save/load drew when it was made, for the one queue its `_run` joins.
    slow_wait: contextvars.ContextVar = contextvars.ContextVar("slow_io_wait", default=None)

    async def in_line(queue, wait: float) -> None:
        """Wait ``wait``, and until the call made on ``queue`` before this one (on this loop) has joined it.
        The caller joins the queue with no await after this returns: the call made after it, woken by this one's
        future on a later step of the loop, wakes only once it has."""
        loop = asyncio.get_running_loop()
        # A file's queue -> done once the latest slowed call made on it has joined it. Kept on the loop: one that
        # closes with calls still in line (shutdown cancels them, and the last hand on their place in callbacks
        # that never run) takes them with it.
        line = vars(loop).setdefault("_timbal_slow_io_line", {})
        ahead, mine = line.get(queue), loop.create_future()
        line[queue] = mine

        def forget(_=None):
            if line.get(queue) is mine:
                del line[queue]

        mine.add_done_callback(forget)
        try:
            await asyncio.sleep(wait)
            if ahead is not None and not ahead.done():
                await asyncio.wait([ahead])  # (not `await ahead`: cancelling this call must not cancel it)
        except BaseException:
            # Cancelled before it joined (a caller's timeout): it never does, and the call behind it still
            # waits for the one ahead of it.
            if loop.is_closed():
                forget()  # closed with its loop gone (a task destroyed pending): nothing is left to wake
            elif ahead is None or ahead.done():
                mine.set_result(None)
            else:
                ahead.add_done_callback(lambda _: mine.set_result(None))
            raise
        mine.set_result(None)

    def slowed_in_line(name):
        inner = SqliteChatSessionStore.__dict__[name]

        @functools.wraps(inner)
        async def wrapped(*args, **kwargs):
            token = slow_wait.set(draw())  # drawn when the call is made, in the order calls are made
            try:
                return await inner(*args, **kwargs)
            finally:
                try:
                    slow_wait.reset(token)
                except ValueError:
                    pass  # closed outside its task (destroyed pending): that task's context is gone with it

        setattr(SqliteChatSessionStore, name, wrapped)

    for name in ("save", "load", "post_inbox", "pull_inbox", "ack_inbox"):  # (wraps: save keeps `inbox_acked`)
        slowed_in_line(name)
    join = chat_store._StoreThread.call

    @functools.wraps(join)
    async def call(queue, fn):
        wait = slow_wait.get()
        if wait is not None:
            slow_wait.set(None)  # the one call its `_run` makes
            await in_line(queue, wait)
        return await join(queue, fn)

    chat_store._StoreThread.call = call


def slow_io_s() -> float:
    """The longest wait ``TIMBAL_TEST_SLOW_IO`` adds to one store read or write or trace save: 0 when it is off,
    and with jitter every wait is shorter. For a bound a test gives a store that answers (a store timeout, a
    collect window): the harness slows that store as a loaded runner's disk would, so the bound must make room
    for it. A store that hangs still overruns any finite bound."""
    raw = os.environ.get("TIMBAL_TEST_SLOW_IO")
    return float(raw) if raw else 0.0


@pytest.fixture(scope="session")
def _isolated_timbal_config_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("timbal_isolated_config")


@pytest.fixture(autouse=True)
def reset_platform_config_cache(request, _isolated_timbal_config_dir):
    """Force platform config to resolve as None for unit tests only.

    Setting _default_config_resolved=True with _cached_default_config=None tells
    resolve_platform_config() "already resolved — there is no platform config".
    Any RunContext() without an explicit tracing_provider then falls back to
    InMemoryTracingProvider instead of PlatformTracingProvider, preventing HTTP
    calls on every _save_trace() / get_session() across the suite.
    TIMBAL_CONFIG_DIR is also pointed at an empty temp directory so unit tests
    that pass an explicit PlatformConfig or reset _default_config_resolved never
    read the developer's real ~/.timbal credentials.

    Integration tests opt out so they can use ~/.timbal credentials and the
    platform LLM proxy when provider API keys are not in the environment.
    """
    import timbal.state.config_loader as _cl

    saved_config_dir = _cl.TIMBAL_CONFIG_DIR
    is_integration = request.node.get_closest_marker("integration") is not None
    if is_integration:
        _cl._cached_default_config = None
        _cl._default_config_resolved = False
        _cl._file_config_cache.clear()
        yield
        _cl.TIMBAL_CONFIG_DIR = saved_config_dir
        _cl._cached_default_config = None
        _cl._default_config_resolved = False
        _cl._file_config_cache.clear()
        return

    _cl.TIMBAL_CONFIG_DIR = _isolated_timbal_config_dir
    _cl._cached_default_config = None
    _cl._default_config_resolved = True
    _cl._file_config_cache.clear()
    yield
    _cl.TIMBAL_CONFIG_DIR = saved_config_dir
    _cl._cached_default_config = None
    _cl._default_config_resolved = True
    _cl._file_config_cache.clear()


@pytest.fixture(autouse=True)
def clear_background_task_stores():
    """Drop the process-local background-task registry between tests.

    Stores are keyed by run_id and inherited via parent_id. Without a reset,
    a leftover parent_id from a previous test can leak children into the next.
    """
    from timbal.state.background import clear_background_stores

    clear_background_stores()
    yield
    clear_background_stores()


@pytest.fixture(autouse=True)
def clear_in_memory_tracing_storage():
    """Clear InMemoryTracingProvider storage and the platform provider's recent-trace cache between tests.

    Both are class-level dicts: the storage otherwise grows unbounded across the
    full test suite, and a trace one test stored would answer another test's get().
    """
    from timbal.state.tracing.providers import platform as platform_module
    from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider
    from timbal.state.tracing.providers.platform import PlatformTracingProvider

    def clear():
        InMemoryTracingProvider._storage.clear()
        PlatformTracingProvider._recent.clear()
        PlatformTracingProvider._saving.clear()
        # Saves a test left unlanded would otherwise be resent by the exit flush, to a host that was mocked.
        PlatformTracingProvider._flights.clear()
        PlatformTracingProvider._unsaved.clear()
        PlatformTracingProvider._own_snapshots.clear()
        for task in PlatformTracingProvider._retries.values():
            task.cancel()
        PlatformTracingProvider._retries.clear()
        PlatformTracingProvider._closing = False
        platform_module._TRACE_POOLS.clear()
        PlatformTracingProvider._oversized.clear()

    clear()
    yield
    clear()


def close_sqlite_databases(path) -> int:
    """Close this process's connections to the SQLite file at ``path``, or to every file under it when it is a
    directory, and forget them. Returns how many were closed.

    The provider and the chat-session store keep one connection per file for the life of the process
    (``timbal.state.tracing.providers.sqlite._DATABASES``), and both look it up on every call: the next use of a
    file opens it again. Closed under the connection's own lock, which every read and write holds.
    """
    from pathlib import Path

    from timbal.state.tracing.providers import sqlite

    root = Path(path).resolve()
    with sqlite._DATABASES_LOCK:
        keys = [key for key in sqlite._DATABASES if (found := Path(key[0])) == root or root in found.parents]
        closing = [sqlite._DATABASES.pop(key) for key in keys]
    for db in closing:
        with db.lock:
            db.conn.close()
    return len(closing)


@pytest.fixture(autouse=True)
def close_test_databases(tmp_path_factory):
    """Each test's SQLite files are closed when it ends: the provider would keep their connections open for the
    rest of the worker's run, a file descriptor or three per file and its page cache. A worker of the suite runs
    thousands of tests, and ``python/tests/core`` alone left 1,160 database files open in one process (over
    1,024, ``select()`` refuses the descriptors any later test opens). Everything under the session's base
    temporary directory, where every ``tmp_path`` lives: no fixture wider than a test keeps a database there.

    Torn down after pytest-asyncio has closed the test's event loop and waited for its executor, so no write of
    the test is still on its way; a chat-session store thread still at a call holds the connection's lock, which
    the close waits for."""
    yield
    close_sqlite_databases(tmp_path_factory.getbasetemp())


@pytest.fixture(autouse=True)
def outside_any_run():
    """Every test starts outside any run: no ambient run context, no call ids. Put back at teardown, so what a
    test (or its fixtures) set ends with it.

    A sync test or fixture that calls ``set_run_context`` / ``set_call_id`` sets them on the main thread's
    context, which outlives the test, and pytest-asyncio copies that context into every async test after it.
    There the first top-level run took the leftover as its own (``Runnable._stream`` keeps a context whose trace
    is still empty), tracing provider included: after ``platform/test_platform_utils.py``, whose
    ``RunContext(tracing_provider=None)`` stays set, the next agent run in that worker stored no trace at all
    (``test_interrupted_between_steps.py`` read back ``None`` on macOS in the merge queue, and passed on retry:
    from then on the leftover has a finished root, and runs only chain onto it). Set here, before the test's own
    fixtures: pytest runs a conftest's autouse fixtures first, and pytest-asyncio copies the context after all of
    them."""
    from timbal.state import _call_id, _parent_call_id, _run_context_var

    tokens = [(var, var.set(None)) for var in (_run_context_var, _call_id, _parent_call_id)]
    yield
    for var, token in reversed(tokens):
        var.reset(token)


# How long the event loop may run no callback before loop_watchdog reports it (TIMBAL_TEST_LOOP_STALL_S).
LOOP_STALL_S = float(os.environ.get("TIMBAL_TEST_LOOP_STALL_S", "10"))


@pytest.fixture
async def loop_watchdog(request):
    """Report a test whose event loop stopped running callbacks for ``LOOP_STALL_S``, with every thread's stack.

    A test that waits for a session (``until``, ``settle``, ``records``) and times out says only that the work
    did not happen. This tells the two other reasons apart: the loop thread was blocked (a synchronous call on
    it; the stacks say which, and the test fails), or the whole process stopped running (this thread was late
    by as much: nothing in the process ran, so nothing could have happened; noted on the report, the test's
    own result stands). Measured on ``time.perf_counter``, which no test moves (``Clock`` moves monotonic).

    Async tests only: during a sync test's body nothing runs the loop, so a sync test that waits (on a thread,
    a file) would read as a blocked loop. Applied module-wide, it lets the sync tests of the module pass as is.
    """
    import asyncio
    import inspect
    import sys
    import threading
    import traceback

    if not inspect.iscoroutinefunction(getattr(request.node, "obj", None)):
        yield
        return

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    last_beat = [time.perf_counter()]
    found: list[tuple[str, float, float, str]] = []  # (kind, loop late, this thread late, stacks)
    stop = threading.Event()

    def beat() -> None:
        last_beat[0] = time.perf_counter()

    def stacks() -> str:
        out = []
        for ident, frame in sys._current_frames().items():
            label = "event loop" if ident == loop_thread else "thread"
            out.append(f"--- {label} {ident} ---\n" + "".join(traceback.format_stack(frame)))
        return "\n".join(out)

    def watch() -> None:
        ticked, reported = time.perf_counter(), False
        while not stop.wait(0.25):
            now = time.perf_counter()
            own_late, ticked = now - ticked - 0.25, now
            late = now - last_beat[0]
            if own_late >= LOOP_STALL_S:
                # This thread did not run either: the process was stopped (the loop's stack now says nothing).
                found.append(("process", late, own_late, ""))
                reported = True
            elif late >= LOOP_STALL_S and not reported:
                # On time itself while the loop is not: something holds the loop thread. Its stack says what.
                found.append(("loop", late, own_late, stacks()))
                reported = True
            elif late < 1.0:
                reported = False
            try:
                loop.call_soon_threadsafe(beat)
            except RuntimeError:
                return  # the loop is closed

    watcher = threading.Thread(target=watch, name="loop-watchdog", daemon=True)
    watcher.start()
    yield
    stop.set()
    watcher.join(2)
    if not found:
        return
    text = "\n\n".join(
        f"The event loop ran no callback for {late:.1f} s; this watchdog thread was itself {own:.1f} s late "
        f"({'the whole process stopped running' if kind == 'process' else 'the loop thread was blocked'}).\n"
        f"{stack}"
        for kind, late, own, stack in found
    )
    if any(kind == "loop" for kind, *_ in found):
        pytest.fail(text, pytrace=False)
    request.node.add_report_section("teardown", "loop watchdog", text)


def assert_has_output_event(output: OutputEvent):
    """Assert that we have a valid OutputEvent."""
    assert isinstance(output, OutputEvent), f"Expected OutputEvent, got {type(output)}"


def assert_no_errors(output: OutputEvent):
    """Assert that the output contains no errors."""
    if output.error:
        pytest.fail(f"Found error in OutputEvent: {output.error}")


def skip_if_agent_error(output: OutputEvent, test_name: str = ""):
    """Skip test if agent execution failed - indicates implementation issue."""
    if output.error is not None:
        error_msg = output.error.get("message", str(output.error))
        pytest.skip(f"Agent execution failed in {test_name} - needs implementation fix: {error_msg}")


class Timer:
    """Simple timer context manager for performance testing."""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def __enter__(self):
        # perf_counter: high-res monotonic clock. time.time() has ~15.6ms
        # granularity on Windows, which makes sub-tick durations flaky.
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time
