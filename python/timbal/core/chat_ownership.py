"""Exclusive ownership of durable chat sessions.

The process claim covers both startup and shutdown, including a failed restore. Servers in
different processes instead coordinate through the store's lease. Its deadline starts when
the request leaves the loop, so a slow load consumes part of the renewal period.
"""

import asyncio
import concurrent.futures
import contextlib
import os
import threading
import time
import weakref
from collections.abc import Collection
from typing import TYPE_CHECKING, Any

import structlog

from ..state.chat_store import ChatSessionStore, SessionLeased, process_owner

if TYPE_CHECKING:
    from .chat_session import ChatSession

logger = structlog.get_logger("timbal.core.chat_session")

# How much of a lease before its end a session that could not renew it stops. Stopping takes a moment (the
# turn is cancelled, not cut off), and the store's clock is not this process's.
_LEASE_MARGIN = 0.1

# The durable sessions this process serves, by their store and id (served_key): servers in one process share its
# lease owner (process_owner()), so the store's lease, which a restore takes as "the same owner", cannot keep a
# second copy from being restored here while another server serves the session (its startup, its sweep, a request
# to it). Every restore (from_store) claims the key here first, and so does a session's first save, under a lock
# (servers may run on loops in several threads): one claim at a time. A restore holds _Restoring until it is done;
# a session created here waits for that before it writes its row (the restore finds none and lets go; or it finds
# another's row, and the creator, whose id is then in use, is lost without writing). A copy counts until it is done
# closing, lost or not: one still closing may still run its turn and hold the session's task store, as _session()
# and _watch_inbox wait for within one server; and while the loop that runs it has not closed.
# The lock is re-entrant: the garbage collector can finalize an abandoned close() (its loop closed under it) on any
# thread that allocates, one holding the lock included, and that close's finally takes it (_forget_served).
_SERVED: dict[tuple[Any, str], Any] = {}
_SERVED_LOCK = threading.RLock()
# How often a session waiting to claim its id looks at a restore's claim again (one whose loop closed under it).
_CLAIM_RECHECK_S = 1.0


class _Restoring:
    """A restore's claim, on the loop it runs on. ``done`` is resolved when the restore has registered its copy or
    let go (a creator waiting for the key may be on another loop and thread). A claim whose loop has closed before
    either (its task destroyed pending, its ``finally`` never run) holds nothing."""

    __slots__ = ("done", "loop")

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.done: concurrent.futures.Future = concurrent.futures.Future()
        self.loop = weakref.ref(loop)  # (not kept alive by a claim left behind)

    def settle(self) -> None:
        with contextlib.suppress(concurrent.futures.InvalidStateError):
            self.done.set_result(None)


class _Served:
    """A copy serving the key, and the loop it was registered on (where its first save or its restore ran)."""

    __slots__ = ("loop", "ref")

    def __init__(self, session: "ChatSession", loop: asyncio.AbstractEventLoop) -> None:
        self.ref = weakref.ref(session)
        self.loop = weakref.ref(loop)  # (not kept alive by the entry of a session never closed)


def _closed(loop: asyncio.AbstractEventLoop | None) -> bool:
    return loop is None or loop.is_closed()


def _new_served_lock() -> None:
    global _SERVED_LOCK
    _SERVED.clear()  # (a forked child serves none of its parent's sessions)
    _SERVED_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_served_lock)


async def store_identity(store: ChatSessionStore) -> Any:
    """What the registry keys a store by: what its ``_served_identity()`` says, else the object itself. For a
    SQLite store the file SQLite opened (every spelling of one path, a ``file:`` URI too, and both a NORMAL and a
    FULL store on it, are one; the file is made if absent), opened and stat-ed on the file's own thread, once per
    lookup (the lookup of that thread, which every store call makes, still resolves the path on the loop). A store
    whose objects share their data (one per server over one backend) says so with a ``_served_identity()`` of its
    own: two objects are two stores otherwise."""
    identity = getattr(store, "_served_identity", None)
    if identity is None:
        return ("store", id(store))
    return await identity()


async def served_key(store: ChatSessionStore, session_id: str) -> tuple[Any, str]:
    return await store_identity(store), session_id


def _serving(entry: Any) -> bool:
    if isinstance(entry, _Restoring):
        return not _closed(entry.loop())
    session = entry.ref() if isinstance(entry, _Served) else None
    if session is None or session._close_done.is_set():
        return False
    # Judged by the loop that runs it: its lease task's, its worker's, its saver's (one made on a loop that has
    # closed since may run on another), else the one it was registered on. One whose loops have all closed (a
    # script's earlier asyncio.run, never closed) can run nothing any more.
    loops = [
        task.get_loop()
        for task in (session._lease_task, session._worker, session._saver)
        if task is not None and not task.done()
    ]
    return any(not _closed(loop) for loop in loops or [entry.loop()])


def claim_restore(key: tuple[Any, str]) -> _Restoring:
    """Hold ``key`` for a restore, or raise :class:`SessionLeased` while another copy here serves it (or is being
    restored): what the lease says of another process."""
    with _SERVED_LOCK:
        if _serving(_SERVED.get(key)):
            raise SessionLeased(f"session {key[1]} is served by another server of this process")
        claim = _SERVED[key] = _Restoring(asyncio.get_running_loop())
        return claim


async def claim_new(key: tuple[Any, str], session: "ChatSession") -> bool:
    """Hold ``key`` for ``session``, made here, before its first row is written: after a restore that holds it is
    done (which waits for nothing of this session), or False while another copy here serves it (the id is in use:
    the session writes nothing)."""
    loop = asyncio.get_running_loop()
    hooked: concurrent.futures.Future | None = None
    woken = asyncio.Event()

    def wake(_done: concurrent.futures.Future) -> None:
        with contextlib.suppress(RuntimeError):  # (this loop closed meanwhile: nobody to wake)
            loop.call_soon_threadsafe(woken.set)

    while True:
        # A wake means "look again", whichever claim it came from: cleared before every look, so one that comes late
        # (a claim let go of after another took the key) is never left set, which made each wait return at once.
        woken.clear()
        with _SERVED_LOCK:
            entry = _SERVED.get(key)
            if not _serving(entry) or (isinstance(entry, _Served) and entry.ref() is session):
                _SERVED[key] = _Served(session, loop)
                session._served_key = key
                return True
            if not isinstance(entry, _Restoring):
                return False
            restoring = entry.done
        # Woken on this loop when the restore is done (it may be on another loop and thread), and looked at again
        # now and then: a restore whose loop closes under it resolves nothing. One wake per claim waited for.
        if restoring is not hooked:
            hooked = restoring
            restoring.add_done_callback(wake)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(woken.wait(), _CLAIM_RECHECK_S)


def note_served(key: tuple[Any, str], session: "ChatSession", claim: _Restoring) -> None:
    """The restore that holds ``key`` with ``claim`` serves it from now on, as ``session``."""
    with _SERVED_LOCK:
        if _SERVED.get(key) is claim:  # (claims are exclusive: always)
            _SERVED[key] = _Served(session, asyncio.get_running_loop())
            session._served_key = key
    claim.settle()


async def served_here(store: ChatSessionStore, session_id: str) -> bool:
    """Whether a copy of the session is served in this process (by any server of it), or being restored here."""
    return bool(await served_here_among(store, [session_id]))


async def served_here_among(store: ChatSessionStore, session_ids: Collection[str]) -> set[str]:
    """Those of ``session_ids`` a copy in this process serves, or is restoring: the store found once for all."""
    identity = await store_identity(store)
    with _SERVED_LOCK:
        return {session_id for session_id in session_ids if _serving(_SERVED.get((identity, session_id)))}


def _release_claim(key: tuple[Any, str], claim: _Restoring) -> None:
    """A restore that held ``key`` with ``claim`` failed: let go of it."""
    with _SERVED_LOCK:
        if _SERVED.get(key) is claim:
            del _SERVED[key]
    claim.settle()


def _forget_served(key: tuple[Any, str], session: "ChatSession") -> None:
    """``session`` no longer serves ``key`` (it is done closing). Only its own entry: a restore elsewhere may have
    claimed the key the moment the close was done."""
    with _SERVED_LOCK:
        entry = _SERVED.get(key)
        if isinstance(entry, _Served) and entry.ref() is session:
            del _SERVED[key]


def _abandon(call: asyncio.Future) -> None:
    """Stop waiting for ``call``: cancelled, and whatever it ends with is taken (never logged as unretrieved)."""
    call.cancel()
    call.add_done_callback(lambda done: done.cancelled() or done.exception())


async def _within(call: Any, timeout: float) -> asyncio.Future | None:
    """Return a finished attempt, or stop waiting even if the store ignores cancellation.

    The caller reads the result so it can distinguish a cancelled operation from cancellation
    of the owning task. The latter must always propagate.
    """
    attempt = asyncio.ensure_future(call)
    try:
        done, _ = await asyncio.wait({attempt}, timeout=max(timeout, 0.0))
    except BaseException:
        _abandon(attempt)
        raise
    if done:
        return attempt
    _abandon(attempt)
    return None


async def release_failed_restore(
    store: ChatSessionStore, key: tuple[Any, str], claim: _Restoring, started: float
) -> None:
    """Release the store lease before the process claim, even when shutdown interrupts cleanup."""
    try:
        with contextlib.suppress(Exception):
            left = started + store.lease_ttl_s - time.monotonic()
            attempt = await _within(store.release_lease(key[1], process_owner()), left)
            if attempt is not None:
                attempt.result()
    finally:
        _release_claim(key, claim)


async def keep_lease(session: "ChatSession") -> None:
    """Renew every third of the lease. Stop before expiry even when the store is unresponsive."""
    store = session._session_store
    assert store is not None
    owner = process_owner()
    assert session._lease_from is not None
    due = session._lease_from + store.lease_ttl_s / 3
    error = "no renewal was tried"
    while not session.closed and not session._lost:
        ttl = store.lease_ttl_s
        ends = session._lease_from + ttl * (1 - _LEASE_MARGIN)
        now = time.monotonic()
        if now < min(due, ends):
            await asyncio.sleep(min(due, ends) - now)
            if session.closed or session._lost:
                return
            now = time.monotonic()  # (a timer may fire a clock tick early: what it waited for has come)
        if due >= ends or now >= ends:
            # It has (as good as) run out, and another process may hold the session without this one
            # being able to tell. Going on would be two owners acting.
            session._lose(
                f"the {ttl:g} s lease ran out, {now - session._lease_from:.3g} s after its last renewal: {error}"
            )
            return
        waited = max(min(ttl / 3, ends - now), 0.0)
        attempt = await _within(store.acquire_lease(session.id, owner), waited)
        if attempt is None:
            error = f"no answer in {waited:.3g} s"
        else:
            try:
                attempt.result()
            except SessionLeased as e:
                session._lose(str(e))
                return
            except asyncio.CancelledError:
                error = "cancelled by the store"
            except Exception as e:
                error = str(e) or type(e).__name__
            else:
                # An earlier failure is no longer why the lease may run out (a stalled loop would be).
                session._lease_from, due = now, now + ttl / 3
                error = "no renewal was tried"
                continue
        logger.warning("chat_session_lease_renewal_failed", session_id=session.id, error=error)
        # Sooner than the next renewal would be: what is left of the lease is all the time there is.
        due = time.monotonic() + ttl / 10
