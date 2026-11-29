"""Chat sessions over HTTP (:class:`~timbal.core.chat_session.ChatSession`), and the chat playground.

``GET /chat/`` serves ``chat.html``. Sessions are served by one process at a
time. They are durable when the agent stores its traces in SQLite (the
sessions go in the same file) or ``TIMBAL_CHAT_STORE`` names a store
(``sqlite:///path/to.db``; ``memory`` turns it off): a session this process
does not hold is restored on first use, those with work waiting at startup,
and shutdown keeps them for the next process. Otherwise a request for a
session another worker (or an earlier process) held is a 404.

With several workers on one store, a message, wake or agent message for a
session another worker serves is queued in the store's inbox for that worker
(``202 {"queued": "inbox", "inbox_id"}``) instead of refused with a 409.
"""

import asyncio
import contextlib
import json
import math
import os
import time
from collections.abc import AsyncGenerator, Callable, Collection
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from uuid_extensions import uuid7

from ..core.chat_session import (
    SEND_MODES,
    ChatSession,
    check_agent_message,
    check_wake,
    screen_agent_message,
    screened_marker,
    served_here,
    served_here_among,
)
from ..state.background import BACKGROUND_LOG_GAPPED, MAX_SESSION_EVENT_CHARS
from ..state.chat_store import (
    MAX_INBOX_ITEM_BYTES,
    MAX_INBOX_KEY_CHARS,
    ChatSessionStore,
    InboxFull,
    SessionLeased,
    SessionNotStored,
    SqliteChatSessionStore,
    process_owner,
)
from ..state.chat_store import _encode as _encode_json
from ..utils import json_response_carries

logger = structlog.get_logger("timbal.server.chat")

router = APIRouter(prefix="/chat", tags=["chat"])

_HTML_PATH = Path(__file__).parent / "chat.html"

SESSION_TTL_ENV = "TIMBAL_CHAT_SESSION_TTL_S"
STORE_ENV = "TIMBAL_CHAT_STORE"
STORE_TIMEOUT_ENV = "TIMBAL_CHAT_STORE_TIMEOUT_S"
DEFAULT_STORE_TIMEOUT_S = 10.0
DEFAULT_SESSION_TTL_S = 3600.0
# An SSE comment this often keeps proxies from closing a quiet stream.
KEEPALIVE_S = 15.0
# How long a shutdown waits for a session restore already going before cancelling it.
_SHUTDOWN_RESTORE_S = 5.0
# How long startup waits for the store to list its sessions, and when it looks again after it could not.
_STARTUP_DISCOVERY_S = 5.0
_DISCOVERY_RETRY_S: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0)
# How often sessions skipped at startup (another process still held them) are tried again. None: every
# third of the store's lease, as often as a live holder renews it.
_RESTORE_RETRY_S: float | None = None
# How often every worker looks for its agent's sessions with inbox items waiting (_sweep_inboxes). None: every
# third of the store's lease.
_INBOX_SWEEP_S: float | None = None
# A watch whose restore of its session fails (the run's trace cannot be read) waits twice as long after each failure,
# up to this many times its round: every worker watches such a session, and each try takes and lets go of its lease.
_WATCH_BACKOFF_MAX = 8


def _session_ttl() -> float:
    raw = os.environ.get(SESSION_TTL_ENV)
    try:
        return float(raw) if raw else DEFAULT_SESSION_TTL_S
    except ValueError:
        return DEFAULT_SESSION_TTL_S


def _store_timeout() -> float | None:
    """How long a chat route waits for the session store (``TIMBAL_CHAT_STORE_TIMEOUT_S``, default 10 s; 0 or
    less: no limit). A store that fails is told at once; one that hangs (a stalled network mount) says
    nothing, and without a limit the request, and every later one for that session, would wait with it."""
    raw = os.environ.get(STORE_TIMEOUT_ENV)
    try:
        timeout = float(raw) if raw else DEFAULT_STORE_TIMEOUT_S
    except ValueError:
        timeout = DEFAULT_STORE_TIMEOUT_S
    return timeout if math.isfinite(timeout) and timeout > 0 else None


def _within(timeout: float | None) -> str:
    """The routes' store bound in a message: none (``TIMBAL_CHAT_STORE_TIMEOUT_S`` 0) when the store's own call timed
    out."""
    return f"within {timeout:g} s" if timeout is not None else "in time (the store's own call timed out)"


def _sessions(request: Request) -> dict[str, ChatSession]:
    sessions = getattr(request.app.state, "chat_sessions", None)
    if sessions is None:
        sessions = request.app.state.chat_sessions = {}
    return sessions


def session_store_for(agent: Any) -> ChatSessionStore | None:
    """Where this server keeps its sessions: ``TIMBAL_CHAT_STORE``, else next to the agent's SQLite traces."""
    from ..state.tracing.providers import SqliteTracingProvider

    raw = (os.environ.get(STORE_ENV) or "").strip()
    if raw.lower() in ("memory", "none", "off"):
        return None
    if raw:
        # SQLAlchemy's form: sqlite:///relative.db, sqlite:////absolute/path.db
        if not raw.startswith("sqlite:///") or len(raw) == len("sqlite:///"):
            raise RuntimeError(f"{STORE_ENV} must be 'memory' or 'sqlite:///path/to.db', got {raw!r}")
        _require_durable_traces(agent)
        try:
            return SqliteChatSessionStore(raw[len("sqlite:///") :])
        except ValueError as e:  # a database in memory: kept as the store's error, like any value it cannot honour
            raise RuntimeError(f"{STORE_ENV}={raw!r}: {e}") from e
    provider = getattr(agent, "tracing_provider", None)
    if isinstance(provider, type) and issubclass(provider, SqliteTracingProvider) and provider._path is not None:
        return SqliteChatSessionStore(provider._path, synchronous=provider.synchronous)
    return None


def _require_durable_traces(agent: Any) -> None:
    """A session store that outlives the process is of no use with traces that do not.

    A restored session reads its conversation — and the approval a parked one waits on — from the trace of
    its last run. With process-local traces a restart leaves the snapshot pointing at runs nobody can read:
    the session comes back durable, with no history and a question that cannot be answered. Said here,
    before any work is accepted, instead of being found after the restart.
    """
    from ..state.context import RunContext

    # The agent's setting as runs resolve it (TRACING_UNSET: auto-detected from the platform config).
    provider = RunContext(tracing_provider=getattr(agent, "tracing_provider", None))._tracing_provider
    if provider is not None and getattr(provider, "durable", True):
        return
    name = provider.__name__ if provider is not None else "no tracing provider"
    raise RuntimeError(
        f"{STORE_ENV} keeps chat sessions across restarts, but this agent's traces do not ({name}): a "
        f"restored session would have no history and no pending approval to answer. Give the agent a durable "
        f"tracing_provider (SqliteTracingProvider, JsonlTracingProvider, PlatformTracingProvider), or set "
        f"{STORE_ENV}=memory."
    )


def _choose_store(app: Any, runnable: Any) -> ChatSessionStore | None:
    """This server's session store, chosen once (``session_store_for``). A ``TIMBAL_CHAT_STORE`` that cannot
    be honoured is kept as ``chat_store_error`` instead of raised: it is about chat sessions, and must not
    stop a server whose other routes have nothing to do with it. Chat says so on every request (``_store``)."""
    state = app.state
    state.chat_store, state.chat_store_error = None, None
    try:
        state.chat_store = session_store_for(runnable) if runnable is not None else None
    except RuntimeError as e:
        state.chat_store_error = str(e)
        logger.error(
            "chat_store_misconfigured",
            error=str(e),
            detail="The server runs; chat sessions are refused until the setting is fixed.",
        )
    return state.chat_store


def _store_error(request: Request) -> str | None:
    """Why this server has no session store to give, when its setting cannot be honoured (else None)."""
    state = request.app.state
    if not hasattr(state, "chat_store"):
        _choose_store(request.app, getattr(state, "runnable", None))
    return getattr(state, "chat_store_error", None)


def _store(request: Request) -> ChatSessionStore | None:
    state = request.app.state
    error = _store_error(request)
    if error is not None:
        # Not served without a store instead: whoever set it asked for sessions that survive a restart, and
        # would be handed ones that do not. No Retry-After: nothing changes until the setting does.
        raise HTTPException(status_code=503, detail=f"Chat sessions are unavailable on this server: {error}")
    return state.chat_store


async def _session(request: Request, session_id: str, *, allow_closed: bool = False) -> ChatSession:
    sessions = _sessions(request)
    session = sessions.get(session_id)
    if session is not None and session.handed_off:
        # Lost its lease (another process serves it: 409) or let go with keep: the store says where it is now,
        # once this copy is done closing (until then its turn may run, its task store still be bound).
        await session.wait_closed()
        if sessions.get(session_id) is session:
            sessions.pop(session_id)
        session = None
    if session is None:
        session = await _restore(request, session_id)
    if session is None or (session.closed and not allow_closed):
        raise HTTPException(status_code=404, detail=f"No chat session {session_id!r}.")
    return session


async def _restore(request: Request, session_id: str) -> ChatSession | None:
    """A durable session this process does not hold, restored (once, however many requests ask at the same time)."""
    store = _store(request)
    if store is None:
        return None
    agent = _agent(request)
    timeout = _store_timeout()
    try:
        # The restore itself is shielded (_restore_once): a request that stops waiting leaves it going, and
        # the session is there for the next one once the store answers.
        return await asyncio.wait_for(_restore_once(request.app, agent, store, session_id), timeout)
    except TimeoutError as e:
        logger.error("chat_session_restore_timeout", session_id=session_id, timeout_s=timeout)
        raise HTTPException(
            status_code=503,
            detail=f"Chat session {session_id!r} could not be restored: the session store did not answer "
            f"{_within(timeout)}.",
            headers=_RETRY,
        ) from e
    except LookupError:
        return None
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except SessionLeased as e:
        # Met before the snapshot is read (from_store takes the lease first): whose session it is decides between
        # another worker of this agent (409, or queued for it) and a session this agent has none of (404).
        try:
            snapshot = await asyncio.wait_for(store.load(session_id), timeout)
        except Exception as error:
            why = str(error) or type(error).__name__  # (a timeout says nothing of itself)
            logger.error("chat_session_restore_failed", session_id=session_id, error=why)
            raise HTTPException(
                status_code=503, detail=f"Chat session {session_id!r} could not be read: {why}", headers=_RETRY
            ) from error
        if snapshot is None or snapshot.closed or snapshot.agent != agent.name:
            raise HTTPException(status_code=404, detail=f"No chat session {session_id!r}.") from e
        raise _HeldElsewhere(session_id) from e
    except Exception as e:
        # The store or the run's trace could not be read: nothing was taken over, the stored state stays.
        logger.error("chat_session_restore_failed", session_id=session_id, error=str(e))
        raise HTTPException(
            status_code=503, detail=f"Chat session {session_id!r} could not be restored: {e}", headers=_RETRY
        ) from e


class _HeldElsewhere(HTTPException):
    """Another live process holds the session's lease: a 409, unless the route queues the request for it
    (:func:`_queue`)."""

    def __init__(self, session_id: str) -> None:
        super().__init__(status_code=409, detail=f"Chat session {session_id!r} is served by another process.")


def _idempotency_key(request: Request) -> str | None:
    """The request's ``Idempotency-Key`` header: a queued post repeated with it is the same item."""
    key = request.headers.get("idempotency-key")
    if key is None:
        return None
    if not 1 <= len(key) <= MAX_INBOX_KEY_CHARS:
        raise HTTPException(status_code=400, detail=f"Idempotency-Key must be 1 to {MAX_INBOX_KEY_CHARS} characters.")
    if key.startswith(_AGENT_KEY_PREFIX):
        # The keys the server gives messages from agents (_agent_message_key): a client's would take over one.
        raise HTTPException(status_code=400, detail=f"Idempotency-Key cannot start with {_AGENT_KEY_PREFIX!r}.")
    return key


_AGENT_KEY_PREFIX = "agent_message:"


async def _queue(
    request: Request,
    session_id: str,
    held: _HeldElsewhere | None,
    kind: str,
    item: dict[str, Any],
    *,
    key: str | None = None,
) -> JSONResponse:
    """``item`` (checked as the route checks it) queued in the store's inbox for the process that serves the
    session: ``202 {"queued": "inbox", "inbox_id", "session_id"}``. That process applies it within moments and
    stores it before it is acked. A store without an inbox: the ``409`` as before.

    ``key`` (the ``Idempotency-Key`` header unless the route derives one): a repeat is the same item, for a day
    after its ack too. A full inbox is a ``429``. A store that does not answer, or fails: ``503`` without
    ``Retry-After`` (the route's rule: only when nothing was accepted, and the post may have landed); a retry
    with the same key is the same item."""
    store = _store(request)
    if store is None or not store.supports_inbox:
        assert held is not None  # (a request this process serves comes here only with a store that has an inbox)
        raise held
    try:
        size = _queued_size(item)
    except (TypeError, ValueError, UnicodeEncodeError) as e:  # (_answerable refused what JSON cannot carry)
        raise HTTPException(status_code=400, detail=f"The request cannot be queued: {e}") from e
    if size > MAX_INBOX_ITEM_BYTES:
        # Read back whole by the session's owner, up to the inbox's cap of items: bounded as the platform's routes are.
        raise HTTPException(
            status_code=413,
            detail=f"The request is {size} bytes as queued; a queued request holds at most {MAX_INBOX_ITEM_BYTES}.",
        )
    timeout = _store_timeout()
    agent = _agent(request)
    try:
        # The agent, to a store that takes it (one written before ``agent=`` is not handed it): the post then
        # checks it in its own write. _restore checked it already, by the snapshot.
        mine = {"agent": agent.name} if _posts_take_agent(store) else {}
        posted = store.post_inbox(session_id, kind, item, idempotency_key=key, **mine)
        inbox_id = await asyncio.wait_for(posted, timeout)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=f"No chat session {session_id!r}.") from e
    except InboxFull as e:
        raise HTTPException(status_code=429, detail=str(e), headers=_RETRY) from e
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        hung = isinstance(e, TimeoutError)
        why = f"The session store did not answer {_within(timeout)}" if hung else f"The session store failed: {e}"
        logger.error("chat_session_inbox_post_failed", session_id=session_id, kind=kind, error=why)
        then = (
            "a retry with the same Idempotency-Key is the same item"
            if key is not None
            else "do not resend (an Idempotency-Key makes a retry safe)"
        )
        _watch_queued(request.app, agent, store, session_id)  # if it was
        raise HTTPException(status_code=503, detail=f"{why}. It may have been queued: {then}.") from e
    _watch_queued(request.app, agent, store, session_id)
    return _json({"queued": "inbox", "inbox_id": inbox_id, "session_id": session_id}, status_code=202)


def _queued_size(item: dict[str, Any]) -> int:
    """How many bytes ``item`` takes as the store writes it (its own JSON encoding, UTF-8)."""
    return len(_encode_json(item).encode("utf-8"))


def _taken_here_whole(session: ChatSession | None, key: str | None, item: dict[str, Any]) -> str | None:
    """The key a request served here goes through the inbox with, or None when it is taken directly: one larger
    than a queued item may be (MAX_INBOX_ITEM_BYTES) is taken as main took every request here, its key aside (a retry
    of it is not deduplicated), not refused with the ``413`` an item queued for another worker gets."""
    if session is None or key is None:
        return key
    with contextlib.suppress(TypeError, ValueError, UnicodeEncodeError):
        if _queued_size(item) <= MAX_INBOX_ITEM_BYTES:
            return key
    return None


def _posts_take_agent(store: ChatSessionStore) -> bool:
    """Whether the store's ``post_inbox`` takes ``agent=`` by name (``**kwargs`` may not hand it on)."""
    import inspect

    try:
        return "agent" in inspect.signature(store.post_inbox).parameters
    except (TypeError, ValueError):
        return False


def _watch_queued(app: Any, agent: Any, store: ChatSessionStore, session_id: str, *, posted: bool = True) -> None:
    """After queuing for a session (or a post that may have landed): the worker that serves it, this one or
    another, may let it go (idle reaping, a shutdown) before it takes the item, and nothing else would restore the
    session until a request asked for it or a server started. So this worker watches it (``_watch_inbox``) until
    nothing waits in its inbox. One per session. ``posted``: a post was answered (counted for a watch reading the
    inbox empty meanwhile); False for the sweep, which found items waiting and has nothing to count."""
    if getattr(app.state, "chat_closing", False):
        return
    # Made once and kept: a running watch holds these, and one made anew when found empty (``or {}``) was another
    # dict it never read (a post's count was lost on it).
    watches: dict[str, asyncio.Task] | None = getattr(app.state, "chat_queued_watch", None)
    if watches is None:
        watches = app.state.chat_queued_watch = {}
    # Counted for the watch that lives: one reading the inbox empty as this post lands looks again before it ends.
    posts: dict[str, int] | None = getattr(app.state, "chat_queued_posts", None)
    if posts is None:
        posts = app.state.chat_queued_posts = {}
    if posted:
        posts[session_id] = posts.get(session_id, 0) + 1
    task = watches.get(session_id)
    if task is not None and not task.done():
        return
    watch = _watch_inbox(app, agent, store, session_id, posts)
    task = watches[session_id] = asyncio.get_running_loop().create_task(watch)
    task.add_done_callback(lambda done: _watch_done(watches, posts, session_id, done))


async def _watch_inbox(app: Any, agent: Any, store: ChatSessionStore, session_id: str, posts: dict[str, int]) -> None:
    """Every third of a lease, while items wait in the session's inbox: nothing to do while this process serves the
    session (its drain takes them) or another live one does (its lease holds); restored here once it is free, which
    applies them. Ends once nothing waits, whatever other work the session has (a turn, a parked question): its
    owner's own business, and each round of a restore attempt is a write to the store. Not on a read that a post
    counted in ``posts`` (:func:`_watch_queued`) came after: that read may be older than the post, which left the
    session to this watch. A restore that fails (also one this agent cannot make as it is configured, ``ValueError``)
    is tried again after twice the wait each time, up to ``_WATCH_BACKOFF_MAX`` times its round, by a watch that stays
    (the sweep would only start it again): every worker watches such a session, and each try is a lease taken and let
    go."""
    interval = _RESTORE_RETRY_S if _RESTORE_RETRY_S is not None else max(store.lease_ttl_s / 3, 0.05)
    backoff, said = 1, None
    while not getattr(app.state, "chat_closing", False):
        await asyncio.sleep(interval * backoff)
        if getattr(app.state, "chat_closing", False):
            return
        try:
            seen = posts.get(session_id, 0)
            if not await asyncio.wait_for(store.inbox_waiting(session_id), _STARTUP_DISCOVERY_S):
                if posts.get(session_id, 0) != seen:
                    continue  # a post answered while it read: looked at again
                return
            sessions = _app_sessions(app)
            current = sessions.get(session_id)
            if current is not None:
                if not current.handed_off:
                    continue  # served here: its drain takes them
                # Let go or lost, and maybe still closing: a copy made now would be bound to the task store while
                # this one still holds it (its turn may still run), as _session() waits for too.
                await asyncio.wait_for(current.wait_closed(), _STARTUP_DISCOVERY_S)
                if sessions.get(session_id) is current:
                    sessions.pop(session_id)
            if await _held(store, session_id):
                # A live owner serves it: another process (its lease), or another server of this one (which shares
                # this process's lease owner, so the lease cannot say: its own record does). Its drain takes them.
                # Looked at, not taken and let go: a write per round. A lease this process holds with no copy here
                # serving it (a release that did not happen as a copy was let go) holds nothing up.
                backoff, said = 1, None
                continue
            await asyncio.wait_for(_restore_once(app, agent, store, session_id), _STARTUP_DISCOVERY_S)
            backoff, said = 1, None
        except SessionLeased:
            backoff, said = 1, None
            continue  # another worker serves it
        except LookupError:
            return  # gone
        except Exception as e:  # (a timeout included) looked at again, later each time
            backoff = min(backoff * 2, max(_WATCH_BACKOFF_MAX, 1))
            error = str(e) or type(e).__name__
            if error != said:  # once per cause, not once a round
                said = error
                logger.warning("chat_session_inbox_watch_failed", session_id=session_id, error=error)


async def _sweep_inboxes(app: Any, agent: Any, store: ChatSessionStore) -> None:
    """Every third of a lease, in every worker: the agent's sessions with items waiting in their inbox, each watched
    (:func:`_watch_inbox`) unless this process serves it. The worker that queued an item watches its session only
    while it lives: one that shut down or died before the item was applied (its owner let the session go first,
    or it was that owner) left the item to the next request for the session, or the next server to start. Here
    any running worker of the agent finds it, and restores the session once nobody holds it."""
    said: str | None = None
    while not getattr(app.state, "chat_closing", False):
        interval = _INBOX_SWEEP_S if _INBOX_SWEEP_S is not None else max(store.lease_ttl_s / 3, 0.05)
        await asyncio.sleep(interval)
        if getattr(app.state, "chat_closing", False):
            return
        try:
            # A lease this process holds counts only where a copy here serves the session (served_here, below).
            unheld = store.unheld_sessions_with_items(agent.name, ignoring=process_owner())
            waiting = await asyncio.wait_for(unheld, _STARTUP_DISCOVERY_S)
        except Exception as e:
            error = str(e) or type(e).__name__
            if error != said:  # once per cause, not once a round for as long as the store is away
                said = error
                logger.warning("chat_session_inbox_sweep_failed", error=error)
            continue
        sessions = _app_sessions(app)
        # Served by this server (not a copy let go): its drain takes them.
        waiting = [sid for sid in waiting if (current := sessions.get(sid)) is None or current.handed_off]
        try:
            # Served by another server of this process: the store's file found once for the round, off the loop.
            served = await asyncio.wait_for(served_here_among(store, waiting), _STARTUP_DISCOVERY_S) if waiting else ()
        except Exception as e:
            error = str(e) or type(e).__name__
            if error != said:
                said = error
                logger.warning("chat_session_inbox_sweep_failed", error=error)
            continue
        said = None
        app.state.chat_inbox_sweeps = getattr(app.state, "chat_inbox_sweeps", 0) + 1
        for session_id in waiting:
            if session_id not in served:  # (served here, by this server or another of this process: its drain)
                _watch_queued(app, agent, store, session_id, posted=False)


def _watch_done(watches: dict[str, asyncio.Task], posts: dict[str, int], session_id: str, task: asyncio.Task) -> None:
    if watches.get(session_id) is task:
        del watches[session_id]
        posts.pop(session_id, None)  # (a watch that took its place keeps the count)
    if not task.cancelled():
        task.exception()  # retrieved (it logs what it meets)


async def _apply_queued(session: ChatSession) -> bool:
    """What other workers queued for the session, applied before the route takes its own request
    (:meth:`ChatSession.apply_queued`), within the routes' store bound. When that cannot be read the request is
    not taken (taken, it would go ahead of work another worker accepted first): ``503`` with ``Retry-After``, since
    nothing of it was accepted. False: the store says another process holds the session now (this copy has let
    it go), and the route queues the request for that one, as for any session another worker serves; or an item
    queued first could not be taken yet (it waits, with those after it), and the route queues the request behind
    it."""
    timeout = _store_timeout()
    try:
        applied = await asyncio.wait_for(session.apply_queued(), timeout)
    except SessionLeased:
        return False
    except Exception as e:
        # A timeout may be the store, or a batch the drain is applying (another agent's message being screened):
        # either way the request would go ahead of it.
        hung = isinstance(e, TimeoutError)
        why = f"not done {_within(timeout)}" if hung else f"the session store failed: {e}"
        logger.error("chat_session_inbox_read_failed", session_id=session.id, error=why)
        raise HTTPException(
            status_code=503,
            detail=f"What other workers queued for the session could not be applied first ({why}). Nothing was "
            "accepted: retry.",
            headers=_RETRY,
        ) from e
    # Let go meanwhile (another request found the lease gone, idle reaping): this copy takes nothing more.
    return applied is not False and not session.handed_off


class _LetGo(Exception):
    """The copy a route was using was let go (another process took the session, or it was closed and kept for the
    next one) before the request was stored here: nothing of it is (a copy let go writes nothing more), so the
    route queues it for whoever serves the session now."""


async def _stored_here(
    request: Request, session: ChatSession, mark: int, undo: Any, ran: Callable[[], bool] | None = None
) -> None:
    """:func:`_stored` for a request the route took itself. :class:`_LetGo` when the copy was let go before the
    request was stored, with a store that has an inbox (without one, the ``409`` as before): nothing of it is
    stored, and the route queues it for whoever serves the session now. Stored before it was let go, it stands;
    a write that may hold it still out is a ``503`` that says not to resend, and so is a request a run that started
    here has (``ran``: a message steered into the running turn, whose trace recovery reads), which queued again
    would be a second copy there.

    ``undo`` takes the request back (None: a copy of one the session has, with nothing of its own, which is the
    same ``503``: queued under its own id, it would be a second message once the one it repeats is taken). Not taken back
    at once, it may be held by a turn that never started (its start waits on the same save, and it hands its work
    back as the copy stops): the copy is waited for until it is done closing, and the request taken back then, so
    that it does not come back with a restore in this process next to the queued item. No run starts with it
    meanwhile: a turn's start is stored first, and that write would have stored the request too (``stored_since``).
    A wake is never taken by a running turn (``ran`` None)."""
    try:
        await _stored(session, mark, undo)
    except HTTPException as e:
        if e.status_code != 409 or not session.handed_off or not _has_inbox(request):
            raise
        if session.stored_since(mark):
            return  # whoever restores the session has it
        if session.may_be_stored(mark):
            raise HTTPException(
                status_code=503,
                detail=f"Chat session {session.id!r} moved to another process while this was stored: it may have "
                "been stored. Do not resend.",
            ) from e
        if ran is not None and ran():
            raise _taken_here(session) from e
        if undo is None:
            # A copy of a message the session has (a duplicate receipt): nothing of its own to take back. Queued
            # under its own id it was a second message, where the new owner had taken the one it repeats first: the
            # id it adds to that one, or a message coalesced with it by its text, is not stored.
            raise HTTPException(
                status_code=503,
                detail=f"Chat session {session.id!r} moved to another process while this was stored. It repeats a "
                "message the session already had, whose own answer says what became of it. Do not resend.",
            ) from e
        if not undo():
            try:
                await asyncio.wait_for(session.wait_closed(), _store_timeout())
            except TimeoutError:
                raise _taken_here(session) from e  # still held where this cannot see: it may come back here
            if ran is not None and ran():
                raise _taken_here(session) from e
            # Handed back to the closed copy: taken out of it. A wake is not handed back (a closed session drops
            # what a turn that never started took); an event that is not there is held by something else, and
            # queued it could be a second copy.
            if undo is not None and not undo() and ran is not None:
                raise _taken_here(session) from e
        raise _LetGo from e


def _taken_here(session: ChatSession) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail=f"Chat session {session.id!r} moved to another process after this was taken here: it may not "
        "survive the move. Do not resend.",
    )


def _app_sessions(app: Any) -> dict[str, ChatSession]:
    sessions = getattr(app.state, "chat_sessions", None)
    if sessions is None:
        sessions = app.state.chat_sessions = {}
    return sessions


async def _restore_once(app: Any, agent: Any, store: ChatSessionStore, session_id: str) -> ChatSession:
    """The session restored from the store into this process's map, once per id: requests and the startup
    retry share one restore, and a session the process already serves is returned as is (this process can
    always renew its own lease, so a second ``from_store`` would make a second copy)."""
    state = app.state
    current = _app_sessions(app).get(session_id)
    if current is not None and not current.handed_off:
        return current
    if getattr(state, "chat_closing", False):
        raise RuntimeError("The server is shutting down.")
    restoring: dict[str, asyncio.Task] | None = getattr(state, "chat_restoring", None)
    if restoring is None:
        restoring = state.chat_restoring = {}
    task = restoring.get(session_id)
    if task is None:
        task = restoring[session_id] = asyncio.ensure_future(_restore_into(app, agent, store, session_id))
        task.add_done_callback(lambda done: _restore_done(restoring, session_id, done))
    # Shielded: a caller that goes away (a dropped request, the retry cancelled at shutdown) does not stop it.
    return await asyncio.shield(task)


async def _restore_into(app: Any, agent: Any, store: ChatSessionStore, session_id: str) -> ChatSession:
    """One restore, whoever still waits for it: the session is in the map before this returns, so shutdown
    (which waits for the restores in flight) finds it and closes it with the others."""
    session = await ChatSession.from_store(agent, store, session_id)
    if getattr(app.state, "chat_restores_cut", False):
        # Shutdown stopped waiting for this restore, and it finished all the same (its cancellation was
        # swallowed on the way): nobody is left to close the session, so it is not served. Kept as stored.
        await session.close(keep=True, store_timeout=_store_timeout())
        raise RuntimeError("The server is shutting down.")
    _app_sessions(app)[session_id] = session
    return session


def _restore_done(restoring: dict[str, asyncio.Task], session_id: str, task: asyncio.Task) -> None:
    if restoring.get(session_id) is task:
        del restoring[session_id]
    if not task.cancelled():
        task.exception()  # retrieved: every caller may have gone away


async def restore_chat_sessions(app: Any) -> list[str]:
    """Server startup: bring back the durable sessions with work waiting (a queued message, a wake, a turn
    that died with the last process), so they go on without waiting for a client. Returns their ids.

    Best effort, and never the reason a server does not start: the store is implied by the agent's SQLite
    traces, so a deployment that only serves ``/run`` and ``/stream`` gets here too. A store that cannot be
    read now (a mount that is not there, a file that is locked) is looked at again in the background until
    it answers; meanwhile every other route works, and chat requests fail safely on their own (``503``).
    The same for a ``TIMBAL_CHAT_STORE`` that cannot be honoured (a value that is not understood, a durable
    store over process-local traces): logged, and every chat request is refused with the reason.
    """
    from ..core.agent import Agent

    app.state.chat_closing = app.state.chat_restores_cut = False
    runnable = getattr(app.state, "runnable", None)
    if not isinstance(runnable, Agent):
        return []
    store = _choose_store(app, runnable)
    if store is None:
        return []
    _app_sessions(app)  # the map exists from here on, whether or not the store can be read yet
    if store.supports_inbox:
        # What a worker queued and then left with nobody watching it (it shut down first) is found by the others.
        app.state.chat_inbox_sweep = asyncio.get_running_loop().create_task(_sweep_inboxes(app, runnable, store))
    try:
        # Bounded: a store that hangs (a stalled network mount) must not hold the server's start either.
        session_ids = await asyncio.wait_for(store.list_ids(with_work=True), _STARTUP_DISCOVERY_S)
    except Exception as e:
        logger.error(
            "chat_sessions_discovery_failed",
            error=str(e) or type(e).__name__,
            detail="The server starts without its stored chat sessions; looking again in the background.",
        )
        app.state.chat_discovery = asyncio.get_running_loop().create_task(_discover_later(app, runnable, store))
        return []
    return await _restore_discovered(app, runnable, store, session_ids, timeout=_STARTUP_DISCOVERY_S)


async def _discover_later(app: Any, agent: Any, store: ChatSessionStore) -> None:
    """Startup could not list the stored sessions: look again (1 s, 2 s, 5 s, 10 s, then every 30 s) until the
    store answers, then bring back those with work waiting, as startup would have."""
    delays = iter(_DISCOVERY_RETRY_S)
    delay = _DISCOVERY_RETRY_S[0]
    said: str | None = None
    while not getattr(app.state, "chat_closing", False):
        delay = next(delays, delay)
        await asyncio.sleep(delay)
        try:
            # Bounded like the first look: an attempt that gets no answer is given up, and the next one made.
            session_ids = await asyncio.wait_for(store.list_ids(with_work=True), _STARTUP_DISCOVERY_S)
        except Exception as e:
            error = str(e) or type(e).__name__
            if error != said:  # once per cause, not once per attempt for as long as the store is away
                said = error
                logger.warning("chat_sessions_discovery_failed", error=error)
            continue
        # Bounded like startup's: the store answered the list, which says nothing about the next call.
        restored = await _restore_discovered(app, agent, store, session_ids, timeout=_STARTUP_DISCOVERY_S)
        logger.info("chat_sessions_discovered_late", count=len(restored))
        return


async def _restore_discovered(
    app: Any, runnable: Any, store: ChatSessionStore, session_ids: list[str], *, timeout: float | None = None
) -> list[str]:
    """Bring back the sessions ``session_ids`` names. ``timeout``: how long to wait for each (startup, which
    must not wait on a store that has stopped answering)."""
    sessions = _app_sessions(app)
    restored, skipped = [], []
    stalled = False
    for session_id in session_ids:
        if session_id in sessions:
            continue
        if getattr(app.state, "chat_closing", False):
            break
        if stalled:
            skipped.append(session_id)  # the store stopped answering: not one wait per session
            continue
        try:
            await asyncio.wait_for(_restore_once(app, runnable, store, session_id), timeout)
            restored.append(session_id)
        except TimeoutError:
            # Its restore goes on (shielded) and puts the session in the map if the store comes back; the
            # retry below sees to the others.
            logger.error("chat_session_restore_timeout", session_id=session_id, timeout_s=timeout)
            stalled = True
            skipped.append(session_id)
        except SessionLeased:
            skipped.append(session_id)  # another worker serves it, or a predecessor's lease has not run out yet
        except (LookupError, ValueError):
            continue
        except Exception as e:
            logger.error("chat_session_restore_failed", session_id=session_id, error=str(e))
            skipped.append(session_id)
    if restored:
        logger.info("chat_sessions_restored", count=len(restored))
    if skipped and not getattr(app.state, "chat_closing", False):
        # A replacement can start before the old container's lease runs out (and a new hostname, or a reused
        # pid, makes its holder look alive): try those again, or their queued work waits for a client.
        app.state.chat_restore_retry = asyncio.get_running_loop().create_task(
            _retry_restores(app, runnable, store, skipped)
        )
    return restored


async def _retry_restores(app: Any, agent: Any, store: ChatSessionStore, session_ids: list[str]) -> None:
    """Retry restoring sessions skipped at startup, every third of a lease, while they still have work waiting
    and nobody here holds them. A live worker that serves one keeps its lease, and clears the work.

    Each store call is given ``_STARTUP_DISCOVERY_S``. One that gets no answer ends the round (a store that
    has stopped answering is not waited for once per session) and its session goes last in the next: the
    others are not kept waiting behind it for as long as it hangs."""
    waiting = list(dict.fromkeys(session_ids))
    interval = _RESTORE_RETRY_S if _RESTORE_RETRY_S is not None else max(store.lease_ttl_s / 3, 0.05)
    while waiting:
        await asyncio.sleep(interval)
        sessions = getattr(app.state, "chat_sessions", None) or {}
        for session_id in list(waiting):
            if session_id in sessions:
                waiting.remove(session_id)
                continue
            try:
                snapshot = await asyncio.wait_for(store.load(session_id), _STARTUP_DISCOVERY_S)
                if snapshot is None or not (snapshot.has_work() or await _has_items(store, session_id)):
                    waiting.remove(session_id)
                    continue
                if await _held(store, session_id):
                    # A live owner serves it and clears its work: looked at, not taken and let go (two writes a
                    # round for as long as its work waits), as the inbox watch does.
                    continue
                # Shielded (_restore_once): given up here, it goes on, and its session is in the map (found
                # at the top of a later round) once the store answers.
                await asyncio.wait_for(_restore_once(app, agent, store, session_id), _STARTUP_DISCOVERY_S)
            except TimeoutError:
                logger.warning(
                    "chat_session_restore_retry_failed",
                    session_id=session_id,
                    error=f"the session store did not answer within {_STARTUP_DISCOVERY_S:g} s",
                )
                waiting.remove(session_id)
                waiting.append(session_id)
                break
            except SessionLeased:
                continue
            except (LookupError, ValueError):
                waiting.remove(session_id)
            except Exception as e:
                logger.warning("chat_session_restore_retry_failed", session_id=session_id, error=str(e))
            else:
                waiting.remove(session_id)
                logger.info("chat_session_restored_late", session_id=session_id)


async def _has_items(store: ChatSessionStore, session_id: str) -> bool:
    """Whether items wait in the session's inbox: what ``list_ids(with_work=True)`` counts as work too. Asked of
    the session's own inbox (nothing but the lease holder may pull), not by listing the store."""
    if not store.supports_inbox:
        return False
    return await asyncio.wait_for(store.inbox_waiting(session_id), _STARTUP_DISCOVERY_S) > 0


async def _held(store: ChatSessionStore, session_id: str) -> bool:
    """Whether a live owner serves the session: another process (its lease), or another server of this one (which
    shares this process's lease owner, so the lease cannot say: the process's own record does). A read: what looks
    before it takes a lease (a lease this process holds with no copy here serving it, a release that did not happen
    as a copy was let go, holds nothing up)."""
    held = store.lease_held(session_id, ignoring=process_owner())
    if await asyncio.wait_for(held, _STARTUP_DISCOVERY_S):
        return True
    return await asyncio.wait_for(served_here(store, session_id), _STARTUP_DISCOVERY_S)


def _agent(request: Request) -> Any:
    from ..core.agent import Agent

    runnable = request.app.state.runnable
    if not isinstance(runnable, Agent):
        raise HTTPException(status_code=400, detail="Chat sessions need the served runnable to be an Agent.")
    return runnable


async def _reap(sessions: dict[str, ChatSession]) -> None:
    """Let go of sessions idle for longer than the TTL (never one with a turn running or due to start one).
    A durable one is kept in its store: the next request for it restores it."""
    ttl = _session_ttl()
    if ttl <= 0:
        return
    now = time.monotonic()
    timeout = _store_timeout()
    for session_id, session in list(sessions.items()):
        # `due`, not just `busy`: a session collecting a message (or waiting out a backoff) is neither busy
        # nor idle. Let go of it and nothing runs that message until a request asks for the session again,
        # which for an acknowledged message may be never.
        if session.closed or (not session.busy and not session.due and now - session.last_activity > ttl):
            # Closed before it leaves the map: a request meanwhile finds it handed off and waits, instead of
            # restoring a second copy while this one still holds the session's task store.
            await session.close(keep=True, store_timeout=timeout)
            await session.wait_closed()
            if session.close_timed_out:
                timeout = 0.0  # the store is not answering: the others are let go without waiting for it
            if sessions.get(session_id) is session:
                sessions.pop(session_id)


async def close_chat_sessions(app: Any) -> None:
    """Close every session (server shutdown). Durable ones are kept for the next process, a turn this cuts
    recovered there."""
    app.state.chat_closing = True  # no restore starts from here on
    timeout = _store_timeout()
    watches = list((getattr(app.state, "chat_queued_watch", None) or {}).items())
    names = ("chat_discovery", "chat_restore_retry", "chat_inbox_sweep")
    named = [(name, getattr(app.state, name, None)) for name in names]
    for name, task in named + [(f"chat_queued_watch:{session_id}", task) for session_id, task in watches]:
        if task is not None and not task.done():
            task.cancel()
            # Not `await task`: it may be inside a store call that does not end when it is cancelled.
            await asyncio.wait({task}, timeout=timeout)
            if not task.done():
                timeout = 0.0
                logger.error("chat_session_task_abandoned", task=name, timeout_s=_store_timeout())
            elif not task.cancelled():
                task.exception()  # retrieved
    # A restore already going is shielded from its callers: left alone, it would finish after this and its
    # session keep running, unclosed, through the shutdown. Wait for it (its session is then in the map,
    # closed below); one that takes too long is cancelled, which lets go of its lease and writes nothing.
    restoring = {
        session_id: task
        for session_id, task in (getattr(app.state, "chat_restoring", None) or {}).items()
        if not task.done()
    }
    if restoring:
        _, slow = await asyncio.wait(restoring.values(), timeout=_SHUTDOWN_RESTORE_S)
        if slow:
            app.state.chat_restores_cut = True  # from here on a restore registers no session (_restore_into)
            for task in slow:
                task.cancel()
            # Letting go of the lease goes through the store too. One that does not answer gets the bound
            # every other wait for it has, once: the lease is then left to run out on its own.
            _, stuck = await asyncio.wait(slow, timeout=timeout)
            if stuck:
                timeout = 0.0  # the store is not answering: the sessions below do not wait for it again
                for task in stuck:
                    task.cancel()  # again: this one ends its wait for the store
                logger.error(
                    "chat_session_restore_abandoned",
                    session_ids=sorted(session_id for session_id, task in restoring.items() if task in stuck),
                    timeout_s=_store_timeout(),
                )
    sessions = getattr(app.state, "chat_sessions", None) or {}
    for session in list(sessions.values()):
        with contextlib.suppress(Exception):
            await session.close(keep=True, store_timeout=timeout)
        if session.close_timed_out:
            timeout = 0.0  # the store is not answering: one wait for it, not one per session
    sessions.clear()


_RETRY = {"Retry-After": "1"}


_TAKEN = "The request was taken (a turn has it), but it would not survive a restart: do not resend."
_UNCONFIRMED = (
    "The request was taken, but the store has not confirmed it, so it may not survive a restart: do not resend."
)


async def _stored(session: ChatSession, mark: int, undo: Any = None, *, taken: str = _TAKEN) -> None:
    """``session.flush()`` for a route about to acknowledge the change it made at ``mark`` (``session.mark()``,
    taken right after it). A session another process took is a ``409``. When the store fails, or does not
    answer within :func:`_store_timeout`:

    - the change itself is stored and a later one is what failed: returns, the acknowledgement holds;
    - the store did not answer and a write that holds the change is still out: ``503`` without
      ``Retry-After``, the change kept. That write may land at any time (or already has), so taking the
      change back and asking for a retry could run it twice;
    - no write holds it and ``undo`` takes it back here too (returns True: no turn has taken it): ``503`` with
      ``Retry-After``. Nothing was accepted, in memory or in the store, so a retry cannot run it twice,
      whether or not this process lives to store anything again;
    - a turn has it: ``503`` without ``Retry-After`` (``taken``)."""
    timeout = _store_timeout()
    try:
        # flush() waits on the session's save loop without owning it: stopping the wait stops no write.
        await asyncio.wait_for(session.flush(), timeout)
    except SessionLeased as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except (SessionNotStored, TimeoutError) as e:
        if session.stored_since(mark):
            return
        hung = isinstance(e, TimeoutError)
        why = f"The session store did not answer {_within(timeout)}" if hung else str(e)
        if hung:
            logger.error("chat_session_store_timeout", session_id=session.id, timeout_s=timeout)
            if session.may_be_stored(mark):
                detail = taken if taken is not _TAKEN else _UNCONFIRMED
                raise HTTPException(status_code=503, detail=f"{why}. {detail}") from e
        if undo is not None and undo():
            raise HTTPException(status_code=503, detail=f"{why}. Nothing was accepted: retry.", headers=_RETRY) from e
        raise HTTPException(status_code=503, detail=f"{why}. {taken}") from e


def _jsonable(item: Any) -> Any:
    dump = getattr(item, "model_dump", None)
    return dump(mode="json") if dump is not None else item


def _json(content: Any, status_code: int = 200) -> JSONResponse:
    # Approval inputs and tool payloads can hold values json cannot encode as is.
    return JSONResponse(status_code=status_code, content=json.loads(json.dumps(content, default=str)))


async def _body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        body = json.loads(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="The body must be JSON.") from e
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="The body must be a JSON object.")
    return body


def _answerable(body: dict[str, Any], what: str, keys: tuple[str, ...]) -> None:
    """400 for a body whose ``keys`` (what the route reads) the session's answers could not carry
    (``json_response_carries``: NaN, Infinity, a lone surrogate, all of which the body parser takes): what they
    say reaches the session's log, its state and its runs' output, and one accepted would be a 500 on every
    answer about the session from then on (and a durable session could store none of it). Keys no route reads
    are taken as before."""
    if not json_response_carries({key: body[key] for key in keys if key in body}):
        raise HTTPException(
            status_code=400,
            detail=f"{what} cannot be stored or sent back: send JSON a response can carry (no NaN or Infinity, "
            "no lone surrogate).",
        )


def _answers_carried(values: dict[str, Any], approvals: Collection[str] | None) -> bool:
    """Whether a session's answers about a resume could carry ``values``. A lone surrogate anywhere: no UTF-8
    answer (nor a durable session's store) can. NaN and Infinity only in an approval's ``metadata`` and
    ``override_input``, which the tool's span keeps as given (an interaction's answer reaches its tool, and
    nothing echoes it raw). A durable session refuses what it cannot store by itself (``ChatSession.resume``).

    ``approvals``: the ids of the approvals the parked turn waits for (``ChatSession.awaited_approvals``). An
    answer is an approval's by the id it answers, not by its shape: a question may ask for an object with an
    ``approved`` field of its own. None while the session does not know: every answer may be an approval's.
    """
    try:
        json.dumps(values, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):  # (UnicodeEncodeError is a ValueError)
        return False
    return all(
        json_response_carries([value.get("metadata"), value.get("override_input")])
        for key, value in values.items()
        if isinstance(value, dict) and (approvals is None or key in approvals)
    )


@router.get("/")
async def chat_page() -> HTMLResponse:
    return HTMLResponse(_HTML_PATH.read_text(encoding="utf-8"))


@router.get("/meta")
async def chat_meta(request: Request) -> JSONResponse:
    from ..core.agent import Agent

    runnable = request.app.state.runnable
    is_agent = isinstance(runnable, Agent)
    model = getattr(runnable, "model", None) if is_agent else None
    return _json(
        {
            "agent": getattr(runnable, "name", None),
            "is_agent": is_agent,
            "model": model if isinstance(model, str) else type(model).__name__ if model is not None else None,
            "steering": runnable.steering if is_agent else None,
            "modes": list(SEND_MODES),
            "busy_mode": "steer",
            "durable": is_agent and _store_error(request) is None and _store(request) is not None,
            # Set when TIMBAL_CHAT_STORE cannot be honoured: every session route answers 503 with it.
            "store_error": _store_error(request) if is_agent else None,
        }
    )


@router.post("/sessions")
async def create_session(request: Request) -> JSONResponse:
    """Open a session: ``{"parent_id"?, "busy_mode"?, "collect_window"?}``."""
    agent = _agent(request)
    body = await _body(request)
    _answerable(body, "The session", ("parent_id", "busy_mode", "collect_window"))
    sessions = _sessions(request)
    await _reap(sessions)
    try:
        session = ChatSession(
            agent,
            parent_id=body.get("parent_id"),
            busy_mode=body.get("busy_mode") or "steer",
            collect_window=float(body.get("collect_window", 1.0)),
            session_store=_store(request),
        )
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    try:
        await session.restore()
    except Exception as e:
        # Nothing of it was stored. Bounded all the same: closing goes through the store.
        await session.close(store_timeout=_store_timeout())
        raise HTTPException(status_code=503, detail=f"Could not load the run the session continues: {e}") from e
    session.persist()
    mark = session.mark()
    timeout = _store_timeout()
    try:
        await asyncio.wait_for(session.flush(), timeout)
    except (SessionNotStored, SessionLeased, TimeoutError) as e:
        if isinstance(e, SessionLeased) or not session.stored_since(mark):
            hung = isinstance(e, TimeoutError)
            why = f"The session store did not answer {_within(timeout)}" if hung else str(e)
            # Never acknowledged: nothing of it stays here. With a store that hangs the close does not wait
            # for it again; a row its first write may still leave is one nobody was given the id of.
            await session.close(store_timeout=0.0 if hung else timeout)
            raise HTTPException(status_code=503, detail=f"{why}. No session was opened: retry.", headers=_RETRY) from e
    sessions[session.id] = session
    return _json(session.state(), status_code=201)


@router.get("/sessions")
async def list_sessions(request: Request) -> JSONResponse:
    return _json([session.state() for session in _sessions(request).values() if not session.closed])


@router.get("/sessions/{session_id}")
async def get_session(request: Request, session_id: str) -> JSONResponse:
    return _json((await _session(request, session_id)).state())


@router.delete("/sessions/{session_id}")
async def delete_session(request: Request, session_id: str) -> JSONResponse:
    session = await _session(request, session_id)
    sessions = _sessions(request)
    try:
        # In the map until it is closed and gone from the store: a request meanwhile finds it closed (404),
        # not a gap through which to restore the row that is still there.
        await session.close(store_timeout=_store_timeout())
        await session.wait_closed()  # a close already going (ownership lost) is this one: wait for its end
    finally:
        if sessions.get(session_id) is session:
            del sessions[session_id]
    if session.lost:
        # Another process took it before this copy noticed: nothing was deleted, it goes on there.
        raise HTTPException(status_code=409, detail=f"Chat session {session_id!r} is served by another process.")
    if session.close_error is not None:
        # Closed here, but the store still holds it as open: the next request would restore it. A retry
        # restores it and deletes again.
        raise HTTPException(
            status_code=503,
            detail=f"Chat session {session_id!r} was closed but not removed from the store: {session.close_error}",
            headers=_RETRY,
        )
    return _json({"closed": True})


@router.post("/sessions/{session_id}/messages")
async def send_message(request: Request, session_id: str) -> JSONResponse:
    """Send a user message: ``{"text", "mode"?}`` (``steer`` | ``followup`` | ``collect`` | ``interrupt``).

    For a session another worker serves: queued for it (``202 {"queued": "inbox", "inbox_id"}``, see
    :func:`_queue`). With an ``Idempotency-Key`` it goes through the store's inbox here too, so that a retry is
    the same message whichever worker it reaches."""
    session, held, key = await _session_or_held(request, session_id)
    text, mode = _message_fields(await _body(request))
    key = _taken_here_whole(session, key, {"text": text, "mode": mode})
    if session is not None and key is None and not await _apply_queued(session):
        # What other workers queued comes first (queued behind it when it could not be taken yet); and a copy that
        # finds its lease gone has let the session go: the request is queued for the process that holds it now.
        session, held = None, _HeldElsewhere(session_id)
    if session is not None and key is None:
        try:
            return await _send_here(request, session, text, mode)
        except _LetGo:
            held = _HeldElsewhere(session_id)  # let go meanwhile: queued for whoever serves it now
    if mode is not None and mode not in SEND_MODES:
        # What send() refuses there, refused here: the worker that applies it can tell nobody.
        raise HTTPException(status_code=400, detail=f"mode must be one of {list(SEND_MODES)}, got {mode!r}")
    if not text.strip():
        raise HTTPException(status_code=400, detail="A session event needs non-empty text.")  # (as send())
    return await _queue(request, session_id, held, "message", {"text": text, "mode": mode}, key=key)


async def _send_here(request: Request, session: ChatSession, text: str, mode: Any) -> JSONResponse:
    busy = session.busy
    try:
        # The message is only queued here: 'now' and 'interrupt' cut the running turn once it is stored, so a
        # 503 that says nothing was accepted has not cut anything either.
        event = session.send(text, mode=mode, defer_cut=True)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        if session.handed_off and _has_inbox(request):
            raise _LetGo from e  # closed and kept since the route found it: nothing was posted
        raise HTTPException(status_code=409, detail=str(e)) from e
    mark = session.mark()
    # A 202 survives a restart. A run that started has it once it is delivered (steered into a running turn).
    ran = lambda: event.state == "delivered"  # noqa: E731
    await _stored_here(request, session, mark, lambda: session.withdraw(event.id), ran)
    session.cut_for(event, mode)
    return _json(
        {"message": {**event.receipt(), "text": event.text}, "mode": mode or session.busy_mode, "busy": busy},
        status_code=202,
    )


async def _session_or_held(
    request: Request, session_id: str
) -> tuple[ChatSession | None, _HeldElsewhere | None, str | None]:
    """The session, or None and why when another live process serves it and the store has an inbox (the route
    queues the request); and the request's ``Idempotency-Key``. Without an inbox the ``409`` comes first, before
    the body is read, and the header is not looked at, as before the inbox."""
    try:
        session, held = await _session(request, session_id), None
    except _HeldElsewhere as error:
        if not _has_inbox(request):
            raise
        session, held = None, error
    return session, held, _idempotency_key(request) if _has_inbox(request) else None


def _has_inbox(request: Request) -> bool:
    store = _store(request)
    return store is not None and store.supports_inbox


def _message_fields(body: dict[str, Any]) -> tuple[str, Any]:
    _answerable(body, "The message", ("text", "mode"))
    text = body.get("text")
    mode = body.get("mode") or None
    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="'text' must be a string.")
    return text, mode


_REJECTED_STATUS = {"not_accepted": 403, "blocked": 403, "closed": 409, "invalid": 422, "unknown": 404}


@router.post("/sessions/{session_id}/agent_messages")
async def agent_message(request: Request, session_id: str) -> JSONResponse:
    """A message from another agent (:class:`~timbal.core.peers.RemotePeer`):
    ``{"from", "text", "message_id"?, "reply_to"?, "priority"?, "hops"?}``.

    ``from`` is the sender's claim: the route trusts whoever may call this
    server's API (as for user messages). A refusal answers ``{"detail",
    "reason"}`` (:class:`~timbal.core.peers.PeerRejected`): 403 when the
    session's ``accepts`` refuses the sender (``not_accepted``) or its input
    guardrails block the text (``blocked``), 409 ``closed``, 422 ``invalid``.
    The 202 means it survives a restart (a durable session stored it).

    For a session another worker serves: checked as here, and screened here,
    once, by the agent's input guardrails (a block is the same ``403 blocked``;
    what is queued is what they leave, so what a rail keeps out is never stored,
    and the item carries the rails that fired, which the run that takes it
    records), then queued for it: ``202 {"queued": "inbox", "inbox_id"}``. Who
    the recipient ``accepts`` is that worker's: what it refuses there is dropped
    with a log line. A repeat of the same ``message_id`` from the same sender is
    the same queued item. With an ``Idempotency-Key`` (which wins) it goes
    through the store's inbox here too.
    """
    from ..core.peers import PeerRejected

    session, held, key = await _session_or_held(request, session_id)
    body = await _body(request)
    sender, text, hops = _agent_message_fields(body)
    if session is not None and key is None and not await _apply_queued(session):
        # What other workers queued comes first (queued behind it when it could not be taken yet); and a copy that
        # finds its lease gone has let the session go: the request is queued for the process that holds it now.
        session, held = None, _HeldElsewhere(session_id)
    if session is not None and key is None:
        try:
            return await _receive_here(request, session, session_id, body, sender, text, hops)
        except _LetGo:
            held = _HeldElsewhere(session_id)  # let go meanwhile: queued for whoever serves it now
    priority = body.get("priority") or "normal"
    try:
        text, sender, message_id, reply_to = check_agent_message(
            text,
            sender=sender,
            message_id=body.get("message_id"),
            reply_to=body.get("reply_to"),
            priority=priority,
            hops=hops,
        )
    except PeerRejected as e:
        return _refused(e)
    if key is None and message_id is not None:
        key = _agent_message_key(sender, message_id)
    store = _store(request)
    if key is not None and store is not None and store.supports_inbox:
        # A retry of a message queued before is that item, before anything screens it again: screened again, a rail
        # that decides otherwise this time (a model's second opinion, a sampled rail) refused the retry while the
        # message stood, and the sender was told it was not sent. Not one the session here refused (its key is
        # being forgotten): that one is screened again.
        found = await _bounded(store.find_inbox_key(session_id, key), session_id)
        if found is not None and session is not None and session.refused_from_inbox(found[0]):
            # The item under this key is one the session here refused, its key still being forgotten: queued now,
            # the retry would be that item (post_inbox answers a key with its item) and be dropped with it. Taken
            # directly instead, its key aside, as main took every request here.
            if await _apply_queued(session):
                try:
                    return await _receive_here(request, session, session_id, body, sender, text, hops)
                except _LetGo:
                    pass
            held = _HeldElsewhere(session_id)  # let go meanwhile (or a queued item must go first): queued
        elif found is not None:
            answer = {"queued": "inbox", "inbox_id": found[0], "session_id": session_id, "duplicate": True}
            return _json(answer, status_code=202)
    # The id the owner would give it (a message sent without one), given here and carried in the marker: the rails
    # see the envelope it is stored with, as on the direct path. Not the body's ``message_id``, which stays the
    # sender's: an id the sender gave deduplicates and stands as an alias, and this one must do neither. Its key,
    # likewise, is the sender's own id's (none: a retry is a new message).
    envelope_id = None if message_id is not None else f"am_{uuid7(as_type='hex')}"
    try:
        # Screened here, once, with the agent's own rails, before anything is written: on main a message from an
        # agent is screened before anything stores it, and what a rail keeps out (a secret) must not sit in the
        # store, or a backup of it, until the owner takes it. The item carries what they decided (``screened``: the
        # rails that fired, recorded on the run that takes it), and the owner does not screen it again (every rail
        # would run twice, a model's call too). Who it ``accepts`` is the owner's to say.
        peer = {
            "from": sender,
            "message_id": message_id or envelope_id,
            "reply_to": reply_to,
            "priority": priority,
            "hops": max(0, hops),  # (as the session gives its rails)
        }
        agent = _agent(request)
        screened, triggered = await screen_agent_message(agent, text, sender=sender, peer=peer)
        screened = screened.strip()
        if not screened:
            logger.warning("agent_message_blocked", rail="redaction", sender=sender, chars=len(text), emptied=True)
            raise PeerRejected("blocked", "Blocked by the recipient's guardrails: nothing of the message was left.")
        if len(screened) > MAX_SESSION_EVENT_CHARS:
            # A redaction that lengthened it past what an event holds: refused as the direct path refuses it (the
            # owner would refuse the item, and its sender would have been told it was queued).
            raise PeerRejected("invalid", f"A session event is limited to {MAX_SESSION_EVENT_CHARS} characters.")
    except PeerRejected as e:
        return _refused(e)
    # What the checks took (the trimmed text and sender), not the body as it came: that passed the length checks
    # padded with whitespace, and the store would keep it at any size. ``screened`` (beyond the platform's fields):
    # a store that keeps only those drops it, and the owner then screens the item itself.
    item = {"from": sender, "text": screened, "message_id": message_id, "reply_to": reply_to}
    item.update(priority=priority, hops=hops, screened=screened_marker(agent, triggered, envelope_id))
    return await _queue(request, session_id, held, "agent_message", item, key=key)


def _refused(error: Any) -> JSONResponse:
    """A refusal of a message from another agent, as the route answers it: ``{"detail", "reason"}``."""
    return JSONResponse(
        status_code=_REJECTED_STATUS.get(error.reason, 422), content={"detail": str(error), "reason": error.reason}
    )


async def _receive_here(
    request: Request, session: ChatSession, session_id: str, body: dict[str, Any], sender: str, text: str, hops: int
) -> JSONResponse:
    from ..core.peers import PeerRejected, _check_name

    # The message's key in the store, also here: queued before (to another worker, or to this one before a restore,
    # which forgets what the session held in memory), it is that item. Asked only when the session's own dedupe
    # does not know the message (which says how it stands), and never written here: a worker that never queues pays
    # one read, no write. A key whose item the session refused was forgotten (ack_inbox(forget=True)), or is being:
    # the retry is screened again.
    store = _store(request)
    if store is not None and store.supports_inbox:
        try:
            _, known_sender, known_id, _ = check_agent_message(
                text,
                sender=sender,
                message_id=body.get("message_id"),
                reply_to=body.get("reply_to"),
                priority=body.get("priority") or "normal",
                hops=hops,
            )
        except PeerRejected:
            known_id = None  # refused below, as before
        if known_id is not None and session._agent_message(known_sender, known_id) is None:
            key = _agent_message_key(known_sender, known_id)
            found = await _bounded(store.find_inbox_key(session_id, key), session_id)
            if found is not None and not session.refused_from_inbox(found[0]):
                # Answered as that item, the answer its post had (_queue): which event it became is not kept (one
                # with the same text and sender, pending as it was applied, stands for it), so none is named.
                answer = {"queued": "inbox", "inbox_id": found[0], "session_id": session_id, "duplicate": True}
                return _json(answer, status_code=202)
    try:
        receipt = await session.receive_agent_message(
            text,
            sender=sender,
            message_id=body.get("message_id"),
            reply_to=body.get("reply_to"),
            priority=body.get("priority") or "normal",
            hops=hops,
        )
    except PeerRejected as e:
        if e.reason == "closed" and session.handed_off and _has_inbox(request):
            raise _LetGo from e  # closed and kept since the route found it: nothing was posted
        return JSONResponse(
            status_code=_REJECTED_STATUS.get(e.reason, 422), content={"detail": str(e), "reason": e.reason}
        )
    mark = session.mark()
    # A copy of one it has: nothing new to take back if the store fails. A run that started has it once that event
    # (the one it stands for, for a copy) is delivered.
    undo = None if receipt["duplicate"] else (lambda: session.withdraw(receipt["event_id"]))
    # By the name the session keeps (trimmed): the one the request carries may have spaces around it.
    name = _check_name(sender)  # (taken, so a name it accepts)
    event = session._agent_message(name, receipt["message_id"]) if receipt.get("message_id") else None
    await _stored_here(request, session, mark, undo, lambda: event is not None and event.state == "delivered")
    return _json(receipt, status_code=202)


def _agent_message_key(sender: str, message_id: str) -> str:
    """An agent message's idempotency key: its sender and id, which may both hold colons, so the sender's length
    comes first (``support:eu`` + ``7`` and ``support`` + ``eu:7`` are two keys). At most 210 characters. A
    client's ``Idempotency-Key`` cannot take this prefix (_idempotency_key)."""
    return f"{_AGENT_KEY_PREFIX}{len(sender)}:{sender}:{message_id}"


async def _bounded(call: Any, session_id: str) -> Any:
    """A store call a route makes, within the routes' store bound: ``503`` with ``Retry-After`` when it fails
    (the call this is for, a lookup, changes nothing)."""
    timeout = _store_timeout()
    try:
        return await asyncio.wait_for(call, timeout)
    except Exception as e:
        hung = isinstance(e, TimeoutError)
        why = f"The session store did not answer {_within(timeout)}" if hung else f"The session store failed: {e}"
        logger.error("chat_session_inbox_key_failed", session_id=session_id, error=why)
        raise HTTPException(status_code=503, detail=f"{why}. Nothing was accepted: retry.", headers=_RETRY) from e


def _agent_message_fields(body: dict[str, Any]) -> tuple[str, str, int]:
    _answerable(body, "The message", ("from", "text", "message_id", "reply_to", "priority", "hops"))
    sender, text, hops = body.get("from"), body.get("text"), body.get("hops", 0)
    if not isinstance(sender, str) or not isinstance(text, str):
        raise HTTPException(status_code=400, detail="'from' and 'text' must be strings.")
    if not isinstance(hops, int) or isinstance(hops, bool):
        raise HTTPException(status_code=400, detail="'hops' must be an integer.")
    for name in ("message_id", "reply_to"):
        if body.get(name) is not None and not isinstance(body[name], str):
            raise HTTPException(status_code=400, detail=f"{name!r} must be a string.")
    return sender, text, hops


@router.post("/sessions/{session_id}/wake")
async def wake_session(request: Request, session_id: str) -> JSONResponse:
    """Start a turn for the application: ``{"text", "key"?, "tool_policy"?, "silent_ok"?, "trigger"?}``.

    ``tool_policy`` defaults to ``"read_only"``; ``null`` gives the turn every
    tool, a list of names only those. The wake runs once the user has nothing
    pending, as a turn of its own, and may stay silent. ``trigger`` (an object)
    is merged into the turn's root ``metadata.trigger`` (a routine fire's ids).

    For a session another worker serves: checked as the session would check it,
    then queued for it (``202 {"queued": "inbox", "inbox_id"}``). With an
    ``Idempotency-Key`` it goes through the store's inbox here too.
    """
    session, held, key = await _session_or_held(request, session_id)
    body = await _body(request)
    text, policy, trigger = _wake_fields(body)
    try:
        whole = _wake_item(body, text, policy, trigger)  # (the item the inbox would get, to measure)
    except (ValueError, TypeError):
        whole = None  # refused below, either way it goes
    if whole is not None:
        key = _taken_here_whole(session, key, whole)
    if session is not None and key is None and not await _apply_queued(session):
        # What other workers queued comes first (queued behind it when it could not be taken yet); and a copy that
        # finds its lease gone has let the session go: the request is queued for the process that holds it now.
        session, held = None, _HeldElsewhere(session_id)
    if session is not None and key is None:
        try:
            return await _wake_here(request, session, body, text, policy, trigger)
        except _LetGo:
            held = _HeldElsewhere(session_id)  # let go meanwhile: queued for whoever serves it now
    try:
        item = _wake_item(body, text, policy, trigger)
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return await _queue(request, session_id, held, "wake", item, key=key)


def _wake_item(body: dict[str, Any], text: Any, policy: Any, trigger: Any) -> dict[str, Any]:
    """The wake as the inbox holds it: what :func:`check_wake` took (trimmed text and key, the trigger as JSON gives
    it back), not the body as it came. Raises what it raises."""
    text, wake_key, _, trigger = check_wake(text, key=body.get("key"), tool_policy=policy, trigger=trigger)
    return {
        "text": text,
        "key": wake_key,
        "tool_policy": policy,
        "silent_ok": bool(body.get("silent_ok", True)),
        "trigger": trigger,
    }


async def _wake_here(
    request: Request, session: ChatSession, body: dict[str, Any], text: str, policy: Any, trigger: Any
) -> JSONResponse:
    try:
        wake_id = session.wake(
            text,
            key=body.get("key"),
            tool_policy=policy,
            silent_ok=bool(body.get("silent_ok", True)),
            trigger=trigger,
        )
    except (ValueError, TypeError) as e:
        # TypeError: a trigger a durable session cannot store (the body parser lets NaN through).
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        if session.handed_off and _has_inbox(request):
            raise _LetGo from e  # closed and kept since the route found it: nothing was queued
        raise HTTPException(status_code=409, detail=str(e)) from e
    await _stored_here(request, session, session.mark(), lambda: session.withdraw(wake_id))
    return _json({"wake_id": wake_id, "busy": session.busy}, status_code=202)


def _wake_fields(body: dict[str, Any]) -> tuple[str, Any, Any]:
    _answerable(body, "The wake", ("text", "key", "tool_policy", "trigger"))  # (silent_ok: made a bool)
    text = body.get("text")
    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="'text' must be a string.")
    if body.get("key") is not None and not isinstance(body["key"], str):
        raise HTTPException(status_code=400, detail="'key' must be a string or null.")
    policy = body.get("tool_policy", "read_only")
    if policy is not None and not (policy == "read_only" or isinstance(policy, list)):
        raise HTTPException(status_code=400, detail="'tool_policy' must be 'read_only', a list of tool names, or null.")
    trigger = body.get("trigger")
    if trigger is not None and not isinstance(trigger, dict):
        raise HTTPException(status_code=400, detail="'trigger' must be an object.")
    return text, policy, trigger


@router.post("/sessions/{session_id}/interrupt")
async def interrupt_session(request: Request, session_id: str) -> JSONResponse:
    session = await _session(request, session_id)
    interrupted = session.interrupt()
    if interrupted:
        await _stored(
            session,
            session.mark(),
            taken="The session was interrupted, but its state could not be stored: it would not survive a restart.",
        )
    return _json({"interrupted": interrupted})


@router.post("/sessions/{session_id}/resume")
async def resume_session(request: Request, session_id: str) -> JSONResponse:
    """Answer a parked turn: ``{"resume": {approval_id: true | {...}, interaction_id: value}}``."""
    session = await _session(request, session_id)
    body = await _body(request)
    values = body.get("resume")
    if not isinstance(values, dict) or not values:
        raise HTTPException(status_code=400, detail="'resume' must be a non-empty object.")
    if not _answers_carried(values, session.awaited_approvals()):
        raise HTTPException(
            status_code=400,
            detail="The answers cannot be stored or sent back: no lone surrogate, and no NaN or Infinity in an "
            "approval's metadata.",
        )
    try:
        session.resume(values)
    except TypeError as e:
        # An answer the session store cannot hold (the body parser lets NaN and Infinity through).
        raise HTTPException(status_code=400, detail=str(e)) from e
    except (RuntimeError, ValueError) as e:
        # Not waiting for an answer (yet), or an id already answered differently.
        raise HTTPException(status_code=409, detail=str(e)) from e
    await _stored(session, session.mark(), lambda: session.withdraw_answers(values))
    return _json({"resumed": True}, status_code=202)


@router.get("/sessions/{session_id}/log")
async def session_log(
    request: Request, session_id: str, after: int = 0, limit: int = 500, wait_ms: int = 0
) -> JSONResponse:
    """The session's log as JSON pages, for clients without SSE (mirrors ``/runs/{run_id}/events``).

    ``after`` is the last ``seq`` seen; ``wait_ms`` (up to 30000) long-polls
    while nothing is past it. ``gapped`` means entries past ``after`` were
    dropped: continue from ``next_cursor``. ``closed``: the session ended.
    """
    session = await _session(request, session_id, allow_closed=True)
    log = session.log
    limit = max(1, min(limit, 2000))
    if wait_ms > 0 and log.cursor_end <= after and not session.closed:
        await log.wait(after, min(wait_ms, 30_000) / 1000)
    events, next_cursor, gapped = log.read(after, limit)
    if gapped:
        events, next_cursor, _ = log.read(log.forgotten_through, limit)
    first = next_cursor - len(events) + 1
    return _json(
        {
            "session_id": session_id,
            "events": [{"seq": first + i, "data": _jsonable(item)} for i, item in enumerate(events)],
            "next_cursor": next_cursor,
            "gapped": gapped,
            "closed": session.closed,
        }
    )


@router.get("/sessions/{session_id}/events")
async def session_events(request: Request, session_id: str, after: int = 0) -> StreamingResponse:
    """The session's log as SSE, from cursor ``after`` (or ``Last-Event-ID``), live until it closes.

    Each ``data:`` is one event of a turn, or a ``{"type": "SESSION", ...}``
    record. ``id:`` is the cursor to reconnect with. ``event: gapped`` means
    the ring dropped entries past the cursor; the stream goes on from the
    oldest one it still holds.
    """
    session = await _session(request, session_id, allow_closed=True)
    last_event_id = request.headers.get("last-event-id")
    if last_event_id and last_event_id.isdigit():
        after = max(after, int(last_event_id))

    async def stream() -> AsyncGenerator[str, None]:
        items = session.events(after, numbered=True).__aiter__()
        pending: asyncio.Task | None = None
        try:
            while True:
                if pending is None:
                    pending = asyncio.ensure_future(items.__anext__())
                done, _ = await asyncio.wait({pending}, timeout=KEEPALIVE_S)
                if not done:
                    yield ": keepalive\n\n"
                    continue
                task, pending = pending, None
                try:
                    seq, item = task.result()
                except StopAsyncIteration:
                    return
                if item is BACKGROUND_LOG_GAPPED:
                    yield f"event: gapped\ndata: {json.dumps({'next_cursor': seq})}\n\n"
                    continue
                yield f"id: {seq}\ndata: {json.dumps(_jsonable(item), default=str)}\n\n"
        finally:
            if pending is not None:
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending
            with contextlib.suppress(Exception):
                await items.aclose()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
