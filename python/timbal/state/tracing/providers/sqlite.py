import asyncio
import json
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_core import from_json

try:
    from typing import override
except ImportError:
    from typing_extensions import override

from ....utils.serialization import compact_json_bytes
from ..trace import Trace
from .base import TracingProvider

if TYPE_CHECKING:
    from ...context import RunContext


def _load_span(raw: str) -> dict[str, Any]:
    # As in the platform provider, cache repeated keys without interning
    # message bodies. Older traces can exceed the native decoder's depth.
    try:
        return from_json(raw, cache_strings="keys")
    except ValueError:
        return json.loads(raw)


class _Writes:
    """The writes of one run that are on their way to a file, in the order their snapshots were taken.

    Kept from the first of them until the last is over (committed, failed, found older than what is stored,
    or dropped before a worker took it), also once its caller has been cancelled: while one of them can still
    commit, a later save of the run has to be able to tell which of the two is newer. With none left there is
    nothing to order, and the run's next save starts another.
    """

    __slots__ = ("pending", "snapshots", "committed")

    def __init__(self) -> None:
        self.pending = 0  # not over yet
        self.snapshots = 0  # the number of the latest one taken
        self.committed = 0  # the newest one stored


class _FileOrder:
    """What orders the writes of runs to one file, shared by every connection to it (``NORMAL`` and ``FULL``
    providers on one file get a connection each).

    ``writing``: per run with a write on its way, its ``_Writes``. ``lock``: held while a snapshot is numbered,
    for a few statements; re-entrant, since a save left suspended when its loop was closed is closed by the
    garbage collector, whose cleanup asks for it on whatever thread is allocating, one that holds it included.
    ``commit``: held from the comparison with what is stored to the end of the commit, on any connection to the
    file.
    """

    __slots__ = ("commit", "lock", "writing")

    def __init__(self) -> None:
        self.writing: dict[str, _Writes] = {}
        self.lock = threading.RLock()
        self.commit = threading.Lock()


class _Database:
    """One connection per database file, shared by every configured provider on it.

    Access is serialized here because SQLite has one writer at a time. Trace reads,
    saves and approvals use worker threads. A synchronous suspend() claims an
    answer on the calling thread before returning it to the handler.
    """

    def __init__(self, path: Path | str, synchronous: str, order: _FileOrder | None = None) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(f"PRAGMA synchronous={synchronous}")
        _ensure_schema(self.conn)
        # Which file this is a connection to: the path can come to name another one (see alive()).
        self._file = self._file_at_path()
        # Per run: which spans are finished and committed to this file (not rewritten until the root ends),
        # and the order spans were first seen. Kept per connection: a file recreated after being deleted
        # holds none of them. Bounded: a run whose process died never ends.
        self.runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # Per run with a write on its way: what orders them (_Writes). Not in ``runs``: that cache lets go
        # of a run however many of its writes are still out, and one parked on its worker meanwhile would
        # then be compared with nothing. Bounded by the writes in flight. Shared by every connection to the
        # file (_FileOrder). The lock covers numbering and cleanup. Reads and redaction run outside it.
        self.order = _FileOrder() if order is None else order
        self.writing = self.order.writing
        self.writing_lock = self.order.lock

    def _file_at_path(self) -> tuple[int, int] | None:
        return _file_at(self.path)

    def alive(self) -> bool:
        """Whether the path still names the file this connection opened.

        Not just whether a file is there: one deleted and written again (by another connection, by a
        restore) is a different file, and this connection would go on writing to the one that is gone.
        """
        return self.names(self.path)

    def names(self, path: Path | str) -> bool:
        """Whether ``path`` names the file this connection opened, as :meth:`alive` asks of its own path."""
        return self._file is not None and _file_at(path) == self._file

    def run_state(self, run_id: str) -> dict[str, Any]:
        state = self.runs.get(run_id)
        if state is None:
            state = self.runs[run_id] = {"stored": set(), "seq": {}}
            while len(self.runs) > _RUN_STATE_MAX:
                self.runs.popitem(last=False)
        else:
            self.runs.move_to_end(run_id)
        return state


def _file_at(path: Path | str) -> tuple[int, int] | None:
    """The file ``path`` names now (its device and inode), or None when there is none."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    return (found.st_dev, found.st_ino)


# Per spelling of a path, as given (relative, through a link, in another case, with a trailing slash): the spelling
# as a path (``str(Path(spelling))``, which drops that slash, for a stat) and Path.resolve()'s answer, which
# database() keys its connection by and opens it by. Resolving reads the file system, a call per component and a
# stat, and on Windows it opens the file (~250 us); every store and trace call asks for its database. Made once
# per spelling, and again whenever the spelling no longer names the file of the connection the remembered key has
# (the working directory changed under a relative path, a link was moved, the file was deleted): one stat per call,
# which database() made anyway to tell a file deleted and written again. A spelling a stat cannot follow (through
# a directory that is not there and back out of it, ``missing/../traces.db``, which SQLite and Path.resolve() both
# read as ``traces.db``) is resolved on every call, as before. A remembered key can outlive the path it was
# (a directory renamed with the file in it): the connection under it is still to the file the name names, which
# is all a connection needs; the path's own key then gets a second connection to that file, sharing its
# _FileOrder, as two synchronous modes or two cases of one path do. Not for chat_store._store_thread(), which
# resolves on every call: a store's calls are ordered by the path's key when the call is made, and no stat tells
# that a path came to resolve elsewhere while the file stayed the same. Plain data, so a forked child keeps it;
# thread safe as a dict.
_RESOLVED: dict[str, tuple[str, str]] = {}
_RESOLVED_MAX = 4096  # spellings; past it they are all resolved again


def _resolve(spelling: str) -> tuple[str, str]:
    target = Path(spelling)
    found = (str(target), str(target.resolve()))
    if len(_RESOLVED) >= _RESOLVED_MAX:
        _RESOLVED.clear()
    _RESOLVED[spelling] = found
    return found


def _in_memory(spelling: str) -> bool:
    """Whether SQLite opens ``spelling`` as a database in memory: ``:memory:``, or a ``file:`` URI whose path is
    ``:memory:`` or that asks for ``mode=memory`` (on a build that reads URIs). SQLite's own checks are exact and
    case-sensitive."""
    if spelling == ":memory:":
        return True
    if not spelling.startswith("file:"):
        return False
    path, _, query = spelling[len("file:") :].partition("?")
    return path == ":memory:" or "mode=memory" in query.partition("#")[0].split("&")


def refuse_in_memory(path: Path | str) -> None:
    """Raise ``ValueError`` for a database SQLite keeps in memory (``:memory:``, ``file::memory:``, a URI with
    ``mode=memory``).

    This process keeps one connection per database file and checks it against the file on every call. A database
    in memory has no file, so every call would open a new, empty one, and whatever was written would be lost.
    Traces and sessions kept in memory are InMemoryTracingProvider's and InMemoryChatSessionStore's.
    """
    spelling = os.fspath(path)
    if _in_memory(spelling):
        raise ValueError(
            f"{spelling!r} is a SQLite database in memory, which would be opened again, empty, on every call: "
            "use InMemoryTracingProvider or InMemoryChatSessionStore to keep traces or sessions in memory"
        )


def _sqlite_name(spelling: str) -> bool:
    """Whether SQLite may give ``spelling`` a meaning of its own instead of a file's: a name that starts with
    ``file:``, which a build that reads URIs takes for one. Such a name is opened as given: resolved, it is an
    ordinary file of that name in the working directory. (A database in memory never gets this far.)"""
    return spelling.startswith("file:")


def _registered(spelling: str, mode: str) -> tuple[str, "_Database | None", bool]:
    """For a spelling of a path: the registry key (its resolved path), the connection registered under that key
    in ``mode`` (None when there is none), and whether that connection is to the file the spelling names now,
    which is the stat a call costs.

    A remembered key is used only while the spelling names that connection's file. Otherwise the spelling is
    resolved again, as it was on every call before, and the connection is checked against the resolved path,
    which is the path it was opened by: whatever the spelling names now is what the caller gets, and a path that
    came to name another file is never answered with the old file's connection. The registry is read without its
    lock (one dict lookup), so a thread that holds it while it opens another file holds up nothing here.
    """
    known = _RESOLVED.get(spelling)
    if known is not None:
        name, key = known
        db = _DATABASES.get((key, mode))
        if db is not None and db.names(name):
            return key, db, True
    _, key = _resolve(spelling)
    db = _DATABASES.get((key, mode))
    return key, db, db is not None and db.names(key)


_DATABASES: dict[tuple[str, str], _Database] = {}
# Per file (device and inode, which every name of the file shares: case-insensitive paths, links): what orders its
# writes, whichever connection makes them. Under _DATABASES_LOCK.
_ORDERS: dict[Any, _FileOrder] = {}
_DATABASES_LOCK = threading.Lock()
_RUN_STATE_MAX = 2048
# The parent's connections, in a forked child: kept referenced so that they are never closed there.
_INHERITED_AFTER_FORK: list[_Database] = []


def _close_databases(path: Path | str) -> int:
    """Release cached connections at or under a temporary path once its callers have finished."""
    root = Path(path).resolve()
    with _DATABASES_LOCK:
        keys = [key for key in _DATABASES if Path(key[0]).is_relative_to(root)]
        closing = [_DATABASES.pop(key) for key in keys]
    for db in closing:
        with db.lock:
            db.conn.close()
    return len(closing)


def _forget_databases_after_fork() -> None:
    """In a forked child (a server that opened a file and then forked its workers): open again.

    A connection shared across a fork is two processes on one connection's file locks and WAL index, which
    SQLite does not support (lock errors, a corrupted WAL). And a lock a parent thread held at the fork,
    the registry's or a connection's, stays held in the child with nobody left to let go of it.

    The inherited connections are not closed: closing one here would let go of the file locks the parent
    holds through it. They are kept referenced instead, so that collecting them never closes them either.
    """
    global _DATABASES_LOCK
    _INHERITED_AFTER_FORK.extend(_DATABASES.values())
    _DATABASES.clear()
    _ORDERS.clear()  # its locks may be held by a parent thread
    _DATABASES_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_databases_after_fork)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id    TEXT    PRIMARY KEY,
            parent_id TEXT,
            spans     TEXT    NOT NULL,
            stored_at INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_parent_id ON runs (parent_id)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS spans (
            run_id  TEXT    NOT NULL,
            call_id TEXT    NOT NULL,
            seq     INTEGER NOT NULL,
            span    TEXT    NOT NULL,
            PRIMARY KEY (run_id, call_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_claims (
            parent_id         TEXT    NOT NULL,
            approval_id       TEXT    NOT NULL,
            claimed_by_run_id TEXT    NOT NULL,
            claimed_at        INTEGER NOT NULL,
            PRIMARY KEY (parent_id, approval_id)
        )
    """)
    # Durable chat sessions (timbal.state.chat_store.SqliteChatSessionStore): one mutable row per session.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id  TEXT    PRIMARY KEY,
            agent       TEXT    NOT NULL,
            snapshot    TEXT    NOT NULL,
            version     INTEGER NOT NULL,
            lease_owner TEXT,
            lease_until REAL,
            updated_at  INTEGER NOT NULL,
            has_work    INTEGER
        )
    """)
    # has_work: 1 when the session would run something without a client asking (SessionSnapshot.has_work),
    # 0 when not, written with every save. NULL only in a row from before the column, until it is written
    # again. Startup asks for the sessions with work: idle ones stay in the table until deleted and soon
    # outnumber them, so that question is answered from an index over the rows that are not 0.
    if "has_work" not in {column[1] for column in conn.execute("PRAGMA table_info(chat_sessions)")}:
        try:
            conn.execute("ALTER TABLE chat_sessions ADD COLUMN has_work INTEGER")
        except sqlite3.OperationalError:
            # Another process opening the file added it first.
            if "has_work" not in {column[1] for column in conn.execute("PRAGMA table_info(chat_sessions)")}:
                raise
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_work ON chat_sessions (session_id) WHERE has_work IS NOT 0"
    )
    # A chat session's inbox (SqliteChatSessionStore.post_inbox): work another process took for a session this
    # file's lease owner serves. An item waits until acked (acked_at NULL); one posted with an idempotency key
    # then stays as its key alone, body emptied, for a day. Read in rowid order, oldest first.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_inbox (
            id              TEXT    PRIMARY KEY,
            session_id      TEXT    NOT NULL,
            kind            TEXT    NOT NULL,
            body            TEXT    NOT NULL,
            idempotency_key TEXT,
            posted_at       REAL    NOT NULL,
            acked_at        REAL
        )
    """)
    # The waiting items, by session: what pulls, counts and the startup listing read (the keys kept after an ack
    # are not in it).
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_inbox_waiting ON chat_inbox (session_id) WHERE acked_at IS NULL")
    # A session's rows, acked or not: its old keys go on each ack (in the write's transaction), and all of them with
    # its close or delete. Without it those scanned every session's rows. The session alone: with acked_at in it the
    # planner took it for the sessions with items waiting (the inbox watch's poll, every quarter of a second) and
    # walked every row, a day of acked keys included, instead of the partial index of waiting ones.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_inbox_by_session ON chat_inbox (session_id)")
    # A session's acked keys by their age: the cleanup on each ack seeks the expired ones instead of visiting every
    # key the session keeps (a day of them, on a busy one). Partial, so the queries for waiting items cannot take it.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_inbox_acked ON chat_inbox (session_id, acked_at) WHERE acked_at IS NOT NULL"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_inbox_key ON chat_inbox (session_id, idempotency_key) "
        "WHERE idempotency_key IS NOT NULL"
    )
    conn.commit()


def database(path: Path | str, synchronous: str = "NORMAL") -> _Database:
    """The process's one connection to the SQLite file at ``path`` (created with the schema if absent)."""
    mode = synchronous.upper()
    if mode not in ("NORMAL", "FULL"):
        raise ValueError(f"synchronous must be 'NORMAL' or 'FULL', got {synchronous!r}")
    # The connection under the path's key, while the path names its file (a file deleted and written again is
    # another file: don't write to the old inode).
    spelling = os.fspath(path)
    refuse_in_memory(spelling)
    resolved_path, db, names_it = _registered(spelling, mode)
    if names_it:
        return db
    key = (resolved_path, mode)
    # Opened by its resolved path, which every spelling of the path shares and a stat can follow (SQLite would
    # open ``missing/../traces.db`` as ``traces.db``, where a stat of that spelling fails): the connection, the
    # file it is to (``_file``, which finds the file's _FileOrder) and alive() go by one path. A ``file:`` URI is
    # opened as given, as it always was: SQLite may read it as a URI, which names no file to resolve to.
    # Outside the registry's lock, which every database of the process goes through: a file that cannot be
    # opened now (a stalled mount) holds up its own callers, not those of every other file.
    opened = _Database(spelling if _sqlite_name(spelling) else Path(resolved_path), mode)
    ident = opened._file if opened._file is not None else key[0]
    with _DATABASES_LOCK:
        order = _ORDERS.get(ident)
        if order is None:
            order = _ORDERS[ident] = _FileOrder()
    opened.order, opened.writing, opened.writing_lock = order, order.writing, order.lock
    stale = db  # what this call found under the key, not to the file at the path
    while True:
        with _DATABASES_LOCK:
            current = _DATABASES.get(key)
            if current is None or current is stale:
                _DATABASES[key] = opened
                return opened
        # Another thread opened it meanwhile: one connection per file, theirs. Only while theirs is still to
        # the file at the path: one that went stale since (the file deleted under it) is replaced by this
        # one, as a stale one always is. Checked, and this one closed, outside the registry's lock, which
        # every file's callers take: a stat or a close that is slow holds up only this file's.
        if current.names(resolved_path):
            opened.conn.close()
            return current
        stale = current


class _Snapshot:
    """One position per save. A copied trace keeps its position across retries of the same put."""

    __slots__ = ("provider", "db", "run_id", "writes", "number", "closed", "superseded")

    def __init__(self, provider: type["SqliteTracingProvider"], run_id: str) -> None:
        self.provider, self.run_id = provider, run_id
        self.db = db = provider._db()
        self.closed = self.superseded = False
        with db.writing_lock:
            writes = db.writing.get(run_id)
            if writes is None:
                writes = db.writing[run_id] = _Writes()
            writes.pending += 1
            self.writes = writes
            self.number = writes.snapshots = writes.snapshots + 1

    def finish(self) -> None:
        """Release under the file's writing_lock."""
        self.writes.pending -= 1
        if not self.writes.pending and self.db.writing.get(self.run_id) is self.writes:
            del self.db.writing[self.run_id]


# A subclass may delegate _store in a shielded task or retry it. The task inherits the same
# snapshot object, so neither the order nor the outcome depends on the wrapper's return value.
_saving: ContextVar[_Snapshot | None] = ContextVar("sqlite_saving", default=None)


class SqliteTracingProvider(TracingProvider):
    """SQLite tracing provider — local, persistent, and performant.

    Stores one row per span, so a save writes what changed since the last one
    instead of the whole run: the spans not yet stored finished, plus every span
    once the root has ended (a background child's late output lands then).
    One connection per file, WAL, ``synchronous=NORMAL`` by default: a commit
    survives the process crashing or being killed, not a power cut or kernel
    panic (``synchronous="FULL"`` for that, ~10x slower per save). Single
    process; several workers on one file serialize on SQLite's one writer.

    Configure via the base-class ``configured()`` method::

        provider = SqliteTracingProvider.configured(path=Path("traces.db"))
        agent = Agent(name="my_agent", model=..., tracing_provider=provider)

    Class-level attributes:

    - ``_path`` (Path | None): database file. Created on first write if absent.
    - ``synchronous`` (str): ``"NORMAL"`` (default) or ``"FULL"``.

    Uses only the stdlib ``sqlite3`` module — no extra dependencies.

    Schema::

        runs (run_id PRIMARY KEY, parent_id, spans, stored_at)
            -- spans: the whole trace as a JSON array once the run has ended
            -- ('' while it runs); earlier versions wrote it on every save
        spans (run_id, call_id, seq, span, PRIMARY KEY (run_id, call_id))
        approval_claims (parent_id, approval_id, claimed_by_run_id, claimed_at)
    """

    _path: Path | None = None
    synchronous: str = "NORMAL"

    @classmethod
    @override
    def configured(cls, **kwargs: Any) -> type[TracingProvider]:
        """See base class. A database in memory is refused here, when it is configured (``refuse_in_memory``)."""
        provider = super().configured(**kwargs)
        path = getattr(provider, "_path", None)
        if path is not None:
            refuse_in_memory(path)
        return provider

    @classmethod
    def _db(cls) -> _Database:
        if cls._path is None:
            raise RuntimeError(
                "SqliteTracingProvider._path is not set. "
                "Use SqliteTracingProvider.configured(path=Path(...)) to create a configured provider."
            )
        return database(cls._path, cls.synchronous)

    @classmethod
    @override
    async def get(cls, run_context: "RunContext") -> Trace | None:
        """Retrieve the parent run's trace (indexed lookups on ``run_id``).

        Returns None if the database does not exist or no matching record is found.
        """
        try:
            return await cls.get_strict(run_context)
        except (OSError, sqlite3.Error, json.JSONDecodeError, ValueError):
            return None

    @classmethod
    @override
    async def get_strict(cls, run_context: "RunContext") -> Trace | None:
        """See base class: database and decoding errors raise."""
        if cls._path is None:
            return None
        try:
            # Not Path.exists(): it reads a failed stat (a permission error) as "no database". Checked at all
            # because connecting would create one.
            Path(cls._path).stat()
        except FileNotFoundError:
            return None
        parent_id = run_context.parent_id
        if parent_id is None:
            return None

        def _query() -> tuple[list[str], str, str | None] | None:
            db = cls._db()
            with db.lock:
                # New runs have individual spans and may also have a large, older
                # full trace. Fetch only the authoritative copy in one snapshot.
                rows = db.conn.execute(
                    """
                    SELECT r.parent_id, s.seq, COALESCE(s.span, r.spans)
                    FROM runs AS r LEFT JOIN spans AS s ON s.run_id = r.run_id
                    WHERE r.run_id = ?
                    """,
                    (str(parent_id),),
                ).fetchall()
            if not rows:
                return None
            grandparent, seq, first = rows[0]
            if seq is None:
                return [], first, grandparent
            # Sort references outside the database lock. ORDER BY builds a temporary
            # B-tree containing the full JSON histories for these few spans.
            rows.sort(key=lambda row: row[1])
            return [span for _, _, span in rows], "", grandparent

        found = await asyncio.to_thread(_query)
        if found is None:
            return None
        read = run_context if isinstance(run_context, _ParentRead) else None
        if read is not None and found == read.rows:
            return read.trace
        spans, legacy, grandparent = found
        if not spans and not legacy:
            return None
        trace = Trace([_load_span(span) for span in spans] if spans else json.loads(legacy), parent_id=grandparent)
        if read is not None:
            read.rows, read.trace = found, trace
        return trace

    @classmethod
    @override
    async def claim_approval(cls, parent_id: str | None, approval_id: str, run_id: str) -> bool:
        """Atomically claim ``(parent_id, approval_id)``.

        SQLite enforces the single-consumer invariant with a unique primary
        key. ``INSERT OR IGNORE`` makes duplicate workers race safely: one row
        wins, every other worker observes the existing claimant and stops
        before executing the gated handler.
        """
        if parent_id is None:
            return True
        return await asyncio.to_thread(cls._claim, parent_id, approval_id, run_id)

    @classmethod
    @override
    def claim_interaction(cls, parent_id: str, interaction_id: str, run_id: str) -> bool:
        return cls._claim(parent_id, f"interaction:{interaction_id}", run_id)

    @classmethod
    def _claim(cls, parent_id: str, approval_id: str, run_id: str) -> bool:
        db = cls._db()
        with db.lock:
            with db.conn:  # committed, or rolled back on error: the shared connection never stays mid-transaction
                cursor = db.conn.execute(
                    """
                    INSERT OR IGNORE INTO approval_claims
                        (parent_id, approval_id, claimed_by_run_id, claimed_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (str(parent_id), approval_id, run_id, int(time.time() * 1000)),
                )
            if cursor.rowcount == 1:
                return True
            row = db.conn.execute(
                "SELECT claimed_by_run_id FROM approval_claims WHERE parent_id = ? AND approval_id = ?",
                (str(parent_id), approval_id),
            ).fetchone()
        return bool(row and row[0] == run_id)

    @classmethod
    @override
    async def put(cls, run_context: "RunContext") -> None:
        """Number before copying and export only if the save was not superseded."""
        needs_view = cls._trace_redactor is not None or getattr(run_context._trace, "_has_span_views", False)
        # A new put in a child task must replace any reservation inherited from its caller.
        if not needs_view and not cls._exporters and _saving.get() is None:
            await cls._store(run_context)
            return

        # Keep the number until the wrapper returns, including between failed attempts.
        snapshot = _Snapshot(cls, str(run_context.id))
        token = _saving.set(snapshot)
        try:
            await super().put(run_context)
        finally:
            with snapshot.db.writing_lock:
                snapshot.closed = True
                snapshot.finish()
            try:
                _saving.reset(token)
            except ValueError:
                # An abandoned coroutine can be closed from another context. Nothing was set there.
                pass

    @staticmethod
    def _skip_export() -> bool:
        saving = _saving.get()
        return saving is not None and saving.superseded

    @classmethod
    @override
    async def _store(cls, run_context: "RunContext") -> None:
        """Store the spans that changed since the previous save."""
        run_id = str(run_context.id)
        snapshot = _saving.get()
        if snapshot is None or snapshot.provider is not cls or snapshot.run_id != run_id:
            snapshot = _Snapshot(cls, run_id)
        else:
            with snapshot.db.writing_lock:
                if snapshot.closed:
                    return  # the caller was cancelled before this task started
                snapshot.writes.pending += 1  # this attempt's worker can outlive put
        db, writes = snapshot.db, snapshot.writes
        try:
            parent_id = str(run_context.parent_id) if run_context.parent_id else None
            spans = run_context._trace.as_records()
            root = next((span for span in spans if span.parent_call_id is None), None)
            ended = root is not None and root.t1 is not None
            state = db.run_state(run_id)
            order: dict[str, int] = state["seq"]
            rows = []
            finished = []
            for span in spans:
                seq = order.setdefault(span.call_id, len(order))
                if not ended and span.call_id in state["stored"]:
                    continue
                record = span.model_dump()
                encoded = compact_json_bytes(record)
                body = encoded.decode() if encoded is not None else json.dumps(record, default=str)
                rows.append((run_id, span.call_id, seq, body))
                if span.t1 is not None:
                    finished.append(span.call_id)
        except BaseException:
            with db.writing_lock:
                snapshot.finish()
            raise
        stored_at = int(time.time() * 1000)
        # An ended run also gets the whole trace in runs.spans, as before: one write per run
        # keeps readers of that column working. While it runs, only its span rows are current.
        blob = "[" + ",".join(row[3] for row in rows) + "]" if ended else ""
        began = dropped = False

        def _write() -> None:
            nonlocal began
            with db.writing_lock:
                if dropped:
                    return
                began = True
            try:
                # This connection's lock, then the file's commit lock: another connection to the file (a provider
                # with the other ``synchronous``) compares and commits the same runs. Nothing holds the commit lock
                # while it asks for a connection's, so the two cannot wait for each other.
                with db.lock, db.order.commit:
                    if writes.committed > snapshot.number:
                        # A newer snapshot of this run is stored. It holds everything this one does (each
                        # span as it was then or later; a span this one has and that one left out was
                        # finished and stored before), so this one would only take the run back: the root's
                        # end over the late output of background work, or a run still going over one that
                        # ended.
                        snapshot.superseded = True
                        return
                    with db.conn:  # one transaction: committed whole, or rolled back on any error
                        db.conn.execute(
                            """
                            INSERT INTO runs (run_id, parent_id, spans, stored_at) VALUES (?, ?, ?, ?)
                            ON CONFLICT (run_id) DO UPDATE SET parent_id = excluded.parent_id,
                                spans = excluded.spans, stored_at = excluded.stored_at
                            """,
                            (run_id, parent_id, blob, stored_at),
                        )
                        db.conn.executemany(
                            "INSERT OR REPLACE INTO spans (run_id, call_id, seq, span) VALUES (?, ?, ?, ?)", rows
                        )
                    writes.committed = snapshot.number
            finally:
                with db.writing_lock:
                    snapshot.finish()

        try:
            await asyncio.to_thread(_write)
        except BaseException:
            # The caller was cancelled, or the write never reached a worker. One a worker has begun goes on
            # and stays counted until it is over. One it has not begun is dropped here: what orders the run's
            # writes is kept until each is over, and nothing says when a worker would get to this one.
            with db.writing_lock:
                if not began:
                    dropped = True
                    snapshot.finish()
            raise
        if snapshot.superseded:
            return
        # Only once committed: a save that failed leaves them for the next one to write.
        if ended:
            # Later saves (background work outliving the root) rewrite everything again.
            state["stored"].clear()
        else:
            state["stored"].update(finished)


_GET = SqliteTracingProvider.get.__func__
_STRICT = SqliteTracingProvider.get_strict.__func__


class _ParentRead:
    """A private lookup for chat startup. SQLite needs only the requested parent ID.

    The parking check and session loader can inspect one decoded trace before history takes it.
    Each still reads current rows, including the chain pointer. A timestamp could miss late spans
    or two writes in one millisecond. Normal provider calls always get independent traces.
    """

    __slots__ = ("parent_id", "provider", "rows", "trace")

    def __init__(self, provider: type[SqliteTracingProvider], parent_id: str) -> None:
        self.provider, self.parent_id = provider, parent_id
        self.rows: tuple[list[str], str, str | None] | None = None
        self.trace: Trace | None = None

    @staticmethod
    def supported(provider: Any) -> bool:
        # Overridden readers may depend on the complete RunContext or return a projection.
        return (
            isinstance(provider, type)
            and issubclass(provider, SqliteTracingProvider)
            and getattr(provider.get, "__func__", None) is _GET
            and getattr(provider.get_strict, "__func__", None) is _STRICT
        )

    def matches(self, context: "RunContext") -> bool:
        return (
            self.parent_id == context.parent_id
            and self.provider is context._tracing_provider
            and self.supported(self.provider)
        )
