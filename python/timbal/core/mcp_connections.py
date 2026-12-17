"""Per-run platform connections. Only the run's loop may borrow or retire a live connection.

Every pooled connection has one close task. Run completion, idle expiry, credential rotation and
explicit close all use the same retirement path. The last borrower closes a retired connection.
"""

import asyncio
import contextlib
import functools
from abc import abstractmethod
from collections.abc import Awaitable
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import PrivateAttr

from .tool_set import ToolSet

if TYPE_CHECKING:
    from .mcp import MCPServer

logger = structlog.get_logger("timbal.core.mcp")

# A run's platform connection outlives its last call this long (background children after the run's end).
_RUN_CONNECTION_IDLE_S = 60.0
# The run's end waits this long at most for its connections to close (a session's teardown has no bound of its own:
# a platform that never answers it would hold the run past its ``timeout``); the closes go on past it.
_RUN_END_CLOSE_S = 10.0

# What close() and a run's end say when what they would close belongs to another event loop: how to close it there.
_CLOSE_ON_OWNER = (
    "Call close() on the loop that owns the connection: runner.run(server.close()) for an asyncio.Runner, or "
    "asyncio.run_coroutine_threadsafe(server.close(), loop).result() for a loop running in another thread "
    "(await asyncio.wrap_future(...) of it from async code)."
)


class _RunConnection:
    """One run's ``service="api"`` connection (``MCPServer._project_connection``)."""

    __slots__ = ("close_task", "ended", "fingerprint", "idle", "loop", "server", "users")

    def __init__(self, server: "MCPServer", fingerprint: str, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.server = server
        self.fingerprint = fingerprint
        # The run's loop, which owns the session: only a close() or the run's end on it closes it.
        self.loop = loop
        self.users = 0
        # The run ended (or ``MCPServer.close()`` let go of it): its last user closes it.
        self.ended = False
        self.close_task: asyncio.Task | None = None
        self.idle: asyncio.TimerHandle | None = None

    def cancel_idle(self) -> None:
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None


def _log_close_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("MCP run connection close failed", error=str(task.exception()))


def _gone(owner: asyncio.AbstractEventLoop | None, loop: asyncio.AbstractEventLoop) -> bool:
    """Whether ``owner`` is another event loop than ``loop`` that has closed: what it held went with it."""
    return owner is not None and owner is not loop and owner.is_closed()


async def _wait_all_closed(tasks: set[asyncio.Task], label: str, timeout: float | None = None) -> None:
    """``_wait_closed`` for several closes at once, for at most ``timeout`` seconds: the closes go on after it."""
    waiting = asyncio.gather(*tasks, return_exceptions=True)
    # wait(), not wait_for(): neither its timeout nor a cut of this wait cancels the closes.
    done, _ = await asyncio.wait({waiting}, timeout=timeout)
    if not done:
        logger.warning("MCP run connection close still running at the run's end", server=label, seconds=timeout)


async def _wait_closed(task: asyncio.Task) -> None:
    """Wait for a connection's close; a cut ends the wait, not the close, and a failed close (logged by
    ``_log_close_failure``) does not fail the run or the call that waited."""
    with contextlib.suppress(Exception):
        await asyncio.shield(task)


class _RunScopedToolSet(ToolSet):
    """Own platform connections separately from the server's standalone transport and tool cache."""

    # service="api": a run's root call id -> that run's platform connection (see _project_connection).
    _run_connections: dict[str, "_RunConnection"] = PrivateAttr(default_factory=dict)
    # Closes of run connections still going (``close()`` waits for them), and those of each run's (its end waits).
    _close_tasks: set[asyncio.Task] = PrivateAttr(default_factory=set)
    _run_closes: dict[str, set[asyncio.Task]] = PrivateAttr(default_factory=dict)
    # Run connections whose close was cut or failed before the session had closed: out of the pool (no call reuses
    # them), closed again by the next close() on their loop, the end of their run, or once idle (_retry_unclosed).
    # By id(entry), taken with an atomic pop: close() on two threads may both forget those of a loop that closed.
    _unclosed: dict[int, tuple[str, "_RunConnection"]] = PrivateAttr(default_factory=dict)
    # Runs whose end hook is registered, with the run's loop: one hook per run, which finds the run's connection
    # when the run ends (a connection let go of earlier is not kept alive by it). The hook carries the loop itself.
    _run_hooked: dict[str, asyncio.AbstractEventLoop] = PrivateAttr(default_factory=dict)
    # Per run, its loop and its connections opened and not yet closed successfully: one more as a connection is pooled
    # (``_project_connection``), one less as its close returns (``_close_run_connection``), the key gone at none, and at
    # the run's own end, after which nothing reads it (``_end_run_here``). With the loop, a close() on any loop forgets
    # the count of a loop that has closed (``_take_run_connections``), as it does the rest of what that loop held: a
    # connection still in use when its loop closed is in no other record (review on #334). Written by the
    # run's loop alone (a closed loop's is forgotten from anywhere, ``_drop_run``). A run's end on another loop reads
    # it in one step (``_run_holds``): read collection by collection (the pool, the cut list, the close records), a
    # connection moving between two of them during the reads was found in neither (review on #334).
    _run_open: dict[str, tuple[asyncio.AbstractEventLoop, int]] = PrivateAttr(default_factory=dict)

    @property
    @abstractmethod
    def _label(self) -> str: ...

    @abstractmethod
    def _new_project_server(self, url: str, headers: dict[str, str]) -> "MCPServer": ...

    def _borrow(
        self, key: str, run_context: Any, url: str, headers: dict[str, str], fingerprint: str
    ) -> _RunConnection:
        entry = self._run_connections.get(key)
        if entry is not None and entry.fingerprint != fingerprint:
            self._retire_run_connection(key)
            entry = None
        if entry is None:
            entry = _RunConnection(self._new_project_server(url, headers), fingerprint, asyncio.get_running_loop())
            _, opened = self._run_open.get(key, (None, 0))
            self._run_open[key] = (entry.loop, opened + 1)  # before it is pooled, and before the hook
            self._run_connections[key] = entry
            if key not in self._run_hooked:
                # The hook carries the run's loop: another loop may end the run as soon as on_end has accepted it, so
                # nothing it needs may be written after. The record is made first for the same reason, and taken back
                # if on_end refuses (the run's root has ended, a background child's call: the idle close closes it).
                self._run_hooked[key] = entry.loop
                if not run_context.on_end(functools.partial(self._run_ended, key, entry.loop)):
                    self._run_hooked.pop(key, None)
        entry.users += 1
        entry.cancel_idle()
        return entry

    async def _return_connection(self, key: str, entry: _RunConnection) -> None:
        entry.users -= 1
        if entry.users:
            return
        if entry.ended or self._run_connections.get(key) is not entry:
            task = self._retire_run_connection(key, entry)
            if task is not None:
                await _wait_closed(task)
        else:
            entry.idle = asyncio.get_running_loop().call_later(
                _RUN_CONNECTION_IDLE_S, self._retire_run_connection, key, entry
            )

    async def _wait_loop_closes(self) -> None:
        """Wait for every close of this loop still going. Shielded: a cut of this wait must not cut the closes, which
        would leave sessions open with nothing left to close them (one cut anyway is kept, ``_close_done``)."""
        loop = asyncio.get_running_loop()
        # A copy first: another loop's thread adds and drops its own closes (iterating the set itself can raise).
        closing = [task for task in list(self._close_tasks) if task.get_loop() is loop]
        if closing:
            await asyncio.shield(asyncio.gather(*closing, return_exceptions=True))

    def _run_ended(self, key: str, owner: asyncio.AbstractEventLoop) -> Awaitable[None] | None:
        """The run's end hook (one per run): its connection is let go of, and the run waits for every close of its
        connections still going, earlier ones included, so they are closed before the run returns (a loop that
        ends with the run, as under ``asyncio.run``, would cancel a close left to the background). One still in
        use is closed by its last user.

        Only on the run's loop, which owns the sessions. A run's loop that has closed took them with it: they are
        forgotten. Another loop (a stream closed from there) closes nothing: ``RuntimeError``, which the run logs
        (``run_end_hook_failed``); its connections are closed by their idle close (a cut one's too, ``_retry_unclosed``)
        or a ``close()`` on their loop. With nothing of the run's left to close (a ``close()`` on its loop closed it
        all), there is nothing to refuse: it returns (review on #334). ``owner``: the run's loop, bound when the hook
        was registered."""
        self._run_hooked.pop(key, None)  # the hook runs once, whatever it finds
        loop = asyncio.get_running_loop()
        if owner is loop:
            return self._end_run_here(key)
        if owner.is_closed():
            self._drop_run(key)
            return None
        if not self._run_holds(key):
            return None
        raise RuntimeError(
            f"MCP server {self._label!r}: the platform connection of a run that ended belongs to another event loop "
            "than the one ending the run, so it was not closed here. It closes on its own loop once idle "
            f"({_RUN_CONNECTION_IDLE_S:g} s after its last call or a close that failed). {_CLOSE_ON_OWNER}"
        )

    def _run_holds(self, key: str) -> bool:
        """Whether the run ``key`` has a connection still open: one opened and not closed successfully (``_run_open``),
        pooled, in use, cut, or with a close going or ended cut or failed before ``_close_done`` recorded it (its
        loop may be paused there). One read, from another loop's thread: nothing a step of the run's loop does can
        make it miss one. What that loop opens after the read (a background child calling once the run has ended)
        is closed by its idle close."""
        counted = self._run_open.get(key)
        return counted is not None and counted[1] > 0

    def _end_run_here(self, key: str) -> Awaitable[None] | None:
        self._run_open.pop(key, None)  # read only by the run's end, which runs once: none left behind
        entry = self._run_connections.get(key)
        if entry is not None:
            entry.ended = True
            self._retire_run_connection(key, entry)
        for ident, (kept_key, _) in list(self._unclosed.items()):
            if kept_key == key and (pair := self._unclosed.pop(ident, None)) is not None:
                self._retire_run_connection(*pair)
        closes = self._run_closes.pop(key, None)
        return _wait_all_closed(closes, self._label, _RUN_END_CLOSE_S) if closes else None

    def _retire_run_connection(self, key: str, entry: "_RunConnection | None" = None) -> asyncio.Task | None:
        """Forget a run's connection and, if nothing uses it, start closing it (``close()`` waits for the close;
        a caller that can wait gets the task). One still in use is closed by its last user."""
        if entry is None:
            entry = self._run_connections.get(key)
        if entry is None:
            return None
        self._unpool(key, entry)
        entry.cancel_idle()
        if entry.users:
            entry.ended = True
            return None
        if entry.close_task is None:
            entry.close_task = task = asyncio.get_running_loop().create_task(self._close_run_connection(key, entry))
            self._close_tasks.add(task)
            self._run_closes.setdefault(key, set()).add(task)
            task.add_done_callback(functools.partial(self._close_done, key, entry))
            task.add_done_callback(_log_close_failure)
        return entry.close_task

    # A run's connections and close records are written by the run's loop alone (a run is keyed to its loop,
    # ``_run_connection_key``), except those of a loop that has closed, which close() on any thread forgets: the
    # writes below are single dict operations that tolerate a second taker, no check-then-delete.

    def _unpool(self, key: str, entry: "_RunConnection") -> None:
        """Take ``entry`` out of the pool if it is still the one under ``key`` (a replacement is never removed)."""
        if self._run_connections.get(key) is entry:
            self._run_connections.pop(key, None)

    def _drop_run(self, key: str) -> None:
        """Forget everything of the run ``key`` (its loop closed, taking its sessions): its connection, its closes,
        and its cut connections, which hold their credential headers."""
        self._run_connections.pop(key, None)
        self._run_closes.pop(key, None)
        self._run_open.pop(key, None)
        for ident, (kept_key, _) in list(self._unclosed.items()):
            if kept_key == key:
                self._unclosed.pop(ident, None)

    def _forget_close(self, task: asyncio.Task) -> None:
        """Drop a close (its loop closed) from both collections, ``_close_done``'s callback never having run."""
        self._close_tasks.discard(task)
        for key in [key for key, closes in list(self._run_closes.items()) if task in closes]:
            self._discard_close(key, task)

    def _discard_close(self, key: str, task: asyncio.Task) -> None:
        """Take ``task`` off the run ``key``'s close records, and the record once empty."""
        closes = self._run_closes.get(key)
        if closes is None:
            return
        closes.discard(task)
        if not closes and self._run_closes.get(key) is closes:
            self._run_closes.pop(key, None)

    def _close_done(self, key: str, entry: "_RunConnection", task: asyncio.Task) -> None:
        self._close_tasks.discard(task)
        self._discard_close(key, task)
        if (task.cancelled() or task.exception() is not None) and not task.get_loop().is_closed():
            # Cut, or failed (the server's close() raised: what it could not close is still open), before the session
            # had closed: it may still be open. Kept out of the pool (a later call of the run must not reuse it and
            # open a second session on its server) for the next close() or end of the run, and closed again once
            # idle, as a pooled one is: a run's end on another loop is refused and closes nothing of it.
            entry.close_task = None
            entry.ended = True
            self._unclosed[id(entry)] = (key, entry)
            entry.cancel_idle()
            entry.idle = task.get_loop().call_later(_RUN_CONNECTION_IDLE_S, self._retry_unclosed, key, entry)

    async def _close_run_connection(self, key: str, entry: "_RunConnection") -> None:
        """A run connection's close: counted closed (``_run_open``) in the step its close returns, before the task
        ends. Counted in ``_close_done`` instead, a run's end read on another loop while the run's loop paused before
        that callback took a closed connection for an open one (review on #334). A cut or failed close is not
        counted: the session may still be open."""
        await entry.server.close()
        self._closed_one(key)

    def _closed_one(self, key: str) -> None:
        """One of the run ``key``'s connections closed (``_run_open``)."""
        counted = self._run_open.get(key)
        if counted is None:
            return  # dropped at the run's end, or with its loop
        loop, opened = counted
        if opened > 1:
            self._run_open[key] = (loop, opened - 1)
        else:
            self._run_open.pop(key, None)

    def _retry_unclosed(self, key: str, entry: "_RunConnection") -> None:
        """A cut connection's idle close, on its loop: closed again unless a close() or its run's end took it first
        (they cancel this when they do)."""
        entry.idle = None
        if self._unclosed.pop(id(entry), None) is not None:
            self._retire_run_connection(key, entry)

    def _take_run_connections(self, loop: asyncio.AbstractEventLoop) -> list[tuple[str, "_RunConnection"]]:
        """This loop's run connections, pooled or cut (those cut are taken out at once). What a loop that has closed
        held went with it and is forgotten (its cut connections hold their credential headers); another loop's is
        left to that loop."""
        taken: list[tuple[str, _RunConnection]] = []
        for key, entry in list(self._run_connections.items()):
            owner = entry.loop or loop
            if owner is loop:
                taken.append((key, entry))
            elif owner.is_closed():
                self._unpool(key, entry)  # (another close() on another thread may be forgetting it too)
        for ident, (key, entry) in list(self._unclosed.items()):
            owner = entry.loop or loop
            if owner is loop:
                if self._unclosed.pop(ident, None) is not None:
                    taken.append((key, entry))
            elif owner.is_closed():
                self._unclosed.pop(ident, None)
        for key, counted in list(self._run_open.items()):
            if counted[0] is not None and counted[0].is_closed() and self._run_open.get(key) is counted:
                self._run_open.pop(key, None)  # its connections went with its loop
        for task in list(self._close_tasks):
            if _gone(task.get_loop(), loop):
                self._forget_close(task)
        return taken
