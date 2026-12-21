"""Serialize snapshot writes for a durable ChatSession.

Only the session builds snapshots and decides which changes must be durable before acting.
The saver tracks which change each write covers. It borrows the session while running and
keeps no reference to it while idle.
"""

import asyncio
import time
from typing import TYPE_CHECKING

import structlog

from ..state.chat_store import SnapshotConflict, process_owner
from . import chat_ownership as ownership

if TYPE_CHECKING:
    from .chat_session import ChatSession

logger = structlog.get_logger("timbal.core.chat_session")


class SessionSaves:
    """One writer. A burst before a write shares a snapshot. Later changes need another write."""

    __slots__ = ("error", "saving", "sent_once", "stored", "task")

    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.stored = 0
        self.saving: int | None = None
        self.sent_once = False
        self.error: Exception | None = None

    def schedule(self, session: "ChatSession") -> None:
        if self.task is None or self.task.done():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return  # A later change or flush on the session's loop will pick this up.
            self.task = loop.create_task(self._run(session))

    def _failed(self, session: "ChatSession", error: Exception) -> None:
        self.error = error
        logger.error("chat_session_save_failed", session_id=session.id, error=str(error))

    async def _run(self, session: "ChatSession") -> None:
        inbox = session._inbox
        assert inbox is not None
        store = inbox.store
        while session._dirty and not session._lost:
            if session._version is None:
                # A local restore uses the same lease owner. Claim the id before creating the row,
                # including on a retry after a failed first write may have lost its local claim.
                try:
                    claimed = await ownership.claim_new(await ownership.served_key(store, session.id), session)
                except Exception as error:
                    self._failed(session, error)
                    return
                if not claimed:
                    session._lose(f"session {session.id} is served by another server of this process")
                    return
                if session._lost:
                    return

            # Capture the mark, inbox and snapshot together. A failed build never counts as a write.
            covers = session.mark()
            acks = list(inbox.pending) if inbox.pending else None
            snapshot = session._snapshot()
            version = session._version
            self.saving = covers
            self.sent_once = True
            sent = time.monotonic()
            try:
                # Older stores cannot take inbox_acked, even when empty.
                if acks:
                    session._version = await store.save(
                        snapshot, expect_version=version, owner=process_owner(), inbox_acked=acks
                    )
                else:
                    session._version = await store.save(snapshot, expect_version=version, owner=process_owner())
            except SnapshotConflict as error:
                session._lose(str(error))
                return
            except Exception as error:
                self._failed(session, error)
                return
            finally:
                self.saving = None

            self.stored, self.error = covers, None
            if acks:
                inbox.saved(acks)
            if version is None:
                # The first write acquired the lease. A restore acquired its lease before loading.
                session._lease_from = sent
                session._start_lease()
            for wake in session._wakes:
                if wake.replaced and wake.mark <= covers:
                    wake.replaced = []  # Withdrawing a later replacement restores this one.
