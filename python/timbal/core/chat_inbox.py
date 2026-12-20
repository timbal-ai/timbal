"""Deliver durable wakes in store order, including those ahead of a direct HTTP wake.

The lease task owns the drain. The route and drain share a locked read and a synchronous
application step. Saves run independently and may complete while a read is in flight.
"""

import asyncio
import inspect
from typing import TYPE_CHECKING, Any

import structlog

from ..state.chat_store import (
    MAX_INBOX_ITEMS,
    ChatSessionStore,
    InMemoryChatSessionStore,
    SessionLeased,
    SessionNotStored,
    SqliteChatSessionStore,
    process_owner,
)

if TYPE_CHECKING:
    from .chat_session import ChatSession

logger = structlog.get_logger("timbal.core.chat_session")
_INBOX_WAIT_S = 20.0
_INBOX_RETRY_S = 1.0
_MEMORY_SAVE = InMemoryChatSessionStore.save
_SQLITE_SAVE = SqliteChatSessionStore.save


def _acks_with_save(store: ChatSessionStore) -> bool:
    """Older subclasses can inherit the flag without accepting the keyword."""
    if not store.supports_inbox or not store.acks_with_save:
        return False
    save = store.save
    fn = getattr(save, "__func__", None)
    if fn is _MEMORY_SAVE or fn is _SQLITE_SAVE:
        return True
    try:
        # A wrapper accepting **kwargs may silently drop them. Require an explicit parameter.
        return "inbox_acked" in inspect.signature(save).parameters
    except (TypeError, ValueError):
        return False


class ChatInbox:
    """One bounded history for both acknowledgement modes.

    Atomic stores get the pending IDs in the save that contains their effects. Other stores
    get a separate acknowledgement after flush, so their snapshots also need the history.
    Both need the history in memory, even after an acknowledgement, for late reads.
    """

    __slots__ = ("limit", "lock", "pending", "refused", "seen", "store", "with_save")

    def __init__(self, store: ChatSessionStore) -> None:
        self.store = store
        self.with_save = _acks_with_save(store)
        self.lock = asyncio.Lock()
        self.limit = max(MAX_INBOX_ITEMS, getattr(store, "max_inbox_items", 0) or 0)
        self.seen: dict[str, None] = {}
        self.pending: dict[str, None] = {}
        self.refused: set[str] = set()

    def restore(self, ids: list[str]) -> None:
        # A store that now acks with save must finish the previous owner's separate acks.
        for item_id in ids if isinstance(ids, list) else ():
            if isinstance(item_id, str):
                self._remember(item_id)

    def _remember(self, item_id: str) -> None:
        self.seen[item_id] = None
        if len(self.seen) > self.limit:
            del self.seen[next(iter(self.seen))]
        if self.with_save:
            self.pending[item_id] = None

    def snapshot_ids(self) -> list[str]:
        return [] if self.with_save else list(self.seen)

    def saved(self, ids: list[str]) -> None:
        # Leave IDs added while the store was writing for the next snapshot.
        for item_id in ids:
            self.pending.pop(item_id, None)

    async def take(
        self, session: "ChatSession", owner: str, *, background: bool = False
    ) -> tuple[list[str], bool] | None:
        """Read under the lock. A long poll can be older than the entire deduplication window."""
        async with self.lock:
            if session.closed or session._lost:
                return None
            try:
                items = await self.store.pull_inbox(session.id, owner)
            except SessionLeased as exc:
                session._lose(str(exc))
                if background:
                    return None
                raise
            except LookupError:
                if background:
                    return None  # The session disappeared. Only a store lookup may end the drain this way.
                raise

            taken = []
            fresh = False
            for item in items:
                if session.closed or session._lost:
                    return None
                item_id = str(item.get("id"))
                if item_id in self.seen:
                    if self.with_save:
                        self.pending[item_id] = None  # retry a dropped ack, harmless for a stale read
                elif item_id not in self.pending and item_id not in self.refused:
                    self._apply(session, item_id, item)
                    fresh = True
                taken.append(item_id)
        if fresh or (background and taken and self.pending):
            session._persist()
        return taken, fresh

    def _apply(self, session: "ChatSession", item_id: str, item: dict[str, Any]) -> None:
        """Queue the wake and record its ID without yielding between them."""
        kind, body = item.get("kind"), item.get("body")
        try:
            if kind != "wake":
                raise ValueError(f"only wakes are taken from the inbox, not {kind!r}")
            if not isinstance(body, dict):
                raise ValueError("an inbox item's body must be an object")
            wake_id = session.wake(
                body.get("text"),
                key=body.get("key"),
                tool_policy=body.get("tool_policy", "read_only"),
                silent_ok=bool(body.get("silent_ok", True)),
                trigger=body.get("trigger"),
            )
        except Exception as exc:
            self.refused.add(item_id)
            logger.warning("chat_session_inbox_item_refused", session_id=session.id, inbox_id=item_id, error=str(exc))
            session._record("inbox_refused", inbox_id=item_id, item_kind=kind, error=str(exc))
            return
        self._remember(item_id)
        session._record("inbox_item", inbox_id=item_id, item_kind=kind, wake_id=wake_id)

    async def finish(self, session: "ChatSession", owner: str, ids: list[str]) -> bool:
        """Wait outside the delivery lock. A failed save leaves all items available for retry."""
        try:
            await session.flush()
        except (SessionNotStored, SessionLeased):
            return False
        if session.closed or session._lost:
            return True
        try:
            if self.refused:
                refused = [key for key in ids if key in self.refused]
                if refused:
                    # An invalid item must not reserve its sender's idempotency key.
                    await self.store.ack_inbox(session.id, owner, refused, forget=True)
                    ids = [key for key in ids if key not in self.refused]
                    self.refused.difference_update(refused)
            if not self.with_save and ids:
                await self.store.ack_inbox(session.id, owner, ids)
        except SessionLeased as exc:
            session._lose(str(exc))
            return False
        except LookupError:
            return True
        except Exception as exc:
            logger.warning("chat_session_inbox_ack_failed", session_id=session.id, error=str(exc))
            return False
        return True

    async def drain(self, session: "ChatSession") -> None:
        """Long poll for availability only. Apply the current batch in order with direct wakes."""
        owner = process_owner()
        stale, said = 0, None
        while not session.closed and not session._lost:
            try:
                if not await self.store.pull_inbox(session.id, owner, wait_s=_INBOX_WAIT_S):
                    continue
            except SessionLeased as exc:
                session._lose(str(exc))
                return
            except LookupError:
                return
            except Exception as exc:
                logger.warning("chat_session_inbox_pull_failed", session_id=session.id, error=str(exc))
                await asyncio.sleep(_INBOX_RETRY_S)
                continue
            try:
                batch = await self.take(session, owner, background=True)
                if batch is None:
                    return
                ids, fresh = batch
                stored = not ids or await self.finish(session, owner, ids)
            except Exception as exc:
                # A failure outside the pull must not strand the inbox behind a live lease.
                error = str(exc) or type(exc).__name__
                if error != said:
                    said = error
                    logger.error("chat_session_inbox_drain_failed", session_id=session.id, error=error, exc_info=exc)
                await asyncio.sleep(_INBOX_RETRY_S)
                continue
            said = None
            stale = 0 if fresh else stale + 1
            if not stored or stale > 1:
                await asyncio.sleep(_INBOX_RETRY_S)
