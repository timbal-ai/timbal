"""MCP catalog discovery and validation of completed tool calls.

The SDK writes each page into its cache immediately. Publish a listing to callers once it settles,
so concurrent calls agree on the last occurrence of a tool name. On reconnect, one lookup per session
can fill missing schemas. Its failure must never send a completed tool back through request retries.
"""

import asyncio
import contextlib
import contextvars
import dataclasses
import itertools
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import structlog
from mcp import ClientSession
from mcp import types as mcp_types

from ..state import get_run_context
from .mcp_requests import _REQUEST_STATE, _describe_error

logger = structlog.get_logger("timbal.core.mcp")

_SCHEMA_LOOKUP_TIMEOUT_S = 10.0
"""How long the ``tools/list`` sent after a tool's answer, to validate it (``_keep_tool_results``), may take before the
answer is returned unvalidated (#371)."""

_SCHEMA_LOOKUP_LIFETIME_S = 60.0
"""How long that lookup may stay out before the next call that needs it asks again (``_keep_tool_results``): a listing
that never answers is not waited on for the session's whole life."""

_MAX_TOOL_PAGES = 1000
"""How many ``tools/list`` pages a listing follows at most (``_tool_pages``)."""


def _next_cursor(page: Any, seen: set[str]) -> str | None:
    """The cursor of the ``tools/list`` page after ``page``, ``None`` at the last (#370): a server with more tools than
    fit a page lists the rest on later pages, which a single request never saw. A cursor sent again ends the listing
    (the server would be listed forever), as do ``_MAX_TOOL_PAGES`` pages, with a warning; ``seen`` holds the cursors
    followed so far."""
    cursor = getattr(page, "nextCursor", None)
    if not isinstance(cursor, str):
        return None
    if cursor in seen:
        logger.warning("MCP tools/list sent a cursor again", cursor=cursor, pages=len(seen) + 1)
        return None
    if len(seen) + 1 >= _MAX_TOOL_PAGES:
        logger.warning("MCP tools/list has more pages than are followed", pages=len(seen) + 1)
        return None
    seen.add(cursor)
    return cursor


class _ToolListSessionChanged(Exception):
    """A page request would send a cursor on a different session than the one that issued it."""


_TOOL_LISTING_IDS = itertools.count(1)


_SCHEMA_RETRY_MIN_S = 1.0
_SCHEMA_RETRY_MAX_S = 60.0
"""How long after an incomplete listing a provisional schema may be looked up again (``_ToolSchemas``): the first
retry at once, then twice as long after each incomplete one, from ``_SCHEMA_RETRY_MIN_S`` up to this."""


@dataclass(frozen=True, slots=True)
class _PublishedToolSchema:
    listing_id: int
    schema: dict[str, Any] | None
    status: Literal["confirmed", "stale", "provisional"]
    seen: tuple[dict[str, Any] | None, ...] = ()  # every definition of the tool its listing saw, in order


def _json_equal(left: Any, right: Any) -> bool:
    """Compare schema values using JSON equality, where booleans are distinct from numbers."""
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right, strict=True))
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _schema_change(
    previous: Sequence[dict[str, Any] | None], seen: Sequence[dict[str, Any] | None]
) -> Literal["unchanged", "changed_prefix", "replacement"]:
    """Compare occurrences of one tool in page order. Only its last occurrence supplies the output schema."""
    if _json_equal(previous[: len(seen)], seen):
        return "unchanged"
    return "changed_prefix" if len(seen) < len(previous) else "replacement"


def _publish_tool_schemas(
    published: dict[str, _PublishedToolSchema],
    listing_id: int,
    definitions: Mapping[str, Sequence[dict[str, Any] | None]],
    *,
    complete: bool,
    changed_at: int = 0,
) -> None:
    """Keep the newest listing per tool (an older one finishing later changes nothing). ``definitions``: every
    definition of each tool the listing saw, in order; the last is the one that applies. A complete listing confirms
    it, unless it began before the last ``tools/list_changed``: then stale (confirmed, its calls failed validation
    against the old definition for the rest of the run; review of #373). An incomplete one keeps the published
    definition when it has seen fewer occurrences of a duplicate. A change to an earlier occurrence makes the
    retained definition stale so a later lookup can confirm the final occurrence. An unchanged prefix preserves
    the previous status unless the server has since reported a change. Once the listing reaches the last known
    occurrence, a changed definition can be used provisionally."""
    for name, seen_now in definitions.items():
        seen = tuple(seen_now)
        if not seen:
            continue
        previous = published.get(name)
        if previous is not None and listing_id < previous.listing_id:
            continue
        if complete:  # begun before the last change, its pages may predate it: stale, looked up again
            status = "stale" if listing_id < changed_at else "confirmed"
            published[name] = _PublishedToolSchema(listing_id, seen[-1], status, seen)
            continue
        if previous is not None:
            change = _schema_change(previous.seen, seen)
            if change != "replacement":
                changed = previous.listing_id < changed_at or change == "changed_prefix"
                status = "stale" if changed and previous.status == "confirmed" else previous.status
                published[name] = dataclasses.replace(previous, listing_id=listing_id, status=status)
                continue
        published[name] = _PublishedToolSchema(listing_id, seen[-1], "provisional", seen)


class _ToolSchemas:
    """A session's published tool output schemas (``entries``, ``_publish_tool_schemas``), and when a provisional one
    may be looked up again: an incomplete listing is retried by the next call that needs it, at once the first time,
    then after ``_SCHEMA_RETRY_MIN_S``, twice as long after each incomplete one, up to ``_SCHEMA_RETRY_MAX_S``; a
    complete listing ends the back-off. Retried by every call, a listing that never completes was listed again, all
    its pages, for each of them (review of #373)."""

    __slots__ = ("changed_at", "entries", "retry_at", "retry_delay", "retry_listing_id")

    def __init__(self, entries: dict[str, _PublishedToolSchema]) -> None:
        self.entries = entries
        self.retry_at = 0.0
        self.retry_delay = 0.0
        self.retry_listing_id = 0
        self.changed_at = 0  # the listing id the last tools/list_changed came at

    def publish(
        self, listing_id: int, definitions: Mapping[str, Sequence[dict[str, Any] | None]], *, complete: bool
    ) -> None:
        _publish_tool_schemas(self.entries, listing_id, definitions, complete=complete, changed_at=self.changed_at)
        if listing_id <= self.retry_listing_id:
            return  # the older listing may fill in missing schemas, but a newer event owns the retry schedule
        self.retry_listing_id = listing_id
        now = time.monotonic()
        if complete:
            self.retry_at, self.retry_delay = now, 0.0
        else:
            self.retry_at = now + self.retry_delay
            self.retry_delay = min(max(self.retry_delay * 2, _SCHEMA_RETRY_MIN_S), _SCHEMA_RETRY_MAX_S)

    def retry_due(self) -> bool:
        return time.monotonic() >= self.retry_at

    def changed(self) -> None:
        """The server said its tools changed (``tools/list_changed``). Calls go on validating with what the listings
        published until a newer one finishes; an incomplete one cannot confirm again what listings that began before
        now confirmed (``_publish_tool_schemas``). A retry is due at once: a provisional definition backing off was
        otherwise used against the changed tool until its back-off ran out, failing calls whose tool had run (review of
        #373)."""
        self.changed_at = next(_TOOL_LISTING_IDS)
        self.retry_listing_id = self.changed_at
        self.retry_at, self.retry_delay = 0.0, 0.0


def _last_tool_page(page: Any) -> bool:
    return not isinstance(getattr(page, "nextCursor", None), str)


def _list_tool_page(session: ClientSession, cursor: str | None) -> Awaitable[mcp_types.ListToolsResult]:
    if cursor is None:
        return session.list_tools()
    return session.list_tools(params=mcp_types.PaginatedRequestParams(cursor=cursor))


async def _tool_pages(session: ClientSession) -> AsyncIterator[Any]:
    """Each page of the server's ``tools/list`` on ``session``, to the last (``_next_cursor``)."""
    seen: set[str] = set()
    cursor: str | None = None
    while True:
        page = await _list_tool_page(session, cursor)
        yield page
        if (cursor := _next_cursor(page, seen)) is None:
            return


async def _list_tools(request: Callable[..., Awaitable[Any]]) -> tuple[list[mcp_types.Tool], bool]:
    """Every tool the server lists, on every page, each name once (its last entry, as the SDK's schema cache keeps it),
    and whether the listing is complete. ``request`` is ``MCPServer._request``: each page is a request of its own, with
    its own timeout and retries, so a later page that fails, however (an error of the server's own such as a cursor it
    no longer takes, no answer, a status asked again in vain, a lost connection), keeps the pages listed, with a
    warning, and the listing is incomplete. Listed as one request, a later page's failure lost them all, where a single
    request had found the first page's tools (review, and Bugbot on #373). The first page's failure fails the listing,
    as before. Incomplete too when the pages ended early (``_next_cursor``).

    Cursors belong to the session that issued them. If a retry reconnects, start from page one on the new session.
    A second session change keeps the pages collected during the restart and marks the listing incomplete."""
    listed_on: ClientSession | None = None
    listing_id = 0

    def finish(complete: bool) -> tuple[list[mcp_types.Tool], bool]:
        if isinstance(published := getattr(listed_on, "_timbal_listed_schemas", None), _ToolSchemas):
            published.publish(listing_id, definitions, complete=complete)
        return list(tools.values()), complete

    def list_page(session: ClientSession) -> Awaitable[mcp_types.ListToolsResult]:
        nonlocal listed_on, listing_id
        if cursor is None:
            listed_on = session
            listing_id = next(_TOOL_LISTING_IDS)
        elif session is not listed_on:
            raise _ToolListSessionChanged
        return _list_tool_page(session, cursor)

    restarted = False
    while True:
        tools: dict[str, mcp_types.Tool] = {}
        definitions: dict[str, list[dict[str, Any] | None]] = {}
        seen: set[str] = set()
        cursor = None
        page = await request(list_page, what="tools/list", idempotent=True)
        while True:
            for tool in page.tools:
                tools[tool.name] = tool
                definitions.setdefault(tool.name, []).append(tool.outputSchema)
            cursor = _next_cursor(page, seen)
            if cursor is None:
                return finish(_last_tool_page(page))
            try:
                page = await request(list_page, what="tools/list", idempotent=True)
            except _ToolListSessionChanged:
                if restarted:
                    logger.warning("MCP tools/list changed session again; keeping the pages listed")
                    return finish(False)
                restarted = True
                logger.info("MCP tools/list changed session; listing again from the first page")
                break
            except Exception as error:  # a later page's failure: what was listed stands (cancellation goes through)
                logger.warning("MCP tools/list page failed; keeping the pages listed", error=_describe_error(error))
                return finish(False)


def _note_unvalidated(tool: str, reason: str) -> None:
    """A tool's result returned without the validation of its structured content the SDK does, which needs the tool's
    output schema: logged, and noted on the calling tool's span (``metadata.mcp_unvalidated``), where the run's trace
    shows it."""
    logger.warning("MCP tool result not validated", tool=tool, reason=reason)
    context = get_run_context()
    if context is not None:
        with contextlib.suppress(RuntimeError):  # no span for this call (the request was made outside a run's tool)
            context.current_span().metadata["mcp_unvalidated"] = {"tool": tool, "reason": reason}


def _read_lookup(task: asyncio.Task) -> None:
    """A shared schema lookup ended (``_keep_tool_results``): its error is read, which each call waiting on it has
    reported already."""
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.debug("MCP tools/list lookup failed", error=_describe_error(error))


_SDK_VALIDATE = getattr(ClientSession, "_validate_tool_result", None)


class _SessionSchemas(_ToolSchemas):
    """Own a single session's listings and the shared lookup that survives an individual caller's deadline.

    A call records its answer before waiting. A slow or failed lookup can leave the answer unvalidated
    (marked on its trace), whereas an invalid reply always fails. The wait budget starts with the lookup.
    A lookup with no progress can be replaced. Cancelled pages only fill gaps in published definitions.
    """

    def __init__(self, session: ClientSession, validate: Callable[..., Awaitable[None]]) -> None:
        super().__init__(
            {
                name: _PublishedToolSchema(0, schema, "confirmed", (schema,))
                for name, schema in session._tool_output_schemas.items()
            }
        )
        self.session = session
        self.validate = validate
        self.standard = _SDK_VALIDATE is not None and getattr(validate, "__func__", None) is _SDK_VALIDATE
        self.checked: dict[str, str] = {}
        self.lookup: asyncio.Task | None = None
        self.lookup_id = 0
        self.lookup_schemas: dict[str, list[dict[str, Any] | None]] = {}
        self.cancelled_schemas: dict[str, _PublishedToolSchema] = {}
        self.began = self.progressed = 0.0
        self.ended = False

    async def validate_confirmed(self, name: str, result: Any, schema: dict[str, Any] | None) -> None:
        """Skip only jsonschema's repeated check of the schema itself. Check every instance.

        The SDK validates the first reply and owns missing-content errors and custom validation.
        Remember only schemas of tools actually called. Compare JSON to catch nested edits, including
        changes between true and 1. Build a fresh validator so reference resolution stays per reply.
        """
        self.session._tool_output_schemas[name] = schema
        if not self.standard or schema is None or result.structuredContent is None:
            await self.validate(name, result)
            return
        definition = json.dumps(schema)
        if self.checked.get(name) != definition:
            await self.validate(name, result)
            self.checked[name] = definition
            return

        from jsonschema import ValidationError, exceptions
        from jsonschema.validators import validator_for

        try:
            validator = validator_for(schema)(schema)
            error = exceptions.best_match(validator.iter_errors(result.structuredContent))
            if error is not None:
                raise error
        except ValidationError as error:
            raise RuntimeError(f"Invalid structured content returned by tool {name}: {error}") from error

    async def list_schemas(self, listing_id: int, schemas: dict[str, list[dict[str, Any] | None]]) -> None:
        complete = False
        try:
            async with contextlib.aclosing(_tool_pages(self.session)) as pages:
                async for page in pages:
                    self.progressed = asyncio.get_running_loop().time()
                    for tool in page.tools:
                        schemas.setdefault(tool.name, []).append(tool.outputSchema)
                    complete = _last_tool_page(page)
        finally:
            if asyncio.current_task().cancelling():
                # Keep these pages as fallbacks without changing the order or status of finished listings.
                _publish_tool_schemas(self.cancelled_schemas, listing_id, schemas, complete=False)
            else:
                self.publish(listing_id, schemas, complete=complete)
            schemas.clear()

    async def validate_available(self, name: str, result: Any) -> bool:
        """Validate using a known definition, returning False if another listing would be needed. At a deadline,
        newer pages can supply a replacement once they reach the last known occurrence. Cancelled lookups supply
        fallbacks only for tools without a confirmed definition."""
        published = self.entries.get(name)
        best = None if published is None else (published.listing_id, published.seen or (published.schema,))
        newer = []
        if (fallback := self.cancelled_schemas.get(name)) is not None and (
            published is None or published.status != "confirmed"
        ):
            newer.append((fallback.listing_id, fallback.seen))  # fills in for, never overrules, a complete listing
        if self.lookup_schemas.get(name):
            newer.append((self.lookup_id, tuple(self.lookup_schemas[name])))
        for listing, seen in sorted(newer, key=lambda pages: pages[0]):
            if seen and (best is None or (listing > best[0] and _schema_change(best[1], seen) == "replacement")):
                best = (listing, seen)
        if best is not None:
            # A concurrent listing may have written a provisional entry into the SDK's cache.
            self.session._tool_output_schemas[name] = best[1][-1]
        elif name not in self.session._tool_output_schemas:
            return False
        await self.validate(name, result)
        return True

    def shared_lookup(self) -> tuple[asyncio.Task, float]:
        loop = asyncio.get_running_loop()
        if (
            self.lookup is not None
            and not self.lookup.done()
            and loop.time() - self.progressed >= _SCHEMA_LOOKUP_LIFETIME_S
        ):
            self.lookup.cancel()  # no page for too long: asked again, now (cancelled is not done yet)
            self.lookup = None
        if self.lookup is None or self.lookup.done():
            self.lookup_id = next(_TOOL_LISTING_IDS)
            self.lookup_schemas = {}
            self.lookup = loop.create_task(
                self.list_schemas(self.lookup_id, self.lookup_schemas), context=contextvars.Context()
            )
            self.lookup.add_done_callback(_read_lookup, context=contextvars.Context())
            self.began = self.progressed = loop.time()
        return self.lookup, self.began

    def stop(self) -> None:
        self.ended = True
        self.checked.clear()
        if self.lookup is not None and not self.lookup.done():
            self.lookup.cancel()

    async def validate_tool_result(self, name: str, result: Any) -> None:
        state = _REQUEST_STATE.get()
        if state is not None:
            state.answer = (name, result, self.validate_available)
        published = self.entries.get(name)
        if self.ended:
            if not await self.validate_available(name, result):
                _note_unvalidated(name, "the session ended while tools/list after its answer was out")
            return
        if published is not None and published.status == "confirmed":
            seen = self.lookup_schemas.get(name)
            if (
                self.lookup is None
                or self.lookup_id <= published.listing_id
                or not seen
                or _schema_change(published.seen, seen) == "unchanged"
            ):
                await self.validate_confirmed(name, result, published.schema)
                return
            # A newer page disagrees. Give this lookup its remaining time to reach the final occurrence.
            task, started = self.lookup, self.began
        elif not self.retry_due() and (self.lookup is None or self.lookup.done()):
            # Its retry not due yet (the last listing was incomplete): what the listings gave, now. Also for a tool none
            # of them published, which was listed again by every call while its page kept failing (review of #373).
            # Not the SDK's cache, which holds the pages of a listing still out (a later page may replace them).
            if (published is None and name not in self.cancelled_schemas) or not await self.validate_available(
                name, result
            ):
                _note_unvalidated(name, "no tools/list reached it; it is listed again once the retry is due")
            return
        else:
            task, started = self.shared_lookup()
        remaining = started + _SCHEMA_LOOKUP_TIMEOUT_S - asyncio.get_running_loop().time()
        # An older active lookup cannot refresh a name already seen by a newer listing.
        waited = remaining > 0 and not task.done() and (published is None or self.lookup_id >= published.listing_id)
        if waited:
            await asyncio.wait({task}, timeout=remaining)  # the lookup continues after a caller's deadline
        if await self.validate_available(name, result):
            return
        error: BaseException | None = None
        if not task.done():
            out_for = asyncio.get_running_loop().time() - started
            error = TimeoutError(f"tools/list has not answered for {out_for:.1f}s")
        elif task.cancelled() and self.ended:
            _note_unvalidated(name, "the session ended while tools/list after its answer was out")
            return
        elif task.cancelled():
            error = asyncio.CancelledError("the tools/list was cancelled")
        else:
            error = task.exception()
        if error is None:
            _note_unvalidated(name, "the server does not list it")
            return
        if state is not None and (waited or not isinstance(error, TimeoutError)):
            state.schema_error = error  # a call that joined a stalled lookup checks nothing more
        _note_unvalidated(name, f"tools/list after its answer failed: {_describe_error(error)}")


def _keep_tool_results(session: ClientSession) -> Callable[[], None] | None:
    """Install the session's output schema owner when the SDK exposes both hooks."""
    validate = getattr(session, "_validate_tool_result", None)
    if validate is None or not isinstance(getattr(session, "_tool_output_schemas", None), dict):
        return None
    schemas = session._timbal_listed_schemas = _SessionSchemas(session, validate)
    session._validate_tool_result = schemas.validate_tool_result
    return schemas.stop
