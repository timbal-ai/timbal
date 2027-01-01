"""File input policy for the built-in server, independent of the shared job store."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from ..types.file import _external_file_inputs, _validate_external_file_source


@contextmanager
def external_file_inputs() -> Iterator[None]:
    token = _external_file_inputs.set(True)
    try:
        yield
    finally:
        _external_file_inputs.reset(token)


class ExternalFileInputs:
    """Scope implicit file conversions to this app, including its child tasks.

    Jobs can outlive their response. asyncio tasks inherit the context at creation,
    including chat workers started during lifespan recovery. Other apps using the
    same SDK or JobStore do not inherit a process-wide change.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            # Application imports can load their own assets. Recovery is scoped separately.
            await self.app(scope, receive, send)
            return
        with external_file_inputs():
            await self.app(scope, receive, send)


def check_attachment_blocks(body: Any) -> None:
    """Reject explicit attachment blocks before queuing, tracing or streaming.

    Ordinary text, filenames and unrelated path fields are opaque. The File
    validator also enforces the rule for typed inputs with no block envelope.
    """
    pending = [body]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            if item.get("type") == "file" and "file" in item:
                try:
                    _validate_external_file_source(item["file"])
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
            pending.extend(item.values())
