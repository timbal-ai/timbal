from typing import Any

from ..file import File
from .base import BaseContent
from .custom import CustomContent
from .file import FileContent
from .hosted_image import HostedImageContent, responses_content
from .text import TextContent
from .thinking import ThinkingContent
from .tool_result import ToolResultContent
from .tool_use import ToolUseContent

_RESULT_HINTS = frozenset({"offload_handle", "delivered"})


def _tool_result_content(
    tool_call_id: str,
    content: Any,
    *,
    interrupted: bool | None,
    pinned: bool,
    offload_handle: str | None = None,
    delivered: str | None = None,
) -> ToolResultContent:
    """Normalize a tool's output the same way when first recorded and when read from a trace."""
    parts = [content_factory(item) for item in content] if isinstance(content, list) else [content_factory(content)]
    if offload_handle is None and delivered is None:
        result = ToolResultContent(id=tool_call_id, content=parts, interrupted=interrupted, pinned=pinned)
        # Both hints have always been explicit, even when null (model_dump(exclude_unset=True)).
        # Adding their names together keeps the per-result set smaller on CPython.
        result.model_fields_set.update(_RESULT_HINTS)
        return result
    return ToolResultContent(
        id=tool_call_id,
        content=parts,
        interrupted=interrupted,
        pinned=pinned,
        offload_handle=offload_handle,
        delivered=delivered,
    )


def content_factory(value: Any, *, from_history: bool = False) -> BaseContent:
    """Factory method to interpret any python object into a BaseContent object that can be sent to LLMs."""
    # Persisted history comes back as dictionaries. Dispatch those directly on replay.
    if isinstance(value, dict):
        content_type = value.get("type", None)
        if content_type == "custom":
            item = value.get("value")
            if isinstance(item, dict) and item.get("type") == "image_generation_call":
                return responses_content(item)
            return CustomContent(value=item)
        elif content_type == "text":
            return TextContent(text=value.get("text"), phase=value.get("phase"))
        elif content_type == "thinking":
            return ThinkingContent(
                thinking=value.get("thinking") or "",
                signature=value.get("signature"),
                id=value.get("id"),
                encrypted_content=value.get("encrypted_content"),
            )
        elif content_type == "file":
            if "image_generation_call" in value:
                return HostedImageContent.model_validate(value)
            return FileContent(file=File.validate(value.get("file"), from_history=from_history), name=value.get("name"))
        elif content_type == "tool_use":
            return ToolUseContent(
                id=value.get("id"), 
                name=value.get("name"), 
                input=value.get("input"),
                thought_signature=value.get("thought_signature"),
                is_server_tool_use=value.get("is_server_tool_use", False),
            )
        elif content_type == "tool_result":
            return _tool_result_content(
                value.get("id"),
                value.get("content"),
                interrupted=value.get("interrupted"),
                pinned=value.get("pinned", False),
                offload_handle=value.get("offload_handle"),
                delivered=value.get("delivered"),
            )
    elif isinstance(value, BaseContent):
        return value
    elif isinstance(value, str):
        return TextContent(text=value)
    elif isinstance(value, File):
        return FileContent(file=value)
    # By default try to convert whatever python object we have into a string.
    return TextContent(text=str(value))
