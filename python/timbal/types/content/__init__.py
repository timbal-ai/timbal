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


def content_factory(value: Any) -> BaseContent:
    """Factory method to interpret any python object into a BaseContent object that can be sent to LLMs."""
    if isinstance(value, BaseContent):
        return value
    elif isinstance(value, str):
        return TextContent(text=value)
    elif isinstance(value, File):
        return FileContent(file=value)
    elif isinstance(value, dict):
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
            return FileContent(file=File(value.get("file")), name=value.get("name"))
        elif content_type == "tool_use":
            return ToolUseContent(
                id=value.get("id"), 
                name=value.get("name"), 
                input=value.get("input"),
                thought_signature=value.get("thought_signature"),
                is_server_tool_use=value.get("is_server_tool_use", False),
            )
        elif content_type == "tool_result":
            tool_result_content = value.get("content")
            if not isinstance(tool_result_content, list):
                tool_result_content = [tool_result_content]
            return ToolResultContent(
                id=value.get("id"),
                # TODO Change this
                content=[content_factory(item) for item in tool_result_content],
                interrupted=value.get("interrupted"),
                pinned=value.get("pinned", False),
                offload_handle=value.get("offload_handle"),
                delivered=value.get("delivered"),
            )
    # By default try to convert whatever python object we have into a string.
    return TextContent(text=str(value))
