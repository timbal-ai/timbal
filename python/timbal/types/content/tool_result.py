from typing import Any, Literal

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from .base import BaseContent
from .file import FileContent
from .text import TextContent


class ToolResultContent(BaseContent):
    """Tool result content type for chat messages."""
    type: Literal["tool_result"] = "tool_result"
    id: str
    content: list[TextContent | FileContent]
    interrupted: bool | None = None
    """Whether this is a runtime placeholder for a missing outcome. Older traces lack this flag."""
    pinned: bool = False
    """When True, memory compaction must never drop or truncate this result (nor orphan its
    paired tool_use). Used to keep durable context — e.g. loaded skill documentation — alive
    for as long as the conversation lives. Internal hint only: never serialized to providers."""
    offload_handle: str | None = None
    """Set when the original result was offloaded to an OffloadStore and replaced with a
    placeholder + handle (see ``timbal.core.tool_result_offload``). Compaction treats these
    results as already compacted. Internal hint only: never serialized to providers."""
    delivered: str | None = None
    """The text this call showed the user (``Agent(delivery="tool")``'s ``send_message``, or a slash
    command's answer: the start of it, and empty when the user received only its files). It is the
    conversation, not tool output: compaction keeps the call and this result instead of dropping
    them. None: nothing was delivered. Internal hint only: never serialized to providers."""

    @override
    def to_openai_responses_input(self, **kwargs: Any) -> dict[str, Any]:
        """See base class."""
        return {
            "type": "function_call_output",
            "call_id": self.id,
            "output": [item.to_openai_responses_input(role="tool") for item in self.content]
        }

    @override
    def to_openai_chat_completions_input(self, **kwargs: Any) -> dict[str, Any]:
        """See base class.

        Keep the parts in their original order. The Chat Completions request builder moves
        media into a user message for providers that require text-only tool results.
        """
        content: list[dict[str, Any]] = []
        for item in self.content:
            part = item.to_openai_chat_completions_input()
            # A PDF converts to one image per page, an .eml to its attachments and body.
            if isinstance(part, list):
                content.extend(part)
            else:
                content.append(part)
        return {
            "role": "tool",
            "tool_call_id": self.id,
            "content": content,
        }

    @override
    def to_anthropic_input(self, **kwargs: Any) -> dict[str, Any]:
        """See base class."""
        nested: list[dict[str, Any]] = []
        for item in self.content:
            block = item.to_anthropic_input()
            if block is None or (block.get("type") == "text" and not block.get("text")):
                continue
            nested.append(block)
        return {
            "type": "tool_result",
            "tool_use_id": self.id,
            "content": nested,
        }
