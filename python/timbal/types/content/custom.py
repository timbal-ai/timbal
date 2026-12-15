from typing import Any, ClassVar, Literal

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from .base import BaseContent


class CustomContent(BaseContent):
    """Custom content type for chat messages."""
    type: Literal["custom"] = "custom"
    value: dict[str, Any] 

    # Anthropic server-side tool result blocks stored verbatim in memory (see
    # AnthropicCollector.result()). Meaningless to other APIs — skip on
    # cross-provider replay instead of sending an unknown block type.
    _ANTHROPIC_SERVER_BLOCKS = ("web_search_tool_result", "tool_search_tool_result")
    # Hosted output items replay at the top level. Completed pictures from current
    # collectors use HostedImageContent; older callers may still pass the raw item.
    OPENAI_ITEMS: ClassVar[tuple[str, ...]] = ("tool_search_call", "tool_search_output", "image_generation_call")

    @override
    def to_openai_responses_input(self, role: str, **kwargs: Any) -> dict[str, Any] | None:
        """See base class."""
        if self.value.get("type") in self._ANTHROPIC_SERVER_BLOCKS:
            return None
        if self.value.get("type") == "image_generation_call":
            from .hosted_image import HostedImageContent, responses_content

            picture = responses_content(self.value)
            return picture.replay(kwargs.get("provider")) if isinstance(picture, HostedImageContent) else None
        return self.value

    @override
    def to_openai_chat_completions_input(self, **kwargs: Any) -> dict[str, Any] | None:
        """See base class."""
        if self.value.get("type") in self._ANTHROPIC_SERVER_BLOCKS + self.OPENAI_ITEMS:
            return None
        return self.value

    @override
    def to_anthropic_input(self, **kwargs: Any) -> dict[str, Any] | None:
        """See base class."""
        if self.value.get("type") in self.OPENAI_ITEMS:
            return None
        return self.value
