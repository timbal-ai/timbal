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
    # OpenAI Responses output items stored verbatim (hosted tool search, and the
    # pictures of the hosted image tool, OpenAI's and xAI's). Replayed as top-level
    # input items, never inside a message (to OpenAI a picture goes as a user
    # message of its own, see `_picture_made_input`); other APIs skip them.
    OPENAI_ITEMS: ClassVar[tuple[str, ...]] = ("tool_search_call", "tool_search_output", "image_generation_call")

    @override
    def to_openai_responses_input(self, role: str, **kwargs: Any) -> dict[str, Any] | None:
        """See base class."""
        if self.value.get("type") in self._ANTHROPIC_SERVER_BLOCKS:
            return None
        if self.value.get("type") == "image_generation_call":
            return _picture_made_input(self.value, as_item=kwargs.get("provider") == "xai")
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


def _picture_made_input(item: dict[str, Any], *, as_item: bool) -> dict[str, Any] | None:
    """A picture the hosted image tool made, as a later request takes it.

    xAI takes the item as it came (``as_item``; its docs' way to keep a picture
    editable without stored responses). OpenAI refuses it with ``store: false``
    (always, here: "Items are not persisted"), so there the picture goes in a
    user message, where the model sees it and its image tool can edit it;
    ``Message`` puts that after the turn's other items, so it never comes
    between a reasoning item and what the reasoning produced.
    """
    result = item.get("result")
    if not isinstance(result, str) or not result:
        return None
    if as_item:
        return {k: item[k] for k in ("type", "id", "status", "result") if k in item}
    head = result[:16]
    mime = "image/jpeg" if head.startswith("/9j/") else "image/webp" if head.startswith("UklGR") else "image/png"
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "The picture your image tool made:"},
            {"type": "input_image", "image_url": f"data:{mime};base64,{result}"},
        ],
    }
