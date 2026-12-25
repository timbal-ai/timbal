from types import MappingProxyType
from typing import Any, Literal

from pydantic import (
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    SerializationInfo,
    TypeAdapter,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
)
from pydantic_core import CoreSchema, core_schema

from .content import (
    CustomContent,
    HostedImageContent,
    TextContent,
    ThinkingContent,
    ToolResultContent,
    ToolUseContent,
    content_factory,
)

# Shared empty view returned by the ``metadata`` property when unset. Never
# stored on the instance — MappingProxyType is not deepcopy/pickle-safe, and
# voice/tracing deepcopy live Message graphs in memory.
_EMPTY_METADATA: MappingProxyType[str, Any] = MappingProxyType({})

# Runtime-injected control messages (not human utterances). Consumers that paint
# chat transcripts should filter ``source == "runtime"`` rather than sniffing text.
RUNTIME_SOURCE = "runtime"
BACKGROUND_TASK_COMPLETED_KIND = "background_task_completed"
SESSION_EVENT_KIND = "session_event"
# A message the user posted to a session (not runtime: transcripts show it).
USER_MESSAGE_KIND = "user_message"

_SENTENCE_END = frozenset(".!?…。！？")


def provider_visible_text(text: str, *, interrupted: bool) -> str:
    """Text a model provider should see for this block.

    A mid-sentence interrupted reply is otherwise a normal assistant message,
    and smaller models copy that cut and stop after a few tokens. A finished
    sentence stays as the caller heard it. The marker is not stored and is
    not spoken.
    """
    if not interrupted:
        return text
    body = text.rstrip()
    if not body or body[-1] in _SENTENCE_END:
        return text
    return f"{body} [interrupted]"


def _append_anthropic_content_blocks(
    target: list[dict[str, Any]], anthropic_input: dict[str, Any] | list[dict[str, Any]]
) -> None:
    """Append Anthropic content blocks, dropping empty text (API rejects text: '') and
    blocks a content type declined to serialize (``None``)."""
    if anthropic_input is None:
        return
    if isinstance(anthropic_input, list):
        for block in anthropic_input:
            _append_anthropic_content_blocks(target, block)
        return
    if anthropic_input.get("type") == "text" and not anthropic_input.get("text"):
        return
    target.append(anthropic_input)


class Message:
    """A class representing a message in a conversation with an LLM.

    This class handles messages for both OpenAI and Anthropic formats, providing
    conversion methods between different message formats and validation logic.

    Attributes:
        role: The role of the message sender
        content: The content of the message, which can include text and tool interactions
        stop_reason: The reason the LLM stopped generating (only for assistant messages).
            Provider-specific values:
            - Anthropic: 'end_turn', 'max_tokens', 'stop_sequence', 'tool_use', 'pause_turn', 'refusal'
            - OpenAI Chat Completions: 'stop', 'length', 'tool_calls', 'content_filter', 'function_call'
            - OpenAI Responses: 'completed', 'max_output_tokens', 'content_filter', etc.
        metadata: Optional bag for runtime annotations (not sent to LLM providers).
            Background completion notices use ``{"source": "runtime", "kind": "..."}``.
    """

    __slots__ = ("role", "content", "stop_reason", "_metadata", "_cached_dump", "_cached_dump_len", "__weakref__")

    def __init__(
        self,
        role: Any,
        content: Any,
        stop_reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a Message instance.

        Args:
            role: The role of the message sender
            content: The content of the message
            stop_reason: The reason the LLM stopped generating (optional, only for assistant messages)
            metadata: Optional runtime annotations (omitted from provider wire formats)
        """
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "stop_reason", stop_reason)
        # Store None (not MappingProxyType) when empty so deepcopy/pickle of
        # Message graphs used by tracing providers keeps working.
        object.__setattr__(self, "_metadata", dict(metadata) if metadata else None)
        # Serialized-form cache (see timbal.utils.serialization). Long
        # conversations re-dump the same Message objects on every turn
        # (span input dump, memory dump, LLM input dump). In-place content
        # appends (e.g. synthesized server tool results) are caught by
        # validating the cache against len(content); replacing a field drops
        # it (__setattr__); editing a content block in place needs
        # invalidate_message_dump_caches().
        object.__setattr__(self, "_cached_dump", None)
        object.__setattr__(self, "_cached_dump_len", -1)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name not in ("_cached_dump", "_cached_dump_len"):
            # Replaced content can keep len(content), which the length check alone would serve stale.
            object.__setattr__(self, "_cached_dump", None)
            object.__setattr__(self, "_cached_dump_len", -1)

    @property
    def metadata(self) -> MappingProxyType[str, Any] | dict[str, Any]:
        """Runtime annotations. Empty messages share a read-only view (no alloc)."""
        return self._metadata if self._metadata is not None else _EMPTY_METADATA

    def __str__(self) -> str:
        parts = [f"role={self.role}", f"content={self.content}"]
        if self.stop_reason:
            parts.append(f"stop_reason={self.stop_reason}")
        if self._metadata:
            parts.append(f"metadata={self._metadata}")
        return f"Message({', '.join(parts)})"

    __repr__ = __str__

    def is_runtime(self) -> bool:
        """True when this message is a runtime control signal, not a human utterance."""
        md = self._metadata
        return md is not None and md.get("source") == RUNTIME_SOURCE

    def to_openai_responses_input(self, provider: str | None = None) -> list[dict[str, Any]]:
        """Convert the message to OpenAI's responses api expected input format.

        Content order is wire order: a ``message`` item is flushed whenever a top-level
        item (``reasoning``, ``function_call``, ``function_call_output``) follows it, so
        an assistant preamble replays *before* the tool call it introduced instead of
        after every call of the turn. Assistant text also splits into one ``message``
        per ``phase`` (``commentary`` / ``final_answer``) and carries it — GPT-5.4+
        read a dropped phase as "this preamble was the final answer".

        ``provider``: the API the input is for (``openai``, ``xai``), where an
        item replays differently (a hosted image tool's picture). A picture
        that replays as a user message goes after the message's other items.
        """
        inputs: list[dict[str, Any]] = []
        message_content: list[dict[str, Any]] = []
        message_phase: str | None = None
        trailing: list[dict[str, Any]] = []
        image_reasoning: set[int] = set()

        def flush() -> None:
            nonlocal message_content, message_phase
            if message_content:
                # Role here should only be 'user' or 'assistant'
                item: dict[str, Any] = {"role": self.role, "content": message_content}
                if self.role == "assistant" and message_phase:
                    item["phase"] = message_phase
                inputs.append(item)
            message_content = []
            message_phase = None

        def add_part(part: dict[str, Any], phase: str | None) -> None:
            nonlocal message_phase
            if message_content and phase != message_phase:
                flush()
            message_phase = phase
            message_content.append(part)

        for content_item in self.content:
            if isinstance(content_item, ToolUseContent | ToolResultContent):
                item_input = content_item.to_openai_responses_input()
                if item_input is not None:
                    flush()
                    inputs.append(item_input)
            elif isinstance(content_item, ThinkingContent):
                item_input = content_item.to_openai_responses_input(role=self.role)
                if item_input is None:
                    continue
                # An OpenAI reasoning item (`rs_…` + encrypted payload) is a top-level
                # input item like a function_call, not a part of a `message`. It must
                # precede the function_call it produced, which content order guarantees.
                if item_input.get("type") == "reasoning":
                    flush()
                    inputs.append(item_input)
                else:
                    add_part(item_input, None)
            else:
                if isinstance(content_item, HostedImageContent) and self.role == "assistant":
                    kind = "image_generation_call"
                    item_input = content_item.replay(provider)
                elif isinstance(content_item, CustomContent):
                    kind = content_item.value.get("type")
                    item_input = content_item.to_openai_responses_input(role=self.role, provider=provider)
                else:
                    kind = None
                    item_input = content_item.to_openai_responses_input(role=self.role)
                if kind == "image_generation_call" and (item_input is None or item_input.get("role") == "user"):
                    if inputs and not message_content and inputs[-1].get("type") == "reasoning":
                        image_reasoning.add(len(inputs) - 1)
                if item_input is None:
                    continue
                if kind in CustomContent.OPENAI_ITEMS:
                    if item_input.get("role") == "user" and self.role != "user":
                        trailing.append(item_input)
                        continue
                    flush()
                    inputs.append(item_input)
                    continue
                if isinstance(content_item, TextContent) and isinstance(item_input, dict):
                    item_input = {
                        **item_input,
                        "text": provider_visible_text(
                            item_input.get("text", ""),
                            interrupted=bool(self.metadata.get("interrupted")),
                        ),
                    }
                phase = getattr(content_item, "phase", None) if self.role == "assistant" else None
                add_part(item_input, phase)
        flush()
        # A stateless reasoning item needs a following assistant output. Its hosted picture
        # became a user message; keep the reasoning only if another assistant output follows.
        for index in sorted(image_reasoning, reverse=True):
            if index + 1 == len(inputs) or inputs[index + 1].get("type") == "reasoning":
                del inputs[index]
        return inputs + trailing

    def to_openai_chat_completions_input(
        self,
        *,
        reasoning_as: Literal["omit", "reasoning_content"] = "omit",
    ) -> dict[str, Any] | None:
        """Convert the message to OpenAI's chat completions api expected input format.

        Args:
            reasoning_as: How to serialize ``ThinkingContent``:
                - ``"omit"`` (default): drop thinking from the outbound message. Matches
                  Vercel AI SDK / LiteLLM defaults — do not dump CoT into visible ``content``.
                - ``"reasoning_content"``: top-level ``reasoning_content`` string for
                  providers that round-trip it (Moonshot, Fireworks, DeepSeek-style, etc.).
        """
        role = self.role
        # OpenAI chat completions api expects tool calls to be in a separate field in the message.
        content = []
        tool_calls = []
        reasoning_parts: list[str] = []
        for content_item in self.content:
            if isinstance(content_item, ToolUseContent):
                tool_call = content_item.to_openai_chat_completions_input()
                if tool_call is not None:
                    tool_calls.append(tool_call)
            elif isinstance(content_item, ToolResultContent):
                return content_item.to_openai_chat_completions_input()
            elif isinstance(content_item, ThinkingContent):
                if content_item.thinking and reasoning_as == "reasoning_content":
                    reasoning_parts.append(content_item.thinking)
            else:
                if self.role == "assistant" and isinstance(content_item, HostedImageContent):
                    continue
                openai_input = content_item.to_openai_chat_completions_input()
                if openai_input is None:
                    continue
                if isinstance(content_item, TextContent) and isinstance(openai_input, dict):
                    openai_input = {
                        **openai_input,
                        "text": provider_visible_text(
                            openai_input.get("text", ""),
                            interrupted=bool(self.metadata.get("interrupted")),
                        ),
                    }
                # Enabling splitting files into multiple pages or chunks.
                if isinstance(openai_input, list):
                    content.extend(openai_input)
                else:
                    content.append(openai_input)
        openai_input = {
            "role": role,
        }
        if len(content):
            openai_input["content"] = content
        if len(tool_calls):
            openai_input["tool_calls"] = tool_calls
        if reasoning_parts:
            openai_input["reasoning_content"] = "".join(reasoning_parts)
        if len(openai_input) == 1:
            # Every content item was skipped (e.g. server-side tool blocks on
            # cross-provider replay, or thinking-only turns with omit). A bare
            # role dict is invalid for the API — drop the turn entirely.
            return None
        return openai_input

    def to_anthropic_input(self) -> dict[str, Any]:
        """Convert the message to Anthropic's expected input format."""
        content: list[dict[str, Any]] = []
        interrupted = bool(self.metadata.get("interrupted"))
        for content_item in self.content:
            if self.role == "assistant" and isinstance(content_item, HostedImageContent):
                continue
            block = content_item.to_anthropic_input()
            if isinstance(content_item, TextContent) and isinstance(block, dict) and block.get("type") == "text":
                block = {**block, "text": provider_visible_text(block.get("text", ""), interrupted=interrupted)}
            _append_anthropic_content_blocks(content, block)
        # Anthropic doesn't accept the tool role. We must send this under the user role.
        role = self.role
        if role == "tool":
            role = "user"
        return {
            "role": role,
            "content": content,
        }

    async def load(self, client: Any = None) -> None:
        """Eagerly load all file content in this message concurrently.

        Args:
            client: Optional shared httpx.AsyncClient for connection reuse across messages.
        """
        import asyncio

        from .content import FileContent

        unloaded = [
            c.file
            for c in self.content
            if isinstance(c, FileContent) and object.__getattribute__(c.file, "__fileobj__") is None
        ]
        if not unloaded:
            return
        if client is not None:
            await asyncio.gather(*(f.load(client=client) for f in unloaded))
        else:
            import httpx

            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as own_client:
                await asyncio.gather(*(f.load(client=own_client) for f in unloaded))

    def collect_text(self) -> str:
        """Collect all text from the message content."""
        message_text = ""
        for content in self.content:
            if isinstance(content, TextContent):
                message_text += content.text + "\n\n"
        return message_text.strip()

    def closing_text(self) -> str:
        """Return the trailing contiguous run of text blocks (the closing report).

        Scans content backwards and keeps the last contiguous sequence of
        ``TextContent``. Stops at a ``ToolUseContent`` only after at least one
        text block has been collected — so a turn that ends mid-edit (trailing
        tool calls from token limit / cancellation) still yields its prose.
        Non-text, non-tool blocks (thinking, tool results, files, etc.) are
        skipped without breaking the run.
        """
        parts: list[str] = []
        for content in reversed(self.content):
            if isinstance(content, TextContent):
                parts.append(content.text)
            elif isinstance(content, ToolUseContent) and parts:
                break
        parts.reverse()
        return "\n\n".join(p for p in parts if p).strip()

    def without_empty_text_blocks(self) -> "Message | None":
        """Drop ``TextContent`` with empty text (invalid for Anthropic; see DEBUG2)."""
        # Most entries in a loaded history are already clean. Only allocate a replacement on a match.
        if not self.content:
            return None
        for block in self.content:
            if isinstance(block, TextContent) and block.text == "":
                break
        else:
            return self
        kept = [c for c in self.content if not (isinstance(c, TextContent) and c.text == "")]
        if not kept:
            return None
        return Message(
            role=self.role,
            content=kept,
            stop_reason=self.stop_reason,
            metadata=dict(self.metadata) if self.metadata else None,
        )

    @classmethod
    def validate(
        cls,
        value: ValidatorFunctionWrapHandler,
        _info: dict | ValidationInfo | None = None,
        *,
        from_history: bool = False,
    ) -> "Message":
        """Validate and convert inputs into a Message instance."""
        # Don't recurse if we're already dealing with a Message instance
        if isinstance(value, Message):
            return value
        if isinstance(value, dict):
            # Only treat a dict as a message envelope when it actually looks like one.
            # Every internal envelope producer (Message.serialize, collectors, agent)
            # emits both "role" and "content", so require both to avoid misclassifying
            # arbitrary payload dicts (which commonly carry a lone "content"/"role" key).
            if "role" in value and "content" in value:
                role = value.get("role", "user")
                content = value.get("content", None)
                stop_reason = value.get("stop_reason", None)
                metadata = value.get("metadata", None)
                if not isinstance(content, list):
                    content = [content]
                content = [content_factory(item, from_history=from_history) for item in content]
                if metadata is not None and not isinstance(metadata, dict):
                    metadata = None
                return cls(role=role, content=content, stop_reason=stop_reason, metadata=metadata)
            # Arbitrary payload (e.g. a tool's dict output wired straight into a prompt):
            # stringify the whole dict via content_factory instead of silently dropping
            # it to the literal "None" (which is what the envelope path used to produce).
            return cls(role="user", content=[content_factory(value)])
        return cls.validate(
            {
                "role": "user",
                "content": value,
            }
        )

    @classmethod
    def serialize(cls, value: Any, _info: dict | SerializationInfo | None = None) -> str:
        """Serialize a Message instance into a dictionary format."""
        # When creating a model with fields with File type that are nullable,
        # pydantic will pass None as the value to File.serialize.
        if value is None:
            return None
        if not isinstance(value, cls):
            raise ValueError("Cannot serialize a non-message object.")
        result = {
            "role": value.role,
            "content": value.content,
        }
        # Only include optional fields when set (avoid breaking existing serialization)
        if value.stop_reason is not None:
            result["stop_reason"] = value.stop_reason
        if value.metadata:
            # Copy so mutating the envelope cannot change the live Message
            # (dump() already copies; serialize must match).
            result["metadata"] = dict(value.metadata)
        return result

    @classmethod
    def __get_pydantic_json_schema__(cls, _core_schema: CoreSchema, _handler: GetJsonSchemaHandler) -> dict[str, Any]:
        """Defines what this type should be in openapi.json."""
        # https://docs.pydantic.dev/2.8/errors/usage_errors/#custom-json-schema
        json_schema = {
            "title": "TimbalMessage",  # This becomes the type name in most generators
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": ["user", "assistant", "tool", "system"],
                },
                "content": {
                    "type": "array",
                    "items": {},  # Keep it open/generic for now.
                },
                "metadata": {
                    "type": "object",
                    "additionalProperties": True,
                },
            },
        }
        return json_schema

    @classmethod
    def __get_pydantic_core_schema__(cls, _source: type[Any], _handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        """Defines how to serialize this type in the core schema."""
        return core_schema.with_info_plain_validator_function(
            cls.validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                cls.serialize,
                info_arg=True,
                when_used="always",
            ),
        )


message_model_schema = TypeAdapter(Message).json_schema()
