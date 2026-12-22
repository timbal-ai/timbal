"""OpenAI Chat Completions request adapter.

Serves every OpenAI-compatible provider (google, groq, togetherai, cerebras,
fireworks, moonshot, sambanova, xiaomi, byteplus, ...) plus openai/xai when
``TIMBAL_OPENAI_API`` is set to the legacy Chat Completions mode. Provider
quirks (reasoning content, stream options, text flattening) come from the
router's ``_ProviderConfig``.
"""

from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from ...types.message import Message
from ...utils import transform_schema
from .auto import AUTO_PROVIDER, auto_metadata
from .prompt_cache import SystemPrompt, apply_openai_prompt_cache_key, openai_chat_system_message

if TYPE_CHECKING:
    from pydantic import BaseModel

    from ..runnable import Runnable
    from .registry import _ProviderConfig


def _call_name(call: tuple[int, int, str | None] | None, position: int, total: int) -> str:
    """Name a tool result in a label by its tool and which of the assistant turn's calls it answers.

    ``call`` is (place among the turn's calls, number of calls, tool name), from the assistant
    message: the order the model wrote its calls in, which results do not keep (they are added as
    they finish). A result whose call is not in the preceding assistant message (a history built by
    hand or passed as ``messages=``) gets its place among the results instead. Never the call id: a model can read an id as content. GPT-4o mini,
    asked for a code shown in a tool's image, answered with the first characters of the id in the
    label before it.
    """
    if call is not None:
        index, n_calls, tool_name = call
        name = f"the {tool_name} tool" if tool_name else "the tool"
        return name + (f" (call {index} of {n_calls})" if n_calls > 1 else "")
    return f"tool result {position} of {total}" if total > 1 else "the tool"


def _tool_media_text(call: str, total: int, parts: list[dict[str, Any]]) -> tuple[str, str]:
    """(label put before a result's parts in the user message, note for a tool message left with no text)."""
    n_images = sum(1 for part in parts if part.get("type") == "image_url")
    if n_images != len(parts):
        what, where = "Output", "The output is"
    elif n_images == 1:
        what, where = "Image", "The image is"
    else:
        what, where = f"{n_images} images", f"The {n_images} images are"
    if total > 1:
        # Name the label too: the notes of several media-only results are otherwise the same text.
        note = f'{where} in the user message after the tool results, labelled "{call}".'
    else:
        note = f"{where} in the user message after this tool result."
    return f"{what} returned by {call}:", note


def _text_follows_media(content: list[dict[str, Any]]) -> bool:
    """Whether a part with visible text comes after an attachment."""
    seen_media = False
    for part in content:
        if part.get("type") != "text":
            seen_media = True
        elif seen_media and (part.get("text") or "").strip():
            return True
    return False


def _reference_interleaved_media(
    content: list[dict[str, Any]], number: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Put the same numbered reference at the original position and beside the moved attachment.

    ``number`` is the last reference used for an earlier result of the turn: the references share
    the one user message, so they continue across results instead of starting again at 1.
    """
    tool_parts = []
    attachments = []
    for part in content:
        if part.get("type") == "text":
            tool_parts.append(part)
        else:
            number += 1
            reference = {"type": "text", "text": f"[Attachment {number}]"}
            tool_parts.append(reference)
            attachments.extend((reference, part))
    return tool_parts, attachments, number


def _move_run_media(run: list[dict[str, Any]], calls: dict[str, tuple[int, int, str | None]]) -> list[dict[str, Any]]:
    """The tool messages of one run with their media moved out, then the user message holding it."""
    out: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    number = 0
    for position, message in enumerate(run, 1):
        content = message.get("content")
        if not isinstance(content, list):
            out.append(message)
            continue
        text_parts = [part for part in content if part.get("type") == "text"]
        media = [part for part in content if part.get("type") != "text"]
        if not media:
            out.append(message)
            continue
        call = _call_name(calls.get(message.get("tool_call_id")), position, len(run))
        label, note = _tool_media_text(call, len(run), media)
        if not any((part.get("text") or "").strip() for part in text_parts):
            text_parts = [{"type": "text", "text": note}]
        elif _text_follows_media(content):
            # A caption follows an attachment. Keep their relative positions visible.
            text_parts, media, number = _reference_interleaved_media(content, number)
        out.append({**message, "content": text_parts})
        moved.append({"type": "text", "text": label})
        moved.extend(media)
    if moved:
        out.append({"role": "user", "content": moved})
    return out


def move_tool_result_media(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move the parts a ``role: tool`` message cannot carry into a ``role: user`` message.

    For providers that require text-only tool results, the attachments of a run of tool messages
    (the results answering one assistant turn) go into one user message right after the run, each
    result's parts after a label naming its tool and, when the turn made several calls, which call
    it answers. Text stays in the tool message, with numbered references when text follows an
    attachment, and a tool message left without text gets a note saying where its attachments went
    (naming their label when the run has several results). Messages with nothing to move come back
    as the same dicts.
    """
    out: list[dict[str, Any]] = []
    calls: dict[str, tuple[int, int, str | None]] = {}
    run: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "tool":
            run.append(message)
            continue
        if run:
            out.extend(_move_run_media(run, calls))
            run = []
        if message.get("role") == "assistant":
            tool_calls = [call for call in message.get("tool_calls") or () if call.get("id")]
            calls = {
                call["id"]: (index, len(tool_calls), (call.get("function") or {}).get("name"))
                for index, call in enumerate(tool_calls, 1)
            }
        out.append(message)
    if run:
        out.extend(_move_run_media(run, calls))
    return out


def prepare_chat_completions_request(
    *,
    provider: str,
    config: "_ProviderConfig",
    client: Any,
    model_name: str,
    request_headers: dict[str, str],
    system_prompt: str | SystemPrompt | None,
    messages: list[Message],
    tools: "list[Runnable] | None",
    max_tokens: int | None,
    temperature: float | None,
    output_model: "type[BaseModel] | None",
    provider_params: dict[str, Any],
) -> tuple[Callable[[], AsyncIterator[Any]], str]:
    """Build the Chat Completions kwargs and return (create_stream, context_label)."""
    chat_completions_messages = []
    system_message = openai_chat_system_message(system_prompt)
    if system_message is not None:
        chat_completions_messages.append(system_message)
    reasoning_as = "reasoning_content" if config.supports_chat_reasoning_content else "omit"
    for message in messages:
        chat_completions_message = message.to_openai_chat_completions_input(reasoning_as=reasoning_as)
        # None = turn with no exportable payload (e.g. only server-side tool
        # blocks after a cross-provider switch) — skip it.
        if chat_completions_message is not None:
            chat_completions_messages.append(chat_completions_message)
    if not config.supports_chat_tool_media:
        chat_completions_messages = move_tool_result_media(chat_completions_messages)

    # Some providers have incomplete OpenAI chat completions support.
    # Flatten text-only content arrays to plain strings for compatibility.
    if config.flatten_text_content:
        for msg in chat_completions_messages:
            content = msg.get("content")
            if isinstance(content, list) and all(
                isinstance(item, dict) and item.get("type") == "text" for item in content
            ):
                msg["content"] = "\n".join(item["text"] for item in content)

    chat_completions_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": chat_completions_messages,
        "stream": True,
    }

    if config.supports_stream_options:
        chat_completions_kwargs["stream_options"] = {"include_usage": True}

    if tools:
        chat_completions_tools = [tool.openai_chat_completions_schema for tool in tools]
        if chat_completions_tools:
            chat_completions_kwargs["tools"] = chat_completions_tools

    if max_tokens:
        chat_completions_kwargs["max_completion_tokens"] = max_tokens

    if temperature is not None:
        chat_completions_kwargs["temperature"] = temperature

    if output_model is not None:
        chat_completions_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": output_model.__name__,
                "schema": transform_schema(output_model),
                "strict": True,
            },
        }

    # provider_params may carry extra tool defs; merge them with the client
    # tools instead of letting dict.update clobber the generated list.
    provider_params = dict(provider_params)
    extra_tools = provider_params.pop("tools", None)
    extra_headers = {**(provider_params.pop("extra_headers", None) or {}), **request_headers}
    # Pop the session key before update so Groq (no key; automatic prefix cache
    # on GPT-OSS only) never receives prompt_cache_key.
    apply_openai_prompt_cache_key(provider, chat_completions_kwargs, provider_params)
    chat_completions_kwargs.update(provider_params)
    if extra_tools:
        chat_completions_kwargs["tools"] = [*chat_completions_kwargs.get("tools", []), *extra_tools]

    # ``timbal/auto``: the attachments on the latest user turn ride on
    # ``metadata.timbal_attachments`` (standard chat-completions field), since
    # documents go upstream as text. The platform removes ``timbal_*`` keys;
    # other ``metadata`` is forwarded.
    if provider == AUTO_PROVIDER:
        routing = auto_metadata(messages)
        if routing:
            existing = chat_completions_kwargs.get("metadata")
            chat_completions_kwargs["metadata"] = {**(existing if isinstance(existing, dict) else {}), **routing}

    async def _create_stream():
        res = await client.chat.completions.create(extra_headers=extra_headers, **chat_completions_kwargs)
        try:
            async for chunk in res:
                yield chunk
        finally:
            if hasattr(res, "aclose"):
                await res.aclose()

    return _create_stream, f"{provider} Chat Completions"
