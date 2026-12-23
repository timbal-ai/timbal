"""Offline CI contract for the three streaming APIs. SDKs are dev dependencies.

When a pinned SDK changes, decide what each new variant means for Timbal.
Keep progress and duplicates distinct from features we do not implement.
"""

from typing import Annotated, Literal, get_args, get_origin

from anthropic.types import ContentBlock, RawContentBlockDelta, RawMessageStreamEvent
from anthropic.types.raw_message_delta_event import Delta
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.responses import ResponseOutputItem, ResponseStreamEvent
from openai.types.responses.response_content_part_added_event import Part as AddedPart
from openai.types.responses.response_content_part_done_event import Part as DonePart
from openai.types.responses.response_output_message import Content
from timbal.collectors.impl.chat_completions import _Delta
from timbal.collectors.impl.messages import _DELTA_FIELDS, MESSAGE_EVENTS
from timbal.collectors.impl.responses import _TEXT_DELTAS
from timbal.types.content.custom import CustomContent


def variants(union):
    if get_origin(union) is Annotated:
        union = get_args(union)[0]
    kinds = set()
    for model in get_args(union):
        field = model.model_fields["type"].annotation
        assert get_origin(field) is Literal, model
        kinds.update(get_args(field))
    return kinds


def check(actual, *, handled, preserved=(), ignored=(), unsupported=()):
    groups = (handled, preserved, ignored, unsupported)
    classified = set().union(*groups)
    assert sum(map(len, groups)) == len(classified), "Duplicate classification"
    assert set(actual) == classified


def test_chat_completions_schema():
    check(
        ChatCompletionChunk.model_fields,
        handled={"choices", "model", "service_tier", "usage"},
        ignored={"id", "created", "object", "system_fingerprint"},
    )
    check(Choice.model_fields, handled={"delta", "finish_reason"}, ignored={"index", "logprobs"})
    check(ChoiceDelta.model_fields, handled=_Delta.__annotations__, ignored={"role"}, unsupported={"function_call"})
    check(ChoiceDeltaToolCall.model_fields, handled={"index", "id", "function"}, ignored={"type"})
    check(ChoiceDeltaToolCallFunction.model_fields, handled={"name", "arguments"})


def test_messages_schema():
    check(variants(RawMessageStreamEvent), handled=MESSAGE_EVENTS)
    check(variants(RawContentBlockDelta), handled={*_DELTA_FIELDS, "citations_delta"})
    check(Delta.model_fields, handled={"stop_reason"}, ignored={"stop_sequence"}, unsupported={"container"})
    check(
        variants(ContentBlock),
        handled={"text", "thinking", "tool_use", "server_tool_use"},
        preserved=CustomContent.MESSAGES_ONLY,
        unsupported={
            "web_fetch_tool_result",
            "code_execution_tool_result",
            "bash_code_execution_tool_result",
            "text_editor_code_execution_tool_result",
            "container_upload",
        },
    )


def test_response_items():
    check(variants(AddedPart), handled={"output_text", "refusal"}, ignored={"reasoning_text"})
    check(variants(DonePart), handled={"refusal"}, ignored={"output_text", "reasoning_text"})
    check(variants(Content), handled={"refusal"}, ignored={"output_text"})
    check(
        variants(ResponseOutputItem),
        handled={"function_call", "message", "reasoning", "web_search_call", "custom_tool_call"},
        preserved={"image_generation_call"},
        unsupported={
            "file_search_call",
            "computer_call",
            "compaction",
            "code_interpreter_call",
            "local_shell_call",
            "shell_call",
            "shell_call_output",
            "apply_patch_call",
            "apply_patch_call_output",
            "mcp_call",
            "mcp_list_tools",
            "mcp_approval_request",
        },
    )


def test_response_stream():
    check(
        variants(ResponseStreamEvent),
        handled={
            *_TEXT_DELTAS,
            "error",
            "response.failed",
            "response.created",
            "response.completed",
            "response.incomplete",
            "response.output_item.added",
            "response.output_item.done",
            "response.content_part.added",
            "response.content_part.done",
            "response.function_call_arguments.done",
            "response.refusal.done",
            "response.reasoning_summary_part.added",
            "response.output_text.annotation.added",
        },
        ignored={
            "response.queued",
            "response.in_progress",
            "response.output_text.done",
            "response.reasoning_summary_part.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_text.done",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.web_search_call.in_progress",
            "response.web_search_call.searching",
            "response.web_search_call.completed",
            "response.image_generation_call.in_progress",
            "response.image_generation_call.generating",
            "response.image_generation_call.partial_image",
            "response.image_generation_call.completed",
        },
        unsupported={
            "response.audio.delta",
            "response.audio.done",
            "response.audio.transcript.delta",
            "response.audio.transcript.done",
            "response.code_interpreter_call_code.delta",
            "response.code_interpreter_call_code.done",
            "response.code_interpreter_call.completed",
            "response.code_interpreter_call.in_progress",
            "response.code_interpreter_call.interpreting",
            "response.file_search_call.completed",
            "response.file_search_call.in_progress",
            "response.file_search_call.searching",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.mcp_call.completed",
            "response.mcp_call.failed",
            "response.mcp_call.in_progress",
            "response.mcp_list_tools.completed",
            "response.mcp_list_tools.failed",
            "response.mcp_list_tools.in_progress",
        },
    )
