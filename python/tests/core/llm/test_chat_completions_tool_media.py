"""Images (and PDF pages) in tool results on the Chat Completions path.

Gemini requires text-only tool results, so the builder moves attachments to one user message
after all tool results for that turn. BytePlus, Responses and Anthropic carry images in tool results.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from timbal.core.llm.chat_completions import move_tool_result_media, prepare_chat_completions_request
from timbal.core.llm.messages import prepare_messages_request
from timbal.core.llm.registry import _PROVIDERS
from timbal.core.llm.responses import prepare_responses_request
from timbal.types import File
from timbal.types.content import FileContent, TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
PNG = (FIXTURES / "test.png").read_bytes()


async def _empty_async_stream():
    return
    yield


def _capture_create():
    captured: dict = {}

    async def fake_create(**kwargs):
        captured.update(kwargs)
        return _empty_async_stream()

    return captured, fake_create


async def _drive(create_stream):
    async for _ in create_stream():
        pass


def _png() -> FileContent:
    return FileContent(file=File.validate(PNG, {"extension": ".png"}))


def _image_part(file_content: FileContent) -> dict:
    return {"type": "image_url", "image_url": {"url": file_content.file.to_data_url()}}


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _turn(*calls: tuple[str, str, list]) -> list[Message]:
    """One assistant turn calling each ``(id, name, result content)`` and one tool message per result."""
    assistant = Message(
        role="assistant", content=[ToolUseContent(id=cid, name=name, input={}) for cid, name, _ in calls]
    )
    results = [Message(role="tool", content=[ToolResultContent(id=cid, content=content)]) for cid, _, content in calls]
    return [assistant, *results]


async def _chat_messages(messages: list[Message], provider: str = "google") -> list[dict]:
    captured, fake_create = _capture_create()
    client = MagicMock()
    client.chat.completions.create = fake_create
    create_stream, _ = prepare_chat_completions_request(
        provider=provider,
        config=_PROVIDERS[provider],
        client=client,
        model_name="gemini-3.8-flash",
        request_headers={},
        system_prompt=None,
        messages=messages,
        tools=None,
        max_tokens=None,
        temperature=None,
        output_model=None,
        provider_params={},
    )
    await _drive(create_stream)
    return captured["messages"]


class TestChatCompletionsToolResultMedia:
    async def test_byteplus_keeps_images_in_their_tool_results(self):
        shot = _png()
        history = _turn(
            ("c1", "view", [TextContent(text="Before"), shot, TextContent(text="After")]),
            ("c2", "snapshot", [shot]),
        )
        sent = await _chat_messages(history, provider="byteplus")
        assert [m["role"] for m in sent] == ["assistant", "tool", "tool"]
        assert sent[1:] == [
            {"role": "tool", "tool_call_id": "c1", "content": [_text("Before"), _image_part(shot), _text("After")]},
            {"role": "tool", "tool_call_id": "c2", "content": [_image_part(shot)]},
        ]

    async def test_text_and_image(self):
        shot = _png()
        history = [
            Message(role="user", content=[TextContent(text="look")]),
            *_turn(("c1", "view", [TextContent(text="Opened."), shot])),
        ]
        sent = await _chat_messages(history)
        assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user"]
        assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": [_text("Opened.")]}
        assert sent[3] == {
            "role": "user",
            "content": [_text("Image returned by tool call c1 (view):"), _image_part(shot)],
        }

    async def test_images_only_leaves_a_note_in_the_tool_message(self):
        shot = _png()
        sent = await _chat_messages(_turn(("c1", "view", [shot])))
        assert sent[1] == {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [_text("The image is in the next message.")],
        }
        assert sent[2] == {
            "role": "user",
            "content": [_text("Image returned by tool call c1 (view):"), _image_part(shot)],
        }

    async def test_empty_text_counts_as_no_text(self):
        sent = await _chat_messages(_turn(("c1", "view", [TextContent(text="  "), _png(), _png()])))
        assert sent[1]["content"] == [_text("The 2 images are in the next message.")]
        assert sent[2]["content"][0] == _text("2 images returned by tool call c1 (view):")

    async def test_two_tool_calls_in_one_turn_share_one_user_message(self):
        first, second, third = _png(), _png(), _png()
        history = [
            Message(role="user", content=[TextContent(text="compare")]),
            *_turn(
                ("c1", "view", [TextContent(text="Page A."), first]),
                ("c2", "search", [TextContent(text="3 hits")]),
                ("c3", "read", [second, third]),
            ),
            Message(role="assistant", content=[TextContent(text="They match.")]),
            Message(role="user", content=[TextContent(text="thanks")]),
        ]
        sent = await _chat_messages(history)
        assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "tool", "user", "assistant", "user"]
        assert [m["tool_call_id"] for m in sent[2:5]] == ["c1", "c2", "c3"]
        assert sent[2]["content"] == [_text("Page A.")]
        assert sent[3]["content"] == [_text("3 hits")]
        assert sent[4]["content"] == [_text("The 2 images are in the next message.")]
        assert sent[5] == {
            "role": "user",
            "content": [
                _text("Image returned by tool call c1 (view):"),
                _image_part(first),
                _text("2 images returned by tool call c3 (read):"),
                _image_part(second),
                _image_part(third),
            ],
        }
        assert sent[6] == {"role": "assistant", "content": [_text("They match.")]}

    async def test_each_turn_gets_its_own_user_message(self):
        first, second = _png(), _png()
        history = [*_turn(("c1", "view", [first])), *_turn(("c2", "view", [second]))]
        sent = await _chat_messages(history)
        assert [m["role"] for m in sent] == ["assistant", "tool", "user", "assistant", "tool", "user"]
        assert sent[2]["content"] == [_text("Image returned by tool call c1 (view):"), _image_part(first)]
        assert sent[5]["content"] == [_text("Image returned by tool call c2 (view):"), _image_part(second)]

    async def test_user_message_after_the_tool_run_comes_after_the_images(self):
        history = [
            *_turn(("c1", "view", [_png()])),
            Message(role="user", content=[TextContent(text="also check the footer")]),
        ]
        sent = await _chat_messages(history)
        assert [m["role"] for m in sent] == ["assistant", "tool", "user", "user"]
        assert sent[2]["content"][0] == _text("Image returned by tool call c1 (view):")
        assert sent[3] == {"role": "user", "content": [_text("also check the footer")]}

    async def test_pdf_pages_move_as_images(self):
        pytest.importorskip("fitz")
        pdf = FileContent(file=File.validate((FIXTURES / "test.pdf").read_bytes(), {"extension": ".pdf"}))
        sent = await _chat_messages(_turn(("c1", "read", [TextContent(text="report.pdf, 2 pages"), pdf])))
        assert sent[1] == {"role": "tool", "tool_call_id": "c1", "content": [_text("report.pdf, 2 pages")]}
        label, *pages = sent[2]["content"]
        assert label == _text("2 images returned by tool call c1 (read):")
        assert [page["type"] for page in pages] == ["image_url", "image_url"]
        assert all(page["image_url"]["url"].startswith("data:image/png;base64,") for page in pages)

    async def test_text_only_results_are_sent_as_before(self):
        history = [
            Message(role="user", content=[TextContent(text="weather?")]),
            *_turn(("c1", "forecast", [TextContent(text="sunny")]), ("c2", "clock", [TextContent(text="9:40")])),
            Message(role="assistant", content=[TextContent(text="Sunny at 9:40.")]),
        ]
        sent = await _chat_messages(history)
        assert sent == [m.to_openai_chat_completions_input() for m in history]

    async def test_image_that_fails_validation_stays_as_text(self):
        broken = FileContent(file=File.validate(b"not-an-image", {"extension": ".png"}))
        sent = await _chat_messages(_turn(("c1", "view", [broken])))
        assert [m["role"] for m in sent] == ["assistant", "tool"]
        assert sent[1]["content"][0]["text"].startswith("[FILE ERROR: The image file could not be processed.")

    async def test_flatten_provider_gets_a_string_tool_message(self):
        shot = _png()
        sent = await _chat_messages(
            _turn(("c1", "view", [TextContent(text="Opened."), shot]), ("c2", "view", [_png()])), provider="sambanova"
        )
        assert sent[1] == {"role": "tool", "tool_call_id": "c1", "content": "Opened."}
        assert sent[2] == {"role": "tool", "tool_call_id": "c2", "content": "The image is in the next message."}
        # A user message with images stays a list, as an attached image does today.
        assert isinstance(sent[3]["content"], list)
        assert sent[3]["content"][:2] == [_text("Image returned by tool call c1 (view):"), _image_part(shot)]


class TestMoveToolResultMedia:
    @pytest.mark.parametrize("contract_pages", [1, 2])
    def test_interleaved_images_keep_their_document(self, contract_pages):
        images = [{"type": "image_url", "image_url": {"url": f"https://example.com/page-{i}.png"}} for i in (1, 2, 3)]
        refs = [_text(f"[Attachment {i}]") for i in (1, 2, 3)]
        contract, addendum = _text("Contract"), _text("Addendum")
        content = [contract, *images[:contract_pages], addendum, *images[contract_pages:]]
        tool = {"role": "tool", "tool_call_id": "c1", "content": content}

        result, attachments = move_tool_result_media([tool])

        assert result == {**tool, "content": [contract, *refs[:contract_pages], addendum, *refs[contract_pages:]]}
        assert attachments == {
            "role": "user",
            "content": [
                _text("3 images returned by tool call c1:"),
                refs[0], images[0],
                refs[1], images[1],
                refs[2], images[2],
            ],
        }

    def test_nothing_to_move_returns_the_same_dicts(self):
        messages = [
            {"role": "system", "content": "Be brief."},
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [_text("ok")]},
            {"role": "tool", "tool_call_id": "c2", "content": "plain string"},
        ]
        moved = move_tool_result_media(messages)
        assert moved == messages
        assert all(a is b for a, b in zip(moved, messages, strict=True))

    def test_does_not_mutate_its_input(self):
        tool = {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [_text("ok"), {"type": "image_url", "image_url": {"url": "u"}}],
        }
        before = {**tool, "content": list(tool["content"])}
        move_tool_result_media([tool])
        assert tool == before

    def test_other_media_is_moved_under_a_generic_label(self):
        audio = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "listen", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [audio]},
        ]
        assert move_tool_result_media(messages)[1:] == [
            {"role": "tool", "tool_call_id": "c1", "content": [_text("The output is in the next message.")]},
            {"role": "user", "content": [_text("Output returned by tool call c1 (listen):"), audio]},
        ]

    def test_call_without_its_assistant_turn_is_labelled_by_id(self):
        # e.g. compaction dropped the assistant message that made the call
        image = {"type": "image_url", "image_url": {"url": "u"}}
        moved = move_tool_result_media([{"role": "tool", "tool_call_id": "c9", "content": [image]}])
        assert moved[1] == {"role": "user", "content": [_text("Image returned by tool call c9:"), image]}


class TestOtherApisUnchanged:
    """Responses and Anthropic take images inside the tool result: no user message is added."""

    async def test_responses_keeps_the_image_in_the_function_call_output(self):
        shot = _png()
        history = [
            Message(role="user", content=[TextContent(text="look")]),
            *_turn(("c1", "view", [TextContent(text="Opened."), shot])),
        ]
        captured, fake_create = _capture_create()
        client = MagicMock()
        client.responses.create = fake_create
        create_stream, _ = prepare_responses_request(
            provider="openai",
            client=client,
            model_name="gpt-5.4-mini",
            request_headers={},
            system_prompt=None,
            messages=history,
            tools=None,
            max_tokens=None,
            temperature=None,
            output_model=None,
            provider_params={},
        )
        await _drive(create_stream)
        assert captured["input"] == [item for m in history for item in m.to_openai_responses_input()]
        assert captured["input"][-1] == {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "Opened."},
                {"type": "input_image", "image_url": shot.file.to_data_url()},
            ],
        }

    async def test_anthropic_keeps_the_image_in_the_tool_result(self):
        history = [
            Message(role="user", content=[TextContent(text="look")]),
            *_turn(("c1", "view", [TextContent(text="Opened."), _png()])),
        ]
        captured, fake_create = _capture_create()
        client = MagicMock()
        client.messages.create = fake_create
        create_stream, _ = prepare_messages_request(
            client=client,
            model_name="claude-haiku-5-5",
            request_headers={},
            system_prompt=None,
            messages=history,
            tools=None,
            max_tokens=100,
            temperature=None,
            output_model=None,
            provider_params={},
        )
        await _drive(create_stream)
        assert captured["messages"] == [m.to_anthropic_input() for m in history]
        last = captured["messages"][-1]
        assert last["role"] == "user"
        assert [block["type"] for block in last["content"]] == ["tool_result"]
        assert [block["type"] for block in last["content"][0]["content"]] == ["text", "image"]
