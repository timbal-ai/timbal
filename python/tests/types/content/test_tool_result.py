from pathlib import Path

import pytest
from timbal.types import File
from timbal.types.content import FileContent, TextContent, ToolResultContent, content_factory


def test_basic_tool_result_content_validation() -> None:
    content = content_factory({"type": "tool_result", "id": "123", "content": [TextContent(text="Hello, World!")]})
    assert isinstance(content, ToolResultContent)
    assert content.id == "123"
    assert content.content == [TextContent(text="Hello, World!")]
    assert content.content[0].text == "Hello, World!"
    assert content.type == "tool_result"

def test_tool_result_to_openai_chat_completions_input() -> None:
    tool_result_content = ToolResultContent(id="123", content=[TextContent(text="Hello, World!")])
    assert tool_result_content.to_openai_chat_completions_input() == {"role": "tool", "content": [{"type": "text", "text": "Hello, World!"}], "tool_call_id": "123"}

def test_tool_result_chat_completions_pdf_pages_are_flat_parts() -> None:
    # A PDF converts to a list of page images: those are parts of the content, not a nested list.
    pytest.importorskip("fitz")
    pdf_bytes = (Path(__file__).resolve().parents[2] / "fixtures" / "test.pdf").read_bytes()
    pdf = File.validate(pdf_bytes, {"extension": ".pdf"})
    result = ToolResultContent(id="123", content=[TextContent(text="2 pages"), FileContent(file=pdf)])
    content = result.to_openai_chat_completions_input()["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]

def test_tool_result_to_anthropic_input() -> None:
    tool_result_content = ToolResultContent(id="123", content=[TextContent(text="Hello, World!")])
    assert tool_result_content.to_anthropic_input() == {"type": "tool_result", "tool_use_id": "123", "content": [{"type": "text", "text": "Hello, World!"}]}
