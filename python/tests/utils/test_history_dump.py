"""Cached entries in message lists must obey the same rules as individual messages."""

import pytest
from timbal.types.content import FileContent, TextContent
from timbal.types.file import File
from timbal.types.message import Message
from timbal.utils import dump
from timbal.utils.serialization import invalidate_message_dump_caches


@pytest.mark.parametrize("change", ["append", "replace", "edit", "stop"])
async def test_mixed_list_reuses_only_current_message_snapshots(change):
    same, edited = Message.validate("warm"), Message.validate("old")
    original, stale = await dump([same, edited])
    if change == "append":
        edited.content.append(TextContent(text="new"))
    elif change == "replace":
        edited.content = [TextContent(text="new")]
    elif change == "edit":
        edited.content[0].text = "new"
        invalidate_message_dump_caches(edited)
    else:
        edited.stop_reason = "end_turn"

    cold = Message.validate("cold")
    mixed = [same, {"other": 1.1234567890123}, edited, None, [cold], same]
    result = await dump(mixed)
    assert result[0] is result[-1] is original
    assert result[2] is not stale
    assert result == [await dump(item) for item in mixed]
    assert result[2]["content"][-1]["text"] == ("old" if change == "stop" else "new")
    assert result[2].get("stop_reason") == edited.stop_reason
    assert stale["content"][0]["text"] == "old" and "stop_reason" not in stale


async def test_cached_prefix_with_an_async_attachment(monkeypatch):
    persisted = []

    async def persist(file):
        persisted.append(file)
        return "stored"

    monkeypatch.setattr(File, "persist", persist)
    warm = Message.validate("warm")
    cached = await dump(warm)
    file = File.validate(b"hello world")
    attachment = Message(
        role="assistant",
        content=[FileContent(file=file, name="example.txt")],
        stop_reason="end_turn",
        metadata={"note": "kept"},
    )
    first = await dump([warm, attachment])
    second = await dump([warm, attachment])
    assert first[0] is second[0] is cached
    assert first[1] is second[1] is await dump(attachment)
    assert first[1] == {
        "role": "assistant",
        "content": [{"type": "file", "file": "stored", "name": "example.txt"}],
        "stop_reason": "end_turn",
        "metadata": {"note": "kept"},
    }
    assert len(persisted) == 1
