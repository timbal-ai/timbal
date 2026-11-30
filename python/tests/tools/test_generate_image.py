"""GenerateImage (`timbal.tools.generate_image`): the provider's own image tool
where the agent's provider has one, the requests each provider gets otherwise,
the pictures read back, where a call goes, and what the agent is told. No
network: the one POST (`_post`) and the platform config are stand-ins."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from typing import Any

import pytest
from timbal import Agent
from timbal.core.llm.responses import _responses_tool_schema
from timbal.state.config import PlatformConfig
from timbal.tools import GenerateImage
from timbal.tools import generate_image as gi
from timbal.types.content import CustomContent, TextContent, ThinkingContent
from timbal.types.file import File
from timbal.types.message import Message


def png(width: int = 4, height: int = 3) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def data_url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def gemini_answer(picture: bytes, text: str | None = None, mime: str = "image/png") -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"text": text}] if text else []
    parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(picture).decode()}})
    return {
        "candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"totalTokenCount": 1300},
    }


def openai_answer(picture: bytes, revised: str = "A red cube.") -> dict[str, Any]:
    return {
        "output": [
            {
                "type": "image_generation_call",
                "status": "completed",
                "result": base64.b64encode(picture).decode(),
                "revised_prompt": revised,
            },
            {"type": "message", "content": [{"type": "output_text", "text": ""}]},
        ]
    }


def platform_tool_answer(status: int, answer: Any) -> dict[str, Any]:
    """The tool proxy's answer for the platform's Gemini tool: Google's status and answer."""
    return {
        "tool": "gemini_image",
        "provider": "gemini",
        "version": "x",
        "output": {"status": status, "answer": answer},
    }


class Wire:
    """Stands in for the one POST: records it, answers `answer`."""

    def __init__(self, status: int = 200, answer: Any = None) -> None:
        self.status, self.answer = status, answer
        self.sent: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def __call__(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
        self.sent.append((url, headers, body))
        return self.status, self.answer


@pytest.fixture
def wire(monkeypatch):
    stand_in = Wire()
    monkeypatch.setattr(gi, "_post", stand_in)
    monkeypatch.setattr(gi, "_platform_config", lambda: None)
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return stand_in


def platform(monkeypatch) -> PlatformConfig:
    config = PlatformConfig(
        host="api.example.test", auth={"type": "bearer", "token": "member-token"}, subject={"org_id": "7"}
    )
    monkeypatch.setattr(gi, "_platform_config", lambda: config)
    return config


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def test_an_edits_rules_go_first_in_the_order_its_pictures_go():
    assert gi.compose_prompt("a red cube", editing=False, marked=False, references=False) == "a red cube"
    told = gi.compose_prompt("make it blue", editing=True, marked=True, references=True)
    assert (
        told.index("Edit the provided image")
        < told.index("red brush marks")
        < told.index("base canvas")
        < told.index("make it blue")
    )
    assert "Never render the red marks" in told
    assert "third image onward" in told
    unmarked = gi.compose_prompt("make it blue", editing=True, marked=False, references=True)
    assert "second image onward" in unmarked


def test_gemini_gets_the_request_then_its_pictures_with_the_image_config():
    body = gi.gemini_body("draw", [(b"one", "image/png"), (b"two", "image/jpeg")], "16:9", "high")
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "draw"}
    assert parts[1] == {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(b"one").decode()}}
    assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
    assert body["generationConfig"] == {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": {"imageSize": "2K", "aspectRatio": "16:9"},
    }
    assert gi.gemini_body("draw", [], None, "draft")["generationConfig"]["imageConfig"] == {"imageSize": "1K"}


def test_the_platform_tool_gets_the_request_its_pictures_and_the_settings():
    made = gi.gemini_tool_input("draw", [(b"one", "image/png")], "google/gemini-3.1-flash-lite-image", "4:3", "high")
    assert made == {
        "model": "gemini-3.1-flash-lite-image",
        "prompt": "draw",
        "pictures": [{"data": base64.b64encode(b"one").decode(), "mime_type": "image/png"}],
        "aspect_ratio": "4:3",
        "image_size": "2K",
    }
    assert gi.gemini_tool_input("draw", [], "google/m", None, "standard")["image_size"] == "1K"


def test_openai_gets_one_forced_image_tool_call():
    body = gi.openai_body(
        "draw", [(b"one", "image/png")], "openai/gpt-image-2.5-sunburst", "9:16", "draft", "transparent"
    )
    assert body["model"] == gi.OPENAI_HOST_MODEL and body["store"] is False
    assert body["tool_choice"] == {"type": "image_generation"}
    assert body["tools"] == [
        {
            "type": "image_generation",
            "model": "gpt-image-2.5-sunburst",
            "size": "1024x1536",
            "quality": "low",
            "background": "transparent",
            "output_format": "png",
        }
    ]
    assert body["input"][0]["content"][1] == {"type": "input_image", "image_url": data_url(b"one")}
    sizes = {ratio: gi._openai_size(ratio) for ratio in ("1:1", "16:9", "4:3", "3:4", "4:5", "5:4", None)}
    assert sizes == {
        "1:1": "1024x1024",
        "16:9": "1536x1024",
        "4:3": "1536x1024",
        "3:4": "1024x1536",
        "4:5": "1024x1536",
        "5:4": "1536x1024",
        None: "auto",
    }, "the nearest by ratio"


def test_the_picture_is_read_back_or_the_reason_there_is_none():
    picture = png()
    answer = gemini_answer(picture, "Here it is.")
    answer["candidates"][0]["content"]["parts"][:0] = [
        {"thought": True, "text": "Working on it."},
        {"thought": True, "inlineData": {"mimeType": "image/png", "data": base64.b64encode(png(1, 1)).decode()}},
    ]
    made = gi.read_gemini(answer, "google/gemini-3.1-flash-image")
    assert (made.data, made.mime_type, made.note, made.extension, made.size) == (
        picture,
        "image/png",
        "Here it is.",
        ".png",
        (4, 3),
    )
    with pytest.raises(gi.ImageRefused, match="refused this request \\(SAFETY\\)"):
        gi.read_gemini({"promptFeedback": {"blockReason": "SAFETY"}}, "m")
    with pytest.raises(gi.ImageRefused, match="IMAGE_SAFETY"):
        gi.read_gemini({"candidates": [{"content": {"parts": []}, "finishReason": "IMAGE_SAFETY"}]}, "m")
    with pytest.raises(gi.ImageRefused, match="It said: I can only describe"):
        gi.read_gemini(
            {"candidates": [{"content": {"parts": [{"text": "I can only describe it."}]}, "finishReason": "STOP"}]}, "m"
        )

    made = gi.read_openai(openai_answer(picture), "openai/gpt-image-2.5-flare")
    assert (made.data, made.note) == (picture, "A red cube.")
    with pytest.raises(gi.ImageRefused, match="It said: Sorry"):
        gi.read_openai({"output": [{"type": "message", "content": [{"text": "Sorry."}]}]}, "m")
    with pytest.raises(gi.ImageRefused, match="It said: Refusal reason"):
        gi.read_openai(
            {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "Refusal reason"}]}]}, "m"
        )


def test_refusals_are_said_plainly():
    assert "safety rules" in gi.refusal(400, {"error": {"code": "moderation_blocked", "message": "Blocked."}})
    assert "safety rules" in gi.refusal(400, [{"error": {"code": 400, "message": "Blocked by safety filters."}}])
    assert "credits or limits" in gi.refusal(402, {"code": "CREDITS_EXHAUSTED", "message": "No credits."})
    assert "not available here" in gi.refusal(404, {})
    assert "tried once more" in gi.refusal(503, {})
    assert "tried once more" in gi.refusal(0, {"message": "ConnectError"})


def test_a_jpegs_size_is_read_from_its_frame_header():
    frame = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, 480, 640) + b"\x03" + b"\x00" * 9
    jpeg = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 4) + b"\x00\x00" + frame
    assert gi.GeneratedImage(jpeg, "image/jpeg", "m").size == (640, 480)
    assert gi.GeneratedImage(b"not an image", "image/png", "m").size is None


# ---------------------------------------------------------------------------
# Where a call goes
# ---------------------------------------------------------------------------


async def test_a_key_on_the_call_goes_to_the_provider_itself(wire):
    wire.answer = gemini_answer(png())
    made = await gi.generate_image("a red cube", api_key="gem-key")
    ((url, headers, body),) = wire.sent
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-image:generateContent"
    assert headers == {"x-goog-api-key": "gem-key"}
    assert body["contents"][0]["parts"][0]["text"] == "a red cube"
    assert made.model == "google/gemini-3.1-flash-image"

    wire.answer = openai_answer(png())
    await gi.generate_image("a red cube", model="openai/gpt-image-2.5-flare", api_key="oa-key")
    url, headers, body = wire.sent[-1]
    assert (url, headers) == ("https://api.openai.com/v1/responses", {"Authorization": "Bearer oa-key"})


async def test_without_a_key_the_platform_bills_the_org(wire, monkeypatch):
    platform(monkeypatch)
    picture = png(6, 6)
    wire.answer = platform_tool_answer(200, gemini_answer(picture, "Here."))
    made = await gi.generate_image("a red cube", images=[data_url(png(2, 2))])
    url, headers, body = wire.sent[-1]
    assert url == "https://api.example.test/orgs/7/proxies/v1/tools/gemini_image", "Google's models: the tool proxy"
    assert headers["Authorization"] == "Bearer member-token" and "x-provider" not in headers
    assert headers.get("x-timbal-run-id"), "billed on the run"
    assert body["model"] == "gemini-3.1-flash-image" and body["prompt"].endswith("a red cube")
    assert [base64.b64decode(p["data"]) for p in body["pictures"]] == [png(2, 2)], "pictures inline, never URLs"
    assert (made.data, made.note) == (picture, "Here.")

    wire.answer = openai_answer(png())
    await gi.generate_image("a red cube", model="openai/gpt-image-2.5-sunburst")
    url, headers, _ = wire.sent[-1]
    assert (
        url == "https://api.example.test/orgs/7/proxies/openai-responses/v1/responses"
        and headers["x-provider"] == "openai"
    )


async def test_the_platform_tools_answer_is_googles_or_the_platforms_refusal(wire, monkeypatch):
    platform(monkeypatch)
    wire.answer = platform_tool_answer(400, [{"error": {"code": 400, "message": "Blocked by safety filters."}}])
    with pytest.raises(gi.ImageRefused, match="safety rules"):
        await gi.generate_image("x")
    wire.answer = platform_tool_answer(200, {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})
    with pytest.raises(gi.ImageRefused, match="PROHIBITED_CONTENT"):
        await gi.generate_image("x")
    wire.status, wire.answer = 402, {"code": "CREDITS_EXHAUSTED", "message": "No credits left."}
    with pytest.raises(gi.ImageRefused, match="credits or limits"):
        await gi.generate_image("x")
    wire.status, wire.answer = 200, {"output": "something else"}
    with pytest.raises(gi.ImageRefused, match="answered something unexpected"):
        await gi.generate_image("x")
    assert len(wire.sent) == 4, "each sent once, never retried"


async def test_the_environments_key_is_the_last_resort_and_via_forces_a_way(wire, monkeypatch):
    with pytest.raises(gi.ImageRefused, match="no key for google"):
        await gi.generate_image("x")
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    wire.answer = gemini_answer(png())
    await gi.generate_image("x")
    assert wire.sent[-1][1] == {"x-goog-api-key": "env-key"}
    platform(monkeypatch)
    await gi.generate_image("x", via="direct")
    assert wire.sent[-1][0].startswith("https://generativelanguage.googleapis.com/")
    wire.answer = platform_tool_answer(200, gemini_answer(png()))
    await gi.generate_image("x", via="platform", api_key="direct-key")
    assert wire.sent[-1][1]["Authorization"] == "Bearer member-token"
    monkeypatch.setattr(gi, "_platform_config", lambda: None)
    with pytest.raises(gi.ImageRefused, match="no Timbal platform subject"):
        await gi.generate_image("x", via="platform", api_key="direct-key")


async def test_an_edit_sends_the_original_the_marked_copy_then_the_references(wire):
    wire.answer = gemini_answer(png())
    original, marks, logo = png(2, 2), png(3, 3), png(5, 5)
    await gi.generate_image(
        "make the sky orange", api_key="k", images=[data_url(original), data_url(logo)], marked=data_url(marks)
    )
    parts = wire.sent[-1][2]["contents"][0]["parts"]
    assert [base64.b64decode(p["inline_data"]["data"]) for p in parts[1:]] == [original, marks, logo]
    assert "red brush marks" in parts[0]["text"] and "base canvas" in parts[0]["text"]

    await gi.generate_image("x", api_key="k", images=[(b"raw", "image/webp")])
    assert wire.sent[-1][2]["contents"][0]["parts"][1]["inline_data"] == {
        "mime_type": "image/webp",
        "data": base64.b64encode(b"raw").decode(),
    }


async def test_what_is_refused_before_any_call(wire):
    for kwargs, why in (
        ({"prompt": " "}, "Say what the picture"),
        ({"prompt": "x", "aspect_ratio": "7:3"}, "aspect_ratio"),
        ({"prompt": "x", "quality": "ultra"}, "quality"),
        ({"prompt": "x", "background": "transparent"}, "cannot make a transparent background"),
        ({"prompt": "x", "marked": data_url(png())}, "give that picture too"),
        ({"prompt": "x", "images": [data_url(png())] * 6}, "At most 5"),
    ):
        with pytest.raises(gi.ImageRefused, match=why):
            await gi.generate_image(api_key="k", **kwargs)
    with pytest.raises(ValueError, match="provider of google, openai"):
        await gi.generate_image("x", model="midjourney/v7", api_key="k")
    with pytest.raises(gi.ImageRefused, match="not an image"):
        await gi.generate_image("x", api_key="k", images=[data_url(b"hello", "text/plain")])
    with pytest.raises(gi.ImageRefused, match="not an image"):
        await gi.generate_image("x", api_key="k", images=[(b"hello", "text/plain")])
    assert wire.sent == []


async def test_raw_images_obey_the_size_limit(wire, monkeypatch):
    monkeypatch.setattr(gi, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(gi.ImageRefused, match="over the 4"):
        await gi.generate_image("x", api_key="k", images=[(b"large", "image/png")])
    assert wire.sent == []


async def test_a_refused_call_says_why(wire):
    wire.status, wire.answer = (
        400,
        {"error": {"code": "moderation_blocked", "message": "Blocked by our safety system."}},
    )
    with pytest.raises(gi.ImageRefused, match="safety rules"):
        await gi.generate_image("x", model="openai/gpt-image-2.5-flare", api_key="k")


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


async def test_the_tool_answers_a_line_and_the_picture(wire):
    picture = png(8, 6)
    wire.answer = gemini_answer(picture, "A red cube on a white table.")
    tool = GenerateImage(api_key="k")
    output = (await tool(prompt="a red cube").collect()).output
    line, shown = output
    assert (
        line
        == "Made a picture with Gemini Nano Banana 2 (8x6). The image model read the request as: A red cube on a white table."
    )
    assert isinstance(shown, File)
    shown.seek(0)
    assert shown.read() == picture

    wire.status, wire.answer = 400, {"error": {"code": "moderation_blocked", "message": "Blocked."}}
    (said,) = (await tool(prompt="something not allowed").collect()).output
    assert said.startswith("The image model refused")


async def test_tool_accepts_only_image_urls_from_the_agent(wire, tmp_path):
    path = tmp_path / "picture.png"
    path.write_bytes(png())
    tool = GenerateImage(api_key="k")
    for inputs in ({"images": [str(path)]}, {"images": [data_url(png())], "marked": str(path)}):
        (reason,) = (await tool(prompt="edit", **inputs).collect()).output
        assert "URL" in reason
    assert wire.sent == []


async def test_offered_models_are_picked_per_call_and_transparency_goes_to_openai(wire, monkeypatch):
    models = ["google/gemini-3.1-flash-image", "openai/gpt-image-2.5-sunburst"]
    with pytest.raises(ValueError, match="one provider"):
        GenerateImage(models=models, api_key="k")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    tool = GenerateImage(models=models)
    schema = json.dumps(tool.openai_responses_schema)
    assert "openai/gpt-image-2.5-sunburst" in schema and "Leave out for google/gemini-3.1-flash-image" in schema
    wire.answer = openai_answer(png())
    await tool(prompt="our logo, flat", background="transparent").collect()
    assert wire.sent[-1][0] == "https://api.openai.com/v1/responses", (
        "a transparent picture goes to the OpenAI model offered"
    )
    assert wire.sent[-1][2]["tools"][0]["background"] == "transparent"
    assert wire.sent[-1][1]["Authorization"] == "Bearer openai-key"

    result = await tool(prompt="x", model="stability/sdxl").collect()
    assert result.status.code == "error"

    with pytest.raises(ValueError, match="provider of google, openai"):
        GenerateImage(model="dall-e-3")


# ---------------------------------------------------------------------------
# Native: the agent's provider's own image tool
# ---------------------------------------------------------------------------


def test_openai_and_xai_agents_get_their_providers_own_image_tool():
    tool = GenerateImage()
    assert _responses_tool_schema(tool, "openai", "gpt-5.6-luna") == {
        "type": "image_generation",
        "model": "gpt-image-2.5-flare",
        "output_format": "png",
    }, "always names the model: the platform bills the model the tool entry names"
    assert _responses_tool_schema(tool, "xai", "grok-4.7") == {"type": "image_generation"}
    sunburst = GenerateImage(model="openai/gpt-image-2.5-sunburst")
    assert _responses_tool_schema(sunburst, "openai", "gpt-5.6-luna")["model"] == "gpt-image-2.5-sunburst"


def test_the_function_runs_where_there_is_no_native_tool_or_another_model_was_asked_for():
    def is_function(schema: dict[str, Any]) -> bool:
        return schema.get("type") == "function" and schema.get("name") == "generate_image"

    auto = GenerateImage()
    assert auto.anthropic_schema["name"] == "generate_image" and "input_schema" in auto.anthropic_schema
    assert auto.openai_chat_completions_schema["type"] == "function", "Gemini and the rest: the function"
    assert is_function(_responses_tool_schema(GenerateImage(model="google/gemini-3.1-flash-image"), "openai", "m"))
    assert is_function(_responses_tool_schema(GenerateImage(model="openai/gpt-image-2.5-flare"), "xai", "m"))
    offered = GenerateImage(models=["openai/gpt-image-2.5-flare", "google/gemini-3.1-flash-image"])
    assert is_function(_responses_tool_schema(offered, "openai", "m")), "a choice of models is the function's"
    for routing in ({"api_key": "k"}, {"via": "direct"}, {"via": "platform"}):
        tool = GenerateImage(model="openai/gpt-image-2.5-flare", **routing)
        assert is_function(_responses_tool_schema(tool, "openai", "m"))
        assert is_function(_responses_tool_schema(GenerateImage(**routing), "xai", "m"))


@pytest.mark.parametrize("settings", [
    {"requires_approval": True}, {"defer_loading": True}, {"guardrails": "pii:redact"},
    {"pre_hook": lambda: None}, {"post_hook": lambda: None},
])
def test_local_controls_run_through_the_function(settings):
    tool = GenerateImage(**settings)
    for provider in ("openai", "xai"):
        assert _responses_tool_schema(tool, provider, "m")["type"] == "function"


@pytest.mark.parametrize("provider,model", [("openai", "gpt-5.6-luna"), ("xai", "grok-4.7")])
def test_agent_guardrail_preset_preserves_hosted_generation(provider, model):
    tool = GenerateImage()
    agent = Agent(name="illustrator", model=f"{provider}/{model}", tools=[tool], guardrails="pii:redact")
    schema = _responses_tool_schema(agent.tools[0], provider, model)
    assert schema["type"] == "image_generation"


async def test_without_a_model_the_function_uses_the_default(wire):
    wire.answer = gemini_answer(png())
    line, _ = (await GenerateImage(api_key="k")(prompt="a red cube").collect()).output
    assert wire.sent[-1][0].endswith("/gemini-3.1-flash-image:generateContent")
    assert line.startswith("Made a picture with Gemini Nano Banana 2")


def test_the_pictures_a_native_call_made_are_read_from_the_answer():
    picture = png(3, 3)
    item = {
        "type": "image_generation_call",
        "id": "ig_1",
        "status": "completed",
        "result": base64.b64encode(picture).decode(),
    }
    answer = Message(
        role="assistant",
        content=[
            CustomContent(value=item),
            CustomContent(value={**item, "result": "not base64!"}),
            TextContent(text="Done."),
        ],
    )
    (shown,) = gi.images_in(answer)
    shown.seek(0)
    assert shown.read() == picture and shown.__source_extension__ == ".png"
    assert gi.images_in(Message(role="assistant", content=[TextContent(text="No picture.")])) == []


def test_a_native_picture_is_replayed_to_responses_and_skipped_elsewhere():
    """To OpenAI as a user message after the turn: with `store: false` it refuses
    the item itself ("Items are not persisted when `store` is set to false",
    seen live). To xAI as the item it sent (its documented way, tried live)."""
    item = CustomContent(
        value={
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "result": "iVBORw0KGgo=",
            "revised_prompt": "A cube.",
        }
    )
    thought = ThinkingContent(thinking="", id="rs_1", encrypted_content="sealed")
    message = Message(role="assistant", content=[thought, item, TextContent(text="Here it is.")])
    replayed = message.to_openai_responses_input(provider="openai")
    assert [i.get("type") or i.get("role") for i in replayed] == ["reasoning", "assistant", "user"], (
        "never between a reasoning item and what it produced"
    )
    assert replayed[2] == {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "The picture your image tool made:"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
        ],
    }
    to_xai = message.to_openai_responses_input(provider="xai")
    assert to_xai[1] == {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "iVBORw0KGgo="}
    assert [i.get("type") or i.get("role") for i in to_xai] == ["reasoning", "image_generation_call", "assistant"]
    jpeg = CustomContent(value={"type": "image_generation_call", "id": "ig_2", "result": "/9j/4AAQ"})
    assert jpeg.to_openai_responses_input(role="assistant")["content"][1]["image_url"].startswith("data:image/jpeg;")
    empty = CustomContent(value={"type": "image_generation_call", "id": "ig_3", "status": "failed"})
    assert Message(role="assistant", content=[empty]).to_openai_responses_input() == []
    assert item.to_anthropic_input() is None and item.to_openai_chat_completions_input() is None
