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
    assert "may already have been made and billed" in gi.refusal(503, {})
    assert "may already have been made and billed" in gi.refusal(0, {"message": "ConnectError"})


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
    made = await gi.generate_image("a red cube", model=gi.DEFAULT_MODEL, api_key="gem-key")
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
    await gi.generate_image("x", via="platform", model=gi.DEFAULT_MODEL, api_key="direct-key")
    assert wire.sent[-1][1]["Authorization"] == "Bearer member-token"
    monkeypatch.setattr(gi, "_platform_config", lambda: None)
    with pytest.raises(gi.ImageRefused, match="no Timbal platform subject"):
        await gi.generate_image("x", via="platform", model=gi.DEFAULT_MODEL, api_key="direct-key")


async def test_an_edit_sends_the_original_the_marked_copy_then_the_references(wire):
    wire.answer = gemini_answer(png())
    original, marks, logo = png(2, 2), png(3, 3), png(5, 5)
    await gi.generate_image(
        "make the sky orange",
        model=gi.DEFAULT_MODEL,
        api_key="k",
        images=[data_url(original), data_url(logo)],
        marked=data_url(marks),
    )
    parts = wire.sent[-1][2]["contents"][0]["parts"]
    assert [base64.b64decode(p["inline_data"]["data"]) for p in parts[1:]] == [original, marks, logo]
    assert "red brush marks" in parts[0]["text"] and "base canvas" in parts[0]["text"]

    await gi.generate_image("x", model=gi.DEFAULT_MODEL, api_key="k", images=[(b"raw", "image/webp")])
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
            await gi.generate_image(model=gi.DEFAULT_MODEL, api_key="k", **kwargs)
    with pytest.raises(ValueError, match="provider of google, openai"):
        await gi.generate_image("x", model="midjourney/v7", api_key="k")
    with pytest.raises(gi.ImageRefused, match="not an image"):
        await gi.generate_image("x", model=gi.DEFAULT_MODEL, api_key="k", images=[data_url(b"hello", "text/plain")])
    with pytest.raises(gi.ImageRefused, match="not an image"):
        await gi.generate_image("x", model=gi.DEFAULT_MODEL, api_key="k", images=[(b"hello", "text/plain")])
    assert wire.sent == []


async def test_raw_images_obey_the_size_limit(wire, monkeypatch):
    monkeypatch.setattr(gi, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(gi.ImageRefused, match="over the 4"):
        await gi.generate_image("x", model=gi.DEFAULT_MODEL, api_key="k", images=[(b"large", "image/png")])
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
    tool = GenerateImage(model=gi.DEFAULT_MODEL, api_key="k")
    output = (await tool(prompt="a red cube").collect()).output
    line, shown = output
    assert (
        line == "Made a picture with Gemini Nano Banana 2 (8x6). "
        "The image model read the request as: A red cube on a white table."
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
    tool = GenerateImage(model=gi.DEFAULT_MODEL, api_key="k")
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
        assert is_function(_responses_tool_schema(tool, "openai", "gpt-5.6-luna"))
        assert is_function(_responses_tool_schema(tool, "xai", "grok-4.7"))


@pytest.mark.parametrize(
    "settings",
    [
        {"requires_approval": True},
        {"defer_loading": True},
        {"guardrails": "pii:redact"},
        {"pre_hook": lambda: None},
        {"post_hook": lambda: None},
    ],
)
def test_local_controls_run_through_the_function(settings):
    tool = GenerateImage(**settings)
    for provider, model in (("openai", "gpt-5.6-luna"), ("xai", "grok-4.7")):
        assert _responses_tool_schema(tool, provider, model)["type"] == "function"


@pytest.mark.parametrize("provider,model", [("openai", "gpt-5.6-luna"), ("xai", "grok-4.7")])
def test_agent_guardrail_preset_preserves_hosted_generation(provider, model):
    tool = GenerateImage()
    agent = Agent(name="illustrator", model=f"{provider}/{model}", tools=[tool], guardrails="pii:redact")
    schema = _responses_tool_schema(agent.tools[0], provider, model)
    assert schema["type"] == "image_generation"


@pytest.mark.parametrize(
    "options,mode,expected",
    [
        ({"shadow": True}, "enforce", "image_generation"),
        ({}, "shadow", "image_generation"),
        ({"action": "warn"}, "enforce", "image_generation"),
        ({"on_tool_args": "warn"}, "enforce", "image_generation"),
        ({"action": "warn", "on_tool_args": "block"}, "enforce", "function"),
        ({"action": "warn", "strict": True}, "enforce", "function"),
    ],
)
def test_only_enforcing_agent_argument_rails_select_function_mode(options, mode, expected):
    from timbal.guardrails import KeywordGuard

    rail = KeywordGuard(banned=["secret"], stages={"tool_args"}, **options)
    agent = Agent(
        name="artist",
        model=f"openai/{gi.OPENAI_HOST_MODEL}",
        tools=[GenerateImage()],
        guardrails=[rail],
        guardrail_mode=mode,
    )
    assert _responses_tool_schema(agent.tools[0], "openai", gi.OPENAI_HOST_MODEL)["type"] == expected


async def test_without_a_model_the_function_uses_the_default(wire, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    with pytest.raises(ValueError, match="explicit image model"):
        GenerateImage(api_key="unbound-key")
    with pytest.raises(ValueError, match="explicit image model"):
        await gi.generate_image("draw", api_key="unbound-key")
    wire.answer = gemini_answer(png())
    line, _ = (await GenerateImage()(prompt="a red cube").collect()).output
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


@pytest.mark.parametrize(
    "provider,model,hosted",
    [
        ("openai", "gpt-6.3-astra", True),
        ("openai", "gpt-6.2-sol", True),
        ("openai", "gpt-5.5-2026-04-23", True),
        ("openai", "o3", False),
        ("openai", "o3-2025-04-16", False),
        ("xai", "grok-4.7-2026-04-23", False),
        ("xai", "grok-4", False),
        ("openai", "future-model", False),
        ("xai", "future-model", False),
    ],
)
def test_hosted_generation_requires_a_supported_host(provider, model, hosted):
    schema = _responses_tool_schema(GenerateImage(), provider, model)
    assert schema["type"] == ("image_generation" if hosted else "function")


@pytest.mark.parametrize(
    "status,body,via,fallback",
    [
        (404, {}, "auto", True),
        (403, {"message": "tool is not available for platform proxy: gemini_image"}, "auto", True),
        (403, {"message": "Access denied"}, "auto", False),
        (404, {}, "platform", False),
        (200, platform_tool_answer(404, {"message": "model missing"}), "auto", False),
        (503, {"message": "timeout"}, "auto", False),
    ],
)
async def test_only_an_unavailable_proxy_falls_back_before_generation(monkeypatch, status, body, via, fallback):
    platform(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    calls = []

    async def post(url, headers, _body):
        calls.append((url, headers))
        return (status, body) if len(calls) == 1 else (200, gemini_answer(png()))

    monkeypatch.setattr(gi, "_post", post)
    if fallback:
        assert (await gi.generate_image("draw", via=via)).data == png()
        assert calls[1][1] == {"x-goog-api-key": "env-key"}
    else:
        with pytest.raises(gi.ImageRefused):
            await gi.generate_image("draw", via=via)
    assert len(calls) == (2 if fallback else 1)


async def test_file_backed_image_survives_trace_restore_and_stateless_replay(tmp_path, monkeypatch):
    import tempfile

    from timbal.core.agent import _cut_answer, _empty_at_limit
    from timbal.types.content import HostedImageContent
    from timbal.utils import dump

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    raw = {
        "type": "image_generation_call",
        "id": "ig_7",
        "status": "completed",
        "result": base64.b64encode(png()).decode(),
    }
    message = Message.validate(
        {
            "role": "assistant",
            "stop_reason": "max_output_tokens",
            "content": [
                {"type": "thinking", "id": "rs_1", "encrypted_content": "sealed"},
                {"type": "custom", "value": raw},
            ],
        }
    )
    assert not _empty_at_limit(message)
    assert isinstance(_cut_answer(message).content[0], HostedImageContent)
    stored = await dump(message)
    assert raw["result"] not in json.dumps(stored)
    restored = Message.validate(json.loads(json.dumps(stored)))
    assert restored.to_openai_responses_input(provider="xai")[-1] == raw
    (image_message,) = restored.to_openai_responses_input(provider="openai")
    assert image_message["content"][-1]["image_url"] == data_url(png())
    assert len(gi.images_in(restored)) == 1


async def test_native_child_returns_its_completed_picture_to_parent_once():
    from timbal.core.test_model import TestModel
    from timbal.types.content import FileContent, ToolUseContent, responses_content

    native = responses_content(
        {"type": "image_generation_call", "id": "ig_1", "result": base64.b64encode(png()).decode()}
    )
    model = TestModel(responses=[Message(role="assistant", content=[native], stop_reason="max_output_tokens")])
    child = Agent(name="illustrator", model=model, max_tokens=1000)
    received = []

    def planner(messages):
        if messages[-1].role == "tool":
            received.extend(messages[-1].content[0].content)
            return "done"
        return Message(role="assistant", content=[ToolUseContent(id="c", name="illustrator", input={"prompt": "draw"})])

    parent = Agent(name="planner", model=TestModel(handler=planner), tools=[child])
    result = await parent(prompt="draw").collect()
    assert result.status.code == "success" and model.call_count == 1
    assert len(received) == 1 and isinstance(received[0], FileContent)
    assert received[0].file.to_data_url() == data_url(png())


async def test_edit_references_resolve_uploaded_and_previously_generated_files(wire):
    from timbal.core.test_model import TestModel
    from timbal.types.content import FileContent, ToolUseContent

    def call(call_id, **args):
        return Message(role="assistant", content=[ToolUseContent(id=call_id, name="generate_image", input=args)])

    logo, photo, first_edit, second_edit = png(3, 2), png(5, 3), png(7, 3), png(8, 4)
    first_ref = None

    def next_step(messages):
        nonlocal first_ref
        if messages[-1].role == "user":
            wire.answer = gemini_answer(first_edit)
            return call("edit_upload", prompt="put the logo on the photo", images=["image:2", "image:1"])
        tool_result = messages[-1].content[0]
        if tool_result.id == "edit_upload":
            first_ref = tool_result.content[0].text.split("Image reference: ")[1]
            wire.answer = gemini_answer(second_edit)
            return call("edit_again", prompt="make it lighter", images=["image:1", "image:2"])
        if tool_result.id == "edit_again":
            return call("edit_first", prompt="edit the first version", images=[first_ref, "image:1", "image:4"])
        return "done"

    model = TestModel(handler=next_step)
    agent = Agent(name="editor", model=model, tools=[GenerateImage(model=gi.DEFAULT_MODEL, api_key="k")])
    attachments = [FileContent(file=File(data, extension=".png")) for data in [logo, photo]]
    result = await agent(prompt=Message(role="user", content=attachments)).collect()
    assert result.status.code == "success"
    sent = [
        [base64.b64decode(p["inline_data"]["data"]) for p in body["contents"][0]["parts"][1:]]
        for _, _, body in wire.sent
    ]
    assert sent == [[photo, logo], [first_edit, logo], [first_edit, second_edit, photo]]


async def test_public_image_download_checks_the_destination_and_streams_with_a_limit(monkeypatch):
    import asyncio

    import httpx

    calls = []
    requests = []

    async def resolve(host, port, **_kwargs):
        calls.append(host)
        return [(None, None, None, None, ("8.8.8.8", port))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    content = png()

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield content[:4]
            yield content[4:]

    status = 200

    def respond(request):
        requests.append(request)
        return httpx.Response(status, stream=Chunks(), headers={"content-type": "image/png", "location": "/elsewhere"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=httpx.MockTransport(respond), **kw))
    source = "https://pictures.example/image"
    assert await gi._picture(source) == (content, "image/png")
    assert str(requests[0].url) == "https://8.8.8.8/image"
    assert requests[0].headers["host"] == requests[0].extensions["sni_hostname"] == "pictures.example"
    status = 302
    with pytest.raises(gi.ImageRefused, match="could not be fetched"):
        await gi._picture(source)
    status = 404
    with pytest.raises(gi.ImageRefused, match="could not be fetched"):
        await gi._picture(source)
    status = 200
    monkeypatch.setattr(gi, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(gi.ImageRefused, match="exceeds"):
        await gi._picture(source)
    assert len(requests) == len(calls) == 4

    async def local(*_args, **_kwargs):
        return [(None, None, None, None, ("127.0.0.1", 443))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", local)
    with pytest.raises(gi.ImageRefused, match="public internet address"):
        await gi._picture(source)
    with pytest.raises(gi.ImageRefused, match="could not be fetched or decoded"):
        await gi._picture("data:image/png;base64,A")
    assert len(requests) == 4


async def test_public_download_uses_custom_ca_and_falls_back_to_a_second_address(monkeypatch):
    import asyncio
    import ssl

    import certifi
    import httpx

    async def resolve(_host, port, **_kwargs):
        return [(None, None, None, None, (ip, port)) for ip in ("2001:4860:4860::8888", "8.8.8.8")]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    monkeypatch.setenv("HTTPS_PROXY", "http://unused.example:8080")
    contexts = []
    create_context = ssl.create_default_context

    def capture_context(**kwargs):
        contexts.append(kwargs)
        return create_context(**kwargs)

    monkeypatch.setattr(ssl, "create_default_context", capture_context)
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ConnectError("network unreachable", request=request)
        return httpx.Response(404)

    client = httpx.AsyncClient

    def make_client(**kwargs):
        assert kwargs["trust_env"] is False and isinstance(kwargs["verify"], ssl.SSLContext)
        return client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    response = await gi._public_image_response("https://pictures.example/img")
    assert response.status_code == 404
    assert [r.url.host for r in requests] == ["2001:4860:4860::8888", "8.8.8.8"]
    assert all(r.headers["host"] == r.extensions["sni_hostname"] == "pictures.example" for r in requests)
    assert contexts == [{"cafile": certifi.where()}]


async def test_connection_attempts_share_one_download_deadline(monkeypatch, wire):
    import asyncio

    import httpx

    loop = asyncio.get_running_loop()
    addresses = [f"8.8.8.{n}" for n in range(1, 13)]

    async def resolve(_host, port, **_kwargs):
        return [(None, None, None, None, (ip, port)) for ip in addresses]

    monkeypatch.setattr(loop, "getaddrinfo", resolve)
    clock = loop.time
    elapsed = 0.0
    monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
    attempted = []

    async def unreachable(request):
        nonlocal elapsed
        attempted.append(request.url.host)
        elapsed += request.extensions["timeout"]["connect"]
        # Yield to the loop so pending deadlines fire at the simulated time.
        await asyncio.sleep(0.001)
        raise httpx.ConnectTimeout("unreachable", request=request)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(unreachable), **kw))
    with pytest.raises(gi.ImageRefused, match="download timed out"):
        await gi.generate_image("edit", images=["https://pictures.example/img"])
    assert attempted == addresses[:6]
    assert elapsed == 30 and wire.sent == []


async def test_dns_timeout_is_an_image_refusal(monkeypatch):
    import asyncio

    async def lookup(*_args, **_kwargs):
        await asyncio.Future()

    wait_for = asyncio.wait_for

    async def expire(awaitable, *, timeout):
        assert timeout > 0
        return await wait_for(awaitable, timeout=0)

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    monkeypatch.setattr(asyncio, "wait_for", expire)
    with pytest.raises(gi.ImageRefused, match="DNS lookup timed out"):
        await gi._picture("https://pictures.example/image")


async def test_agent_argument_approval_runs_before_image_generation(wire):
    from timbal.core.test_model import TestModel
    from timbal.guardrails import Verdict, guardrail
    from timbal.types.content import ToolUseContent

    gate = guardrail(lambda _text: Verdict.escalate("Approve this image?"), stages=["tool_args"], action="warn")
    call = Message(role="assistant", content=[ToolUseContent(id="c", name="generate_image", input={"prompt": "draw"})])
    agent = Agent(name="artist", model=TestModel(responses=[call, "done"]), tools=[GenerateImage()], guardrails=[gate])
    assert _responses_tool_schema(agent.tools[0], "openai", gi.OPENAI_HOST_MODEL)["type"] == "function"
    result = await agent(prompt="draw").collect()
    assert result.status.reason == "approval_required" and wire.sent == []
