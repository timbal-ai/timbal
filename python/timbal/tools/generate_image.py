"""GenerateImage — one image tool over several providers' image models.

By default the agent's own provider makes the picture where it has an image
tool, the way ``WebSearch`` uses the provider's own search; elsewhere the tool
is a function that calls an image model::

    GenerateImage()                                        # native where it can be, else Gemini "Nano Banana 2"
    GenerateImage(model="google/gemini-3.1-flash-image")   # always this model, as a function
    GenerateImage(model="openai/gpt-image-2.5-flare")      # OpenAI's tool on OpenAI agents, a function elsewhere
    GenerateImage(models=["google/gemini-3.1-flash-image", "openai/gpt-image-2.5-sunburst"])

**Native**: with automatic routing and no tool key, an OpenAI or xAI agent
can use its Responses API's hosted ``image_generation``
tool (OpenAI's on ``NATIVE_OPENAI_MODEL`` unless ``model`` names another;
xAI's on its Grok Imagine model). The provider makes the picture inside the
agent's own call and bills it with that call; the picture comes back in the
answer as an ``image_generation_call`` item (``images_in``), which later turns
replay so the agent can edit it. Anthropic and Chat Completions providers have
no such tool and get the function.

**Function**: with ``models``, the agent's model may pick one per call
(``model``); the first is the default. What a call can do:

- ``prompt``: the whole picture, or the edit to make.
- ``images``: pictures to edit or follow, as URLs (``https://`` or ``data:``). The
  first is the one to change; the others are references whose elements are
  brought into its scene. At most ``MAX_IMAGES``.
- ``marked``: a copy of the first picture with semi-transparent red brush marks
  over what to change: only those regions change, and the marks are never drawn.
- ``aspect_ratio`` (``ASPECT_RATIOS``), ``quality`` (``draft`` | ``standard`` |
  ``high``: Gemini's 1K, 1K and 2K; OpenAI's low, medium and high), and
  ``background`` (``transparent`` needs an OpenAI model: with ``models`` offering
  one, a transparent request goes to it).

The rules that keep an edit faithful travel with every call, whatever the agent
wrote: keep everything the request does not change (identity, framing, light,
text, logos), never draw the red marks, keep the first picture's scene. The
answer is a line saying what was made (and how the image model read the
request), and the picture as a ``File``.

Where a function call goes, first match wins:

1. ``api_key`` on the tool: the provider's own API, with
   that key (Gemini's ``generateContent``; OpenAI's Responses with its
   ``image_generation`` tool). The provider bills that key's owner.
2. The Timbal platform, when the run has a platform subject (a deployed app, or
   ``TIMBAL_API_KEY`` with an org), with the platform's key, billed to the org
   by the image model's own tokens: Google's models through the platform's tool
   proxy (``/proxies/v1/tools/gemini_image``), OpenAI's through its Responses
   proxy (``/proxies/openai-responses/v1/responses``).
3. ``GEMINI_API_KEY`` / ``OPENAI_API_KEY`` in the environment, as in 1.

``via="platform"`` always uses the platform, even when a tool key is set.
``via="direct"`` always uses the provider. Either option or an explicit key
selects function mode so the tool controls the route. The default function model
is Gemini, including on an OpenAI host when approvals or hooks select the function. Set
model=NATIVE_OPENAI_MODEL to keep those calls on OpenAI. A tool key requires an explicit model
or model list from one provider.
Approvals, guardrails configured on the tool, hooks, and deferred loading also use the function.
Only confirmed absence of the platform Gemini tool allows automatic routing to a configured
GEMINI_API_KEY. Once the provider has accepted a call, generating again can incur a second charge.

Enforcing agent-wide tool argument guardrails also select the function, so they can gate a billed call.
Hosted generation happens inside the provider's model request and skips function result guardrails.
Set via="platform" or via="direct" to apply an agent-wide result rail to every generated picture.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import math
import mimetypes
import os
import re
import socket
import struct
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import Field, SecretStr

from ..core.tool import Tool
from ..types.file import File, _get_signed_content, _SignedContentUrl

DEFAULT_MODEL = "google/gemini-3.1-flash-image"
# Known image models, by id: what each can do. Any `google/` or `openai/` id is
# accepted; these are the ones with prices on the platform (`Costs`).
MODELS: dict[str, dict[str, Any]] = {
    "google/gemini-3.1-flash-image": {"label": "Gemini Nano Banana 2", "transparent": False},
    "google/gemini-3.1-flash-lite-image": {"label": "Gemini Nano Banana 2 Lite", "transparent": False},
    "openai/gpt-image-2.5-flare": {"label": "OpenAI GPT Image 2.5 Flare (fast)", "transparent": True},
    "openai/gpt-image-2.5-sunburst": {"label": "OpenAI GPT Image 2.5 Sunburst (precise edits)", "transparent": True},
}
PROVIDERS = ("google", "openai")
ASPECT_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "4:5", "5:4", "21:9")
QUALITIES = ("draft", "standard", "high")
BACKGROUNDS = ("auto", "transparent", "opaque")
# Pictures one call takes: the one to change and its references.
MAX_IMAGES = 5
MAX_IMAGE_BYTES = 20 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = 30.0
# OpenAI's image tool runs inside a Responses call: the cheapest mainline
# model, as it only passes the request on.
OPENAI_HOST_MODEL = "gpt-5.6-luna"
# OpenAI's hosted tool on an OpenAI agent, when `model` names none. Always
# named: the platform bills the image model the tool entry names.
NATIVE_OPENAI_MODEL = "openai/gpt-image-2.5-flare"
# Agent providers whose Responses API has a hosted `image_generation` tool.
# OpenAI's Responses image-tool support list, plus the xAI host verified with this tool.
# https://developers.openai.com/api/docs/guides/tools-image-generation#supported-models
NATIVE_HOST_MODELS = {
    "openai": frozenset(
        "chat-latest gpt-5.2 gpt-5.2-pro gpt-5.4 gpt-5.4-mini gpt-5.4-pro gpt-5.5 gpt-5.5-pro "
        "gpt-5.6-cyber gpt-5.6-luna gpt-5.6-sol gpt-5.6-terra gpt-6-astra gpt-6-cyber gpt-6-luna "
        "gpt-6-sol gpt-6.1-sol gpt-6.1-terra gpt-6.2-astra gpt-6.2-sol gpt-6.3-astra".split()
    ),
    "xai": frozenset({"grok-4.7"}),
}
# A high-quality picture can take a couple of minutes.
TIMEOUT_S = 300.0

_GEMINI_DIRECT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_OPENAI_DIRECT = "https://api.openai.com/v1/responses"
# The platform tool that runs Google's image models on the platform's key.
PLATFORM_GEMINI_TOOL = "gemini_image"
_PLATFORM_PATH = {
    "google": "orgs/{org}/proxies/v1/tools/" + PLATFORM_GEMINI_TOOL,
    "openai": "orgs/{org}/proxies/openai-responses/v1/responses",
}
_ENV_KEY = {"google": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
_IMAGE_URL = re.compile(r"(?:https://|data:image/)", re.IGNORECASE)

_EDIT_RULES = (
    "Edit the provided image. Apply only the requested changes. Preserve subject identity, camera angle, "
    "lighting, and unmentioned details. Keep any text, logos, labels, and packaging or product identity "
    "exactly as they are unless the edit explicitly asks to change them. "
)
_MARKED_RULES = (
    "Two versions of the image are provided. The first is the original. The second is a copy with "
    "semi-transparent red brush marks that show where to edit. Change only the red-marked regions of the "
    "first image; keep everything outside those regions pixel-identical to the original. Never render the "
    "red marks, or any trace of them, in the output. "
)
_REFERENCES_RULES = (
    "The first image is the base canvas. Keep its scene, camera angle, framing and lighting. "
    "Use the pictures from the {start} image onward as references for elements to bring into that canvas "
    "(objects, people, materials, styling). "
)

DESCRIPTION = (
    "Make or edit a picture with an image model: a photo, an illustration, a logo, a poster, a product shot. "
    "Write the whole request in `prompt` (subject, style, composition, light, colours, any text to render "
    "exactly, in quotes). To edit an upload or generated picture, use image:1 for the newest, "
    "image:2 for the previous one, etc. Give the base picture first in `images`; further URLs are references to "
    "bring into its scene. To change only part of it, give in `marked` a copy with red brush marks over that "
    "part. `background: transparent` for a logo or an icon. Each call makes one picture and is billed."
)


class ImageRefused(Exception):
    """The image model, or the platform, made no picture: the reason, as the agent is told it."""


@dataclass
class GeneratedImage:
    """A picture an image model made."""

    data: bytes
    mime_type: str
    model: str
    note: str = ""
    """How the image model read the request, or what it said beside the picture."""

    @property
    def extension(self) -> str:
        return {"image/jpeg": ".jpg", "image/webp": ".webp"}.get(self.mime_type, ".png")

    @property
    def size(self) -> tuple[int, int] | None:
        """Width and height, read from a PNG's or a JPEG's header."""
        data = self.data
        if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        if data[:2] == b"\xff\xd8":
            index = 2
            while index + 9 < len(data):
                if data[index] != 0xFF:
                    index += 1
                    continue
                marker = data[index + 1]
                length = int.from_bytes(data[index + 2 : index + 4], "big")
                if marker in (0xC0, 0xC1, 0xC2):
                    height, width = struct.unpack(">HH", data[index + 5 : index + 9])
                    return width, height
                index += 2 + length
        return None


def provider_of(model: str) -> str:
    provider = model.split("/", 1)[0] if "/" in model else ""
    if provider not in PROVIDERS or not model.split("/", 1)[1]:
        raise ValueError(f"An image model is `provider/model` with a provider of {', '.join(PROVIDERS)}: {model!r}.")
    return provider


def compose_prompt(prompt: str, *, editing: bool, marked: bool, references: bool) -> str:
    """The request as the image model gets it: the edit's rules, in the order
    its pictures go (the original, the marked copy, the references), then the
    request."""
    rules = _EDIT_RULES if editing else ""
    if marked:
        rules += _MARKED_RULES
    if references:
        rules += _REFERENCES_RULES.format(start="third" if marked else "second")
    return rules + prompt


def _openai_size(aspect_ratio: str | None) -> str:
    """OpenAI's size nearest to `aspect_ratio` (it has three), or its own choice."""
    if not aspect_ratio:
        return "auto"
    width, height = (int(n) for n in aspect_ratio.split(":"))
    sizes = {"1024x1024": 1.0, "1536x1024": 1.5, "1024x1536": 1024 / 1536}
    return min(sizes, key=lambda size: abs(math.log((width / height) / sizes[size])))


def gemini_body(
    prompt: str, pictures: list[tuple[bytes, str]], aspect_ratio: str | None, quality: str
) -> dict[str, Any]:
    """A `generateContent` request: the request, then its pictures in order."""
    image_config: dict[str, Any] = {"imageSize": "2K" if quality == "high" else "1K"}
    if aspect_ratio:
        image_config["aspectRatio"] = aspect_ratio
    parts: list[dict[str, Any]] = [{"text": prompt}]
    parts += [{"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}} for data, mime in pictures]
    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": image_config},
    }


def gemini_tool_input(
    prompt: str, pictures: list[tuple[bytes, str]], model: str, aspect_ratio: str | None, quality: str
) -> dict[str, Any]:
    """The platform's Gemini tool's input: the request, its pictures inline, and
    the picture's settings. The platform builds the `generateContent` request
    from these, and answers its status and Google's answer as they came."""
    return {
        "model": model.split("/", 1)[1],
        "prompt": prompt,
        "pictures": [{"data": base64.b64encode(data).decode(), "mime_type": mime} for data, mime in pictures],
        "aspect_ratio": aspect_ratio,
        "image_size": "2K" if quality == "high" else "1K",
    }


def openai_body(
    prompt: str, pictures: list[tuple[bytes, str]], model: str, aspect_ratio: str | None, quality: str, background: str
) -> dict[str, Any]:
    """A Responses request that has the host model call the image tool once."""
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": "Make exactly one picture with the image generation tool. Do not ask anything back.\n\n" + prompt,
        }
    ]
    content += [
        {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}
        for data, mime in pictures
    ]
    return {
        "model": OPENAI_HOST_MODEL,
        "input": [{"role": "user", "content": content}],
        "tools": [
            {
                "type": "image_generation",
                "model": model.split("/", 1)[1],
                "size": _openai_size(aspect_ratio),
                "quality": {"draft": "low", "standard": "medium", "high": "high"}[quality],
                "background": background,
                "output_format": "png",
            }
        ],
        "tool_choice": {"type": "image_generation"},
        "store": False,
    }


def _texts(parts: Any) -> str:
    text = []
    for part in parts or []:
        if isinstance(part, dict):
            value = part.get("text") or part.get("refusal")
            if value:
                text.append(" ".join(str(value).split()))
    return " ".join(text).strip()


def read_gemini(answer: Any, model: str) -> GeneratedImage:
    """The picture of a `generateContent` answer, or why there is none."""
    if not isinstance(answer, dict):
        raise ImageRefused("The image model answered something unexpected.")
    blocked = (answer.get("promptFeedback") or {}).get("blockReason")
    if blocked:
        raise ImageRefused(f"The image model refused this request ({blocked}).")
    for candidate in answer.get("candidates") or []:
        parts = [part for part in (candidate.get("content") or {}).get("parts") or [] if not part.get("thought")]
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                try:
                    data = base64.b64decode(inline["data"], validate=True)
                except (ValueError, TypeError) as error:
                    raise ImageRefused("The image model's picture could not be read.") from error
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                return GeneratedImage(data, mime, model, _texts(parts))
        reason = candidate.get("finishReason")
        said = _texts(parts)
        if reason and reason not in ("STOP", "MAX_TOKENS"):
            raise ImageRefused(f"The image model made no picture ({reason})." + (f" It said: {said}" if said else ""))
        if said:
            raise ImageRefused(f"The image model made no picture. It said: {said}")
    raise ImageRefused("The image model made no picture.")


def read_openai(answer: Any, model: str) -> GeneratedImage:
    """The picture of a Responses answer with the image tool, or why there is none."""
    if not isinstance(answer, dict):
        raise ImageRefused("The image model answered something unexpected.")
    said = ""
    for item in answer.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "image_generation_call" and item.get("result"):
            try:
                data = base64.b64decode(item["result"], validate=True)
            except (ValueError, TypeError) as error:
                raise ImageRefused("The image model's picture could not be read.") from error
            return GeneratedImage(data, "image/png", model, " ".join(str(item.get("revised_prompt") or "").split()))
        if item.get("type") == "message":
            said = _texts(item.get("content")) or said
    raise ImageRefused("The image model made no picture." + (f" It said: {said}" if said else ""))


def refusal(status: int, answer: Any) -> str:
    """What the agent is told when the provider or the platform said no."""
    if isinstance(answer, dict) and isinstance(answer.get("error"), list):
        answer = answer["error"]
    if isinstance(answer, list):
        answer = next(
            (item for item in answer if isinstance(item, dict) and ("error" in item or "message" in item)), {}
        )
    details = answer if isinstance(answer, dict) else {}
    if isinstance(details.get("error"), dict):
        details = details["error"]
    message = str(details.get("message") or "")
    code = str(details.get("code") or details.get("status") or "")
    message = " ".join(message.split())[:300]
    lowered = message.lower()
    if code == "moderation_blocked" or "safety" in lowered:
        return f"The image model refused this request under its safety rules: {message}"
    if status in (402, 429) or "credit" in lowered or "budget" in lowered or "quota" in lowered:
        return f"No picture was made: credits or limits do not allow it now ({message or status})."
    if status == 404 and not message:
        return "No picture was made: this image model is not available here."
    if status >= 500 or status == 0:
        return (
            f"The image service did not confirm the result ({message or status}). "
            "The picture may already have been made and billed. Check before requesting it again."
        )
    return f"No picture was made: the request was refused ({status}: {message or 'no reason given'})."


async def _read_image_response(response: httpx.Response) -> httpx.Response:
    """Read a bounded image before the pinned connection closes."""
    if not response.is_success:
        # Signed CDN URLs may need refreshing after a 403. Keep only the status for errors.
        return httpx.Response(response.status_code, request=response.request)
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ImageRefused("The image server returned an unsupported transfer encoding.")
    if int(response.headers.get("content-length", 0)) > MAX_IMAGE_BYTES:
        raise ImageRefused(f"The picture exceeds the {MAX_IMAGE_BYTES}-byte limit.")
    data = bytearray()
    async for chunk in response.aiter_raw(chunk_size=64 * 1024):
        if len(data) + len(chunk) > MAX_IMAGE_BYTES:
            raise ImageRefused(f"The picture exceeds the {MAX_IMAGE_BYTES}-byte limit.")
        data.extend(chunk)
    return httpx.Response(
        response.status_code,
        content=bytes(data),
        headers={"content-type": response.headers.get("content-type", "")},
        request=response.request,
    )


async def _public_image_response(source: str) -> httpx.Response:
    """Fetch the public HTTPS resource directly, with bounded reads and no redirects."""
    url = httpx.URL(source)
    if url.scheme != "https" or not url.host or url.userinfo:
        raise ImageRefused("Give a public HTTPS image URL without credentials.")
    try:
        addresses = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(url.host, url.port or 443, type=socket.SOCK_STREAM), timeout=10
        )
    except TimeoutError as exc:
        raise ImageRefused("The image URL's DNS lookup timed out.") from exc
    ips = list(dict.fromkeys(ipaddress.ip_address(addr[4][0]) for addr in addresses))
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in ips):
        raise ImageRefused("The image URL must have a public internet address.")
    # Connect to the checked address: a second DNS lookup could choose a different destination.
    # Keep the original TLS identity and HTTP virtual host.
    headers = {"Host": url.netloc.decode("ascii"), "Accept-Encoding": "identity"}
    verify = httpx.create_ssl_context(trust_env=True)
    timeout = httpx.Timeout(DOWNLOAD_TIMEOUT_S, connect=5.0)
    async with httpx.AsyncClient(verify=verify, trust_env=False, timeout=timeout) as client:
        # Retry only connection failures, across addresses validated by the same DNS lookup.
        for ip in ips:
            try:
                async with client.stream(
                    "GET",
                    url.copy_with(host=str(ip)),
                    headers=headers,
                    extensions={"sni_hostname": url.raw_host.decode("ascii")},
                    follow_redirects=False,
                ) as response:
                    return await _read_image_response(response)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if ip == ips[-1]:
                    raise


async def _download_picture(source: str) -> tuple[bytes, str]:
    signed = _SignedContentUrl.resolve(source)
    try:
        # DNS, any signed URL refresh, all connection attempts, and the body share one budget.
        async with asyncio.timeout(DOWNLOAD_TIMEOUT_S):
            if signed:
                response = await _get_signed_content(signed, _public_image_response)
            else:
                response = await _public_image_response(source)
    except TimeoutError as exc:
        raise ImageRefused("The image download timed out.") from exc
    response.raise_for_status()
    mime = response.headers["content-type"].partition(";")[0].strip().lower()
    if mime in ("", "application/octet-stream", "binary/octet-stream"):
        mime = mimetypes.guess_type(httpx.URL(source).path)[0] or "application/octet-stream"
    return response.content, mime


async def _picture(source: Any) -> tuple[bytes, str]:
    """A picture given as a `File`, a URL (`https://`, `data:`) or a path, as bytes and type."""
    if isinstance(source, tuple) and len(source) == 2 and isinstance(source[0], bytes):
        data, mime = source
    else:
        try:
            if isinstance(source, str) and source[:8].lower() == "https://":
                data, mime = await _download_picture(source)
            else:
                if (
                    isinstance(source, str)
                    and source[:5].lower() == "data:"
                    and len(source) > 3 * MAX_IMAGE_BYTES + 256
                ):
                    raise ImageRefused(f"The picture exceeds the {MAX_IMAGE_BYTES}-byte limit.")
                file = source if isinstance(source, File) else File(source)
                await file.load()
                file.seek(0)
                data = file.read(MAX_IMAGE_BYTES + 1)
                mime = file.__content_type__
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
            raise ImageRefused(
                "A picture could not be fetched or decoded. Check its URL or supply the image again."
            ) from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageRefused(f"A picture given is {len(data)} bytes, over the {MAX_IMAGE_BYTES} an image model takes.")
    if not isinstance(mime, str) or not mime.startswith("image/"):
        raise ImageRefused(f"A picture given is not an image ({mime}).")
    if not data:
        raise ImageRefused("A picture could not be decoded: it contains no image data.")
    return data, mime


def _platform_config() -> Any:
    from ..state import get_or_create_run_context

    run_context = get_or_create_run_context()
    config = run_context.platform_config
    if config is None or config.subject is None:
        from ..state.config_loader import resolve_platform_config

        config = resolve_platform_config(config, force_refresh=True)
        run_context.platform_config = config
    return config if config is not None and config.subject is not None else None


async def _post(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
    """One POST, never retried; the status and the JSON answer (0 when unreachable)."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT_S, connect=10.0)) as client:
            response = await client.post(url, headers=headers, json=body)
    except httpx.HTTPError as error:
        return 0, {"message": type(error).__name__}
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"message": response.text[:300]}


def route(provider: str, api_key: str | None, via: str) -> tuple[str, Any]:
    """Where a call goes (see the module's "Where a function call goes"):
    `("platform", its config)` or `("direct", the key)`."""
    if via == "platform" or (via == "auto" and api_key is None):
        config = _platform_config()
        if config is not None:
            return "platform", config
        if via == "platform":
            raise ImageRefused(
                "No picture was made: there is no Timbal platform subject for this run (TIMBAL_API_KEY with an org)."
            )
    key = api_key or os.environ.get(_ENV_KEY[provider])
    if not key:
        raise ImageRefused(
            f"No picture was made: there is no key for {provider} ({_ENV_KEY[provider]}, or api_key on the tool), "
            "and no Timbal platform subject to bill the org through."
        )
    return "direct", key


class _PlatformToolUnavailable(ImageRefused):
    """The platform rejected the tool before dispatch to Google."""


def _missing_gemini_tool(answer: Any) -> bool:
    if not isinstance(answer, dict):
        return False
    detail = answer.get("error", answer)
    message = detail.get("message", "") if isinstance(detail, dict) else detail
    return isinstance(message, str) and "tool is not available for platform proxy: gemini_image" in message


async def send(provider: str, model: str, body: dict[str, Any], to: tuple[str, Any]) -> tuple[int, Any]:
    """Send one request where `route` said: the provider's status and answer."""
    kind, target = to
    if kind == "platform":
        from ..platform.tool_proxy import build_tool_proxy_headers
        from ..platform.utils import _resolve_url_and_headers

        headers = {**build_tool_proxy_headers(), "Accept": "application/json"}
        if provider == "openai":
            headers["x-provider"] = provider
        path = _PLATFORM_PATH[provider].format(org=target.subject.org_id)
        url, headers = _resolve_url_and_headers(None, path, headers, target)
        status, answer = await _post(url, headers, body)
        if provider == "google" and (status == 404 or (status == 403 and _missing_gemini_tool(answer))):
            raise _PlatformToolUnavailable(refusal(status, answer))
        if provider != "google" or status != 200:
            return status, answer
        # The tool proxy answers {"tool", "provider", "version", "output"}; the
        # tool's output is Google's status and answer.
        output = answer.get("output") if isinstance(answer, dict) else None
        if not isinstance(output, dict) or not isinstance(output.get("status"), int):
            return 502, {"message": "the platform's image tool answered something unexpected"}
        return output["status"], output.get("answer")
    if provider == "google":
        return await _post(_GEMINI_DIRECT.format(model=model.split("/", 1)[1]), {"x-goog-api-key": target}, body)
    return await _post(_OPENAI_DIRECT, {"Authorization": f"Bearer {target}"}, body)


async def generate_image(
    prompt: str,
    *,
    model: str | None = None,
    images: list[Any] | None = None,
    marked: Any = None,
    aspect_ratio: str | None = None,
    quality: str = "standard",
    background: str = "auto",
    api_key: str | None = None,
    via: str = "auto",
) -> GeneratedImage:
    """Make one picture. `images` and `marked` take `File`s, URLs, paths, or
    `(bytes, mime_type)`. Raises `ImageRefused` with the reason when none was made."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ImageRefused("Say what the picture should show in `prompt`.")
    if model is None:
        if api_key is not None:
            raise ValueError("Choose an explicit image model when supplying api_key so the key goes to its provider.")
        model = DEFAULT_MODEL
    provider = provider_of(model)
    if aspect_ratio is not None and aspect_ratio not in ASPECT_RATIOS:
        raise ImageRefused(f"`aspect_ratio` must be one of {', '.join(ASPECT_RATIOS)}.")
    if quality not in QUALITIES:
        raise ImageRefused(f"`quality` must be one of {', '.join(QUALITIES)}.")
    if background not in BACKGROUNDS:
        raise ImageRefused(f"`background` must be one of {', '.join(BACKGROUNDS)}.")
    if background == "transparent" and provider != "openai":
        raise ImageRefused(
            f"{model} cannot make a transparent background: use an OpenAI image model, or a plain white one."
        )
    sources = [s for s in images or [] if s]
    if len(sources) > MAX_IMAGES:
        raise ImageRefused(f"At most {MAX_IMAGES} pictures a call.")
    if marked and not sources:
        raise ImageRefused("`marked` is a copy of the first picture in `images`: give that picture too.")
    ordered = sources[:1] + ([marked] if marked else []) + sources[1:]
    pictures = list(await asyncio.gather(*(_picture(source) for source in ordered)))
    text = compose_prompt(prompt, editing=bool(sources), marked=bool(marked), references=len(sources) > 1)
    to = route(provider, api_key, via)
    if provider == "google" and to[0] == "platform":
        body = gemini_tool_input(text, pictures, model, aspect_ratio, quality)
    elif provider == "google":
        body = gemini_body(text, pictures, aspect_ratio, quality)
    else:
        body = openai_body(text, pictures, model, aspect_ratio, quality, background)
    try:
        status, answer = await send(provider, model, body, to)
    except _PlatformToolUnavailable:
        key = os.environ.get("GEMINI_API_KEY")
        if via != "auto" or not key:
            raise
        body = gemini_body(text, pictures, aspect_ratio, quality)
        status, answer = await send(provider, model, body, ("direct", key))
    if status != 200:
        raise ImageRefused(refusal(status, answer))
    return read_gemini(answer, model) if provider == "google" else read_openai(answer, model)


def images_in(message: Any) -> list[File]:
    """The files produced by hosted image calls, including older in-memory messages."""
    from ..types.content import CustomContent, HostedImageContent, responses_content

    pictures = []
    for item in getattr(message, "content", message) or ():
        if isinstance(item, CustomContent):
            item = responses_content(item.value)
        if isinstance(item, HostedImageContent):
            pictures.append(item.file)
    return pictures


def _conversation_images() -> dict[str, File]:
    """Images visible to the calling agent before its current tool batch, newest first."""
    from ..state import get_call_id, get_run_context
    from ..types.content import FileContent, ToolResultContent, ToolUseContent

    context = get_run_context()
    span = context._trace.get(get_call_id()) if context is not None else None
    if span is None:
        return {}
    parent = context.parent_of(span)
    memory = (parent.memory or []) if parent is not None else []
    call_id = span.metadata.get("tool_call_id")
    if call_id:
        for index in range(len(memory) - 1, -1, -1):
            if any(isinstance(c, ToolUseContent) and c.id == call_id for c in memory[index].content):
                memory = memory[:index]
                break
    files = {}
    position = 0
    for message in reversed(memory):
        for block in message.content:
            parts = block.content if isinstance(block, ToolResultContent) else (block,)
            for part in parts:
                if isinstance(part, FileContent) and (part.file.__content_type__ or "").startswith("image/"):
                    position += 1
                    files[f"image:{position}"] = part.file
                    if isinstance(block, ToolResultContent):
                        files.setdefault(f"image:result:{block.id}", part.file)
    return files


def _image_sources(images: list[str], marked: str | None) -> tuple[list[Any], Any]:
    """Resolve conversation references only against this agent's visible memory."""
    history = None
    resolved = []
    for source in [*images, marked]:
        if source is None or _IMAGE_URL.match(source):
            resolved.append(source)
            continue
        if source.startswith("image:"):
            if history is None:
                history = _conversation_images()
            if source in history:
                resolved.append(history[source])
                continue
            raise ImageRefused(f"No picture at {source} in this conversation.")
        raise ImageRefused("Give an image reference (image:1 is the most recent), an HTTPS URL or an image data URL.")
    return resolved[:-1], resolved[-1]


class GenerateImage(Tool):
    """See the module docstring."""

    name: str = "generate_image"
    description: str | None = DESCRIPTION

    model: str | None = None
    """The image model; unset: the provider's own image tool where the agent's
    provider has one (native), else ``DEFAULT_MODEL``."""
    models: list[str] | None = None
    via: Literal["auto", "platform", "direct"] = "auto"
    api_key: SecretStr | None = None

    def __init__(self, **kwargs: Any) -> None:
        offered = list(kwargs.get("models") or [])
        if not kwargs.get("model") and offered:
            kwargs["model"] = offered[0]
        if kwargs.get("api_key") is not None and not kwargs.get("model"):
            raise ValueError("Choose an explicit image model when supplying api_key so the key goes to its provider.")
        default = kwargs.get("model") or DEFAULT_MODEL
        choices = [default, *[m for m in offered if m != default]]
        providers = {provider_of(candidate) for candidate in choices}
        if len(providers) > 1 and kwargs.get("api_key") is not None and kwargs.get("via") != "platform":
            raise ValueError(
                "An api_key is valid for one provider. For multiple providers, use environment keys or the platform."
            )

        async def generate_image_handler(
            prompt: str = Field(..., description="The whole picture, or the edit to make."),
            images: list[str] | None = Field(
                None,
                description=(
                    f"Up to {MAX_IMAGES} pictures, base first. Use the image:result: reference from a tool result, "
                    "or image:1, image:2, etc. Count newest messages first, in display order within each message. "
                    "HTTPS and image data URLs are also accepted."
                ),
            ),
            marked: str | None = Field(
                None,
                description="Image reference or URL of the red-marked copy that identifies the region to edit.",
            ),
            aspect_ratio: str | None = Field(
                None, description=f"One of {', '.join(ASPECT_RATIOS)}; the model's own when left out."
            ),
            quality: str = Field("standard", description="draft (fast), standard, or high (larger, slower)."),
            background: str = Field("auto", description="auto, opaque, or transparent (for a logo or an icon)."),
            model: str | None = Field(
                None,
                description="The image model, one of: " + ", ".join(choices) + f". Leave out for {default}."
                if len(choices) > 1
                else f"Always {default}: leave out.",
            ),
        ) -> list[Any]:
            chosen = (model or "").strip() or default
            if chosen not in choices:
                raise ValueError(f"`model` must be one of {', '.join(choices)}.")
            if background == "transparent" and provider_of(chosen) != "openai":
                transparent = next((m for m in choices if provider_of(m) == "openai"), None)
                if transparent is not None:
                    chosen = transparent
            try:
                sources, marked_source = _image_sources(images or [], marked)
                made = await generate_image(
                    prompt,
                    model=chosen,
                    images=sources,
                    marked=marked_source,
                    aspect_ratio=aspect_ratio,
                    quality=quality,
                    background=background,
                    api_key=self.api_key.get_secret_value() if self.api_key is not None else None,
                    via=self.via,
                )
            except ImageRefused as refused:
                return [str(refused)]
            dims = made.size
            label = MODELS.get(made.model, {}).get("label", made.model)
            line = f"Made a picture with {label}" + (f" ({dims[0]}x{dims[1]})" if dims else "") + "."
            if made.note:
                line += f" The image model read the request as: {made.note[:500]}"
            from ..state import get_call_id, get_run_context

            context = get_run_context()
            span = context._trace.get(get_call_id()) if context is not None else None
            if span is not None and (call_id := span.metadata.get("tool_call_id")):
                line += f" Image reference: image:result:{call_id}"
            return [line, File(made.data, extension=made.extension)]

        kwargs.setdefault("handler", generate_image_handler)
        super().__init__(**kwargs)

    def native_schema(self, provider: str, model_name: str) -> dict[str, Any] | None:
        """Use the hosted tool when the provider, image model, and tool settings permit it."""
        if self.api_key is not None or self.via != "auto":
            return None
        # OpenAI's dated snapshots carry the hosted-tool capabilities of their base model.
        host = re.sub(r"-[0-9]{4}-[0-9]{2}-[0-9]{2}$", "", model_name) if provider == "openai" else model_name
        if host not in NATIVE_HOST_MODELS.get(provider, ()) or len({self.model, *(self.models or [])} - {None}) > 1:
            return None
        # A hosted call runs entirely at the provider. Local controls and hooks need a function call.
        if self.requires_approval or self.defer_loading or self.guardrails:
            return None
        if self.pre_hook is not None or self.post_hook is not None:
            return None
        if self._agent_guardrails is not None:
            from ..guardrails.types import GuardrailStage

            if self._agent_guardrails.has_enforcing_stage(GuardrailStage.TOOL_ARGS):
                return None
        if provider == "xai":
            return {"type": "image_generation"} if self.model is None else None
        model = self.model or NATIVE_OPENAI_MODEL
        if provider_of(model) != "openai":
            return None
        return {"type": "image_generation", "model": model.split("/", 1)[1], "output_format": "png"}

    def openai_responses_schema_for(self, provider: str, model_name: str) -> dict[str, Any]:
        """The provider's own image tool where it has one (see `native_schema`), else the function."""
        return self.native_schema(provider, model_name) or self.openai_responses_schema

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config(
                {
                    "model": self.model,
                    "models": self.models,
                    "via": self.via,
                    "api_key": self.api_key,
                }
            ),
        }
