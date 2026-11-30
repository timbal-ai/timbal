"""File-backed output from a Responses image_generation_call."""

import base64
from typing import Any

from ..file import File
from .custom import CustomContent
from .file import FileContent


class HostedImageContent(FileContent):
    """The visible picture and its provider metadata. Only replay needs the base64 payload."""

    image_generation_call: dict[str, Any]

    def replay(self, provider: str | None) -> dict[str, Any]:
        url = self.file.to_data_url()
        if provider == "xai":
            call = self.image_generation_call
            return {
                **{key: call[key] for key in ("type", "id", "status") if key in call},
                "result": url.split(",", 1)[1],
            }
        return {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "The picture your image tool made:"},
                {"type": "input_image", "image_url": url},
            ],
        }


def responses_content(item: dict[str, Any]) -> CustomContent | HostedImageContent:
    """Read a hosted output item, including raw items from older stored histories."""
    if item.get("type") == "image_generation_call" and item.get("result"):
        metadata = dict(item)
        result = metadata.pop("result")
        try:
            data = base64.b64decode(result, validate=True)
        except (TypeError, ValueError):
            # Older traces may have truncated the result. Never replay it as an image.
            return CustomContent(value=metadata)
        if data:
            extension = ".png"
            if data.startswith(b"\xff\xd8"):
                extension = ".jpg"
            elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
                extension = ".webp"
            return HostedImageContent(file=File(data, extension=extension), image_generation_call=metadata)
    return CustomContent(value=item)
