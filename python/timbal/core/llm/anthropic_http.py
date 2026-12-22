"""Anthropic Messages streaming."""

import os
import ssl

from ...collectors.impl.anthropic import MESSAGE_EVENTS, AnthropicEvent
from .http_transport import ProviderClient, StreamingEndpoint


class _Messages(StreamingEndpoint):
    event_type = AnthropicEvent

    def decode(self, event, kind):
        if kind not in MESSAGE_EVENTS:
            return None, False
        event.setdefault("type", kind)
        return event, kind == "message_stop"


class AnthropicClient(ProviderClient):
    models_path = "v1/models"

    def __init__(
        self,
        *,
        api_key: str,
        default_headers: dict[str, str],
        base_url: str | None = None,
        platform_proxy: bool = False,
        verify: ssl.SSLContext | None = None,
    ):
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", **default_headers}
        super().__init__(
            api_key, base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com", headers, verify=verify
        )
        self.messages = _Messages(self, "v1/messages", platform_proxy=platform_proxy)
