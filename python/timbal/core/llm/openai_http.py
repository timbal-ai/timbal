"""OpenAI Responses and Chat Completions streaming."""

import os
import ssl
from types import SimpleNamespace

from ...collectors.impl.openai import OpenAIEvent
from .http_transport import ProviderClient, StreamingEndpoint


class _Responses(StreamingEndpoint):
    event_type = OpenAIEvent

    def decode(self, event, kind):
        if not kind.startswith("response."):
            return None, False
        event.setdefault("type", kind)
        return event, kind in ("response.completed", "response.incomplete")


class _Chat(StreamingEndpoint):
    event_type = OpenAIEvent
    read_after_finish = True

    def decode(self, event, _kind):
        choices = event.get("choices")
        if choices is None:
            return None, False
        return event, any(choice.get("finish_reason") is not None for choice in choices)


class OpenAIClient(ProviderClient):
    def __init__(
        self,
        *,
        api_key: str,
        default_headers: dict[str, str],
        base_url: str | None = None,
        platform_proxy: bool = False,
        verify: ssl.SSLContext | None = None,
    ):
        authorization = api_key if api_key.startswith("Bearer ") else f"Bearer {api_key}"
        headers = {"Authorization": authorization, **default_headers}
        if default_headers.get("x-provider") == "openai":
            for env, name in (("OPENAI_ORG_ID", "OpenAI-Organization"), ("OPENAI_PROJECT_ID", "OpenAI-Project")):
                if value := os.getenv(env):
                    headers[name] = value
        super().__init__(
            api_key, base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1", headers, verify=verify
        )
        self.responses = _Responses(self, "responses", platform_proxy=platform_proxy)
        self.chat = SimpleNamespace(completions=_Chat(self, "chat/completions", platform_proxy=platform_proxy))
