"""
WebSearch — unified web-search tool.

When ``provider`` is *not* set (the default), WebSearch emits native search
schemas for Anthropic (``web_search_20250305``) and OpenAI/xAI Responses API
(``{"type": "web_search"}``); the model provider runs those searches. Chat
Completions has no native search, so there (``timbal/auto``, Gemini, Groq, …)
it is a function tool that searches through the Timbal platform's tool proxy
(platform-funded Firecrawl), which needs a platform subject (a deployed app,
or ``TIMBAL_API_KEY`` with an app). The same platform fallback runs when the
native tool can't apply the domain filters (OpenAI's ``gpt-4.1-mini`` and
``gpt-4o-mini``; xAI with both lists or more than 5 domains); see
``openai_responses_schema_for``.

When ``provider`` is set to ``"tavily"``, ``"scraperapi"``, ``"cala"``,
``"firecrawl"``, ``"google"``, or ``"keenable"``,
WebSearch becomes a fully executable function-calling tool that works with
**every** LLM provider (Anthropic, OpenAI, Gemini, Groq, Cerebras, …).

**Credentials (executable mode):** resolution order is explicit ``api_key`` on the
tool (and ``cx`` for Google), then ``Integration("web_search")`` when the org
stores a bundled web-search credential (Google: expect ``api_key`` + ``cx`` in
that payload), then the provider-specific environment variable (``TAVILY_API_KEY``,
``SCRAPERAPI_KEY``, ``CALA_API_KEY``, ``FIRECRAWL_API_KEY``,
``GOOGLE_CUSTOM_SEARCH_API_KEY`` + ``GOOGLE_CSE_CX``,
``KEENABLE_API_KEY``).

For ``provider="google"`` (Custom Search JSON API), at most 10 results are
returned per request; pass ``start`` to paginate for more.
"""

import os
import re
from functools import cached_property
from typing import Annotated, Any, Literal

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from pydantic import Field, SecretStr, computed_field

from ..core.tool import Tool
from ..errors import ToolProxyUnavailable
from ..platform.integrations import Integration
from ..platform.tool_proxy import execute_tool_proxy
from ..tools.cala import _normalize_base_url as _normalize_cala_base_url
from ..tools.cala import _post_cala as _cala_post
from ..tools.cala import _search_request_body as _cala_search_request_body
from ..tools.firecrawl import _BASE_URL as _FIRECRAWL_BASE_URL
from ..tools.firecrawl import _domain_scope, _filter_by_domain
from ..tools.scraperapi import _STRUCTURED_URL as _SCRAPERAPI_STRUCTURED_URL
from ..tools.tavily import _BASE_URL as _TAVILY_BASE_URL
from ._creds import resolve_api_key


def _get_logger():
    import structlog

    return structlog.get_logger("timbal.tools.web_search")


# ---------------------------------------------------------------------------
# Handler factories
# ---------------------------------------------------------------------------


def _make_tavily_handler(
    *,
    integration=None,
    api_key=None,
    allowed_domains=None,
    blocked_domains=None,
    fixed_max_results=None,
):
    """Return an async handler that searches via Tavily."""

    async def web_search(
        query: str = Field(..., description="Search query"),
        max_results: int = Field(5, description="Maximum number of results (1-20)"),
        search_depth: str = Field("basic", description='"basic" or "advanced"'),
        topic: str = Field("general", description='"general", "news", or "finance"'),
        time_range: str | None = Field(None, description='Time filter: "day", "week", "month", or "year"'),
    ) -> dict:
        resolved_key = await resolve_api_key(
            env_var="TAVILY_API_KEY",
            provider_name="Tavily",
            integration=integration,
            api_key=api_key,
        )
        import httpx

        payload: dict[str, Any] = {
            "query": query,
            "search_depth": search_depth,
            "topic": topic,
            "max_results": fixed_max_results if fixed_max_results is not None else max_results,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        if time_range:
            payload["time_range"] = time_range
        if allowed_domains:
            payload["include_domains"] = allowed_domains
        if blocked_domains:
            payload["exclude_domains"] = blocked_domains

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = await client.post(
                f"{_TAVILY_BASE_URL}/search",
                headers={"Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=httpx.Timeout(10.0, read=None),
            )
            response.raise_for_status()
            return response.json()

    return web_search


def _make_scraperapi_handler(*, integration=None, api_key=None, user_location=None):
    """Return an async handler that searches via ScraperAPI Google Search."""

    # Map user_location.country → country_code if available.
    fixed_country = None
    if user_location and isinstance(user_location, dict):
        fixed_country = user_location.get("country")

    async def web_search(
        query: str = Field(..., description="Search query"),
        country_code: str | None = Field(None, description="ISO country code for localized results (e.g. us, gb)"),
        hl: str | None = Field(None, description="Host language code (e.g. en, es, fr)"),
        start: int | None = Field(None, description="Pagination offset (0-based, increments of 10)"),
    ) -> dict:
        resolved_key = await resolve_api_key(
            env_var="SCRAPERAPI_KEY",
            provider_name="ScraperAPI",
            integration=integration,
            api_key=api_key,
        )
        import httpx

        params: dict[str, Any] = {"api_key": resolved_key, "query": query}
        cc = fixed_country or country_code
        if cc:
            params["country_code"] = cc
        if hl:
            params["hl"] = hl
        if start is not None:
            params["start"] = start

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = await client.get(
                f"{_SCRAPERAPI_STRUCTURED_URL}/google/search",
                params=params,
                timeout=httpx.Timeout(30.0, read=None),
            )
            response.raise_for_status()
            return response.json()

    return web_search


def _make_cala_handler(*, integration=None, api_key=None, base_url=None):
    """Return an async handler that searches via Cala knowledge/search."""

    async def web_search(
        query: str = Field(..., description="Cala QL expression or natural-language question"),
        explainability: bool = True,
        return_entities: bool = True,
    ) -> dict:
        resolved_key = await resolve_api_key(
            env_var="CALA_API_KEY",
            provider_name="Cala",
            integration=integration,
            api_key=api_key,
        )
        return await _cala_post(
            path="/knowledge/search",
            api_key=resolved_key,
            base_url=_normalize_cala_base_url(base_url),
            body=_cala_search_request_body(
                input=query,
                explainability=explainability,
                return_entities=return_entities,
            ),
        )

    return web_search


def _make_firecrawl_handler(*, integration=None, api_key=None, max_results=None):
    """Return an async handler that searches via Firecrawl."""

    async def web_search(
        query: str = Field(..., description="Search query"),
        limit: int = Field(5, description="Number of results to return (max 20)"),
        tbs: str | None = Field(
            None,
            description='Time filter: "qdr:h" (hour), "qdr:d" (day), "qdr:w" (week), "qdr:m" (month), "qdr:y" (year)',
        ),
        location: str | None = Field(None, description="Geo-targeted location (e.g. 'Germany', 'San Francisco')"),
        country: str | None = Field(None, description="ISO country code for localized results (e.g. 'US', 'DE')"),
    ) -> dict:
        resolved_key = await resolve_api_key(
            env_var="FIRECRAWL_API_KEY",
            provider_name="Firecrawl",
            integration=integration,
            api_key=api_key,
        )
        import httpx

        payload: dict[str, Any] = {
            "query": query,
            "limit": max_results if max_results is not None else limit,
        }
        if tbs:
            payload["tbs"] = tbs
        if location:
            payload["location"] = location
        if country:
            payload["country"] = country

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = await client.post(
                f"{_FIRECRAWL_BASE_URL}/search",
                headers={"Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=httpx.Timeout(90.0, read=None),
            )
            response.raise_for_status()
            return response.json()

    return web_search


_GOOGLE_BASE_URL = "https://www.googleapis.com/customsearch/v1"


async def _resolve_google_credentials(
    *,
    integration: Any = None,
    api_key: SecretStr | None = None,
    cx: str | None = None,
) -> tuple[str, str]:
    """Resolve Google Custom Search ``(api_key, cx)`` from args, integration, or env."""
    resolved_key: str | None = None
    resolved_cx = cx
    if api_key is not None:
        resolved_key = api_key.get_secret_value()
    if isinstance(integration, Integration) and (resolved_key is None or resolved_cx is None):
        creds = await integration.resolve()
        if resolved_key is None:
            k = creds.get("api_key")
            if k is not None:
                resolved_key = str(k)
        if resolved_cx is None:
            c = creds.get("cx")
            if c is not None:
                resolved_cx = str(c)
    if resolved_key is None:
        resolved_key = os.getenv("GOOGLE_CUSTOM_SEARCH_API_KEY")
    if resolved_cx is None:
        resolved_cx = os.getenv("GOOGLE_CSE_CX")
    if not resolved_key or not resolved_cx:
        raise ValueError(
            "Google Custom Search requires both an API key and a Programmable Search Engine ID (cx). "
            "Set GOOGLE_CUSTOM_SEARCH_API_KEY and GOOGLE_CSE_CX, pass api_key/cx on the tool, "
            "or configure Integration('web_search') with api_key and cx."
        )
    return resolved_key, resolved_cx


def _make_google_handler(
    *,
    integration=None,
    api_key=None,
    cx=None,
    fixed_max_results=None,
):
    """Return an async handler that searches via Google Custom Search JSON API."""

    async def web_search(
        query: str = Field(..., description="Search query"),
        num: int = Field(10, description="Number of results to return per request (1-10)"),
        start: int | None = Field(None, description="Pagination offset for the first result (Custom Search API)."),
        gl: str | None = Field(None, description="Geolocation hint (ISO 3166-1 alpha-2, e.g. 'us', 'de')"),
        lr: str | None = Field(None, description="Language restrict (e.g. 'lang_en')"),
        date_restrict: str | None = Field(None, description='Time filter for results: "d1", "w1", "m1", "y1"'),
    ) -> dict:
        resolved_key, resolved_cx = await _resolve_google_credentials(integration=integration, api_key=api_key, cx=cx)
        import httpx

        n = fixed_max_results if fixed_max_results is not None else num
        n = max(1, min(int(n), 10))

        params: dict[str, Any] = {
            "key": resolved_key,
            "cx": resolved_cx,
            "q": query,
            "num": n,
        }
        if start is not None:
            params["start"] = start
        if gl:
            params["gl"] = gl
        if lr:
            params["lr"] = lr
        if date_restrict:
            params["dateRestrict"] = date_restrict

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = await client.get(
                _GOOGLE_BASE_URL,
                params=params,
                timeout=httpx.Timeout(10.0, read=None),
            )
            response.raise_for_status()
            return response.json()

    return web_search


_KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"


def _make_keenable_handler(
    *,
    integration=None,
    api_key=None,
    blocked_domains=None,
    fixed_max_results=None,
):
    """Return an async handler that searches via the Keenable Search API."""

    async def web_search(
        query: str = Field(..., description="Search query"),
        max_results: int = Field(10, description="Maximum number of results to return"),
        site: str | None = Field(None, description="Restrict results to one site (e.g. 'arxiv.org')"),
        published_after: str | None = Field(None, description="Only pages published after this date (YYYY-MM-DD)"),
        published_before: str | None = Field(None, description="Only pages published before this date (YYYY-MM-DD)"),
    ) -> dict:
        resolved_key = await resolve_api_key(
            env_var="KEENABLE_API_KEY",
            provider_name="Keenable",
            integration=integration,
            api_key=api_key,
        )
        import httpx

        payload: dict[str, Any] = {
            "query": query,
            "max_results": fixed_max_results if fixed_max_results is not None else max_results,
        }
        if site:
            payload["site"] = site
        if published_after:
            payload["published_after"] = published_after
        if published_before:
            payload["published_before"] = published_before
        if blocked_domains:
            payload["exclude_domains"] = blocked_domains

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = await client.post(
                _KEENABLE_SEARCH_URL,
                headers={"X-API-Key": resolved_key, "Content-Type": "application/json"},
                json=payload,
                timeout=httpx.Timeout(30.0, read=None),
            )
            response.raise_for_status()
            return response.json()

    return web_search


_PLATFORM_SEARCH_TOOL = "firecrawl_search"

# Native search rejects these filter shapes with a 400: the OpenAI minis take no
# `filters` at all, OpenAI caps each list at 100 domains, and xAI caps a list at
# 5 and never accepts both lists in one request.
_OPENAI_MODELS_WITHOUT_FILTERS = re.compile(r"gpt-(?:4\.1|4o)-mini(?:-\d{4}-\d{2}-\d{2})?")
_OPENAI_MAX_FILTER_DOMAINS = 100
_XAI_MAX_FILTER_DOMAINS = 5


def _native_filters_supported(provider: str, model_name: str, filters: dict[str, list[str]]) -> bool:
    """Whether the provider's native web search accepts these domain filters."""
    if provider == "openai":
        return not _OPENAI_MODELS_WITHOUT_FILTERS.fullmatch(model_name) and all(
            len(v) <= _OPENAI_MAX_FILTER_DOMAINS for v in filters.values()
        )
    if provider == "xai":
        return len(filters) == 1 and all(len(v) <= _XAI_MAX_FILTER_DOMAINS for v in filters.values())
    return True


def _make_platform_handler(
    *,
    allowed_domains=None,
    blocked_domains=None,
    user_location=None,
    fixed_max_results=None,
):
    """Return an async handler that searches through the Timbal platform's tool proxy.

    Native-mode WebSearch on Chat Completions providers: those APIs have no native
    search, so the model calls this function and the platform runs its funded
    Firecrawl search. Domain filters go to Firecrawl as ``include_domains`` /
    ``exclude_domains`` and are enforced again on the returned results.
    """
    fixed_country = user_location.get("country") if isinstance(user_location, dict) else None
    allowed = [d.strip().lower() for d in allowed_domains or [] if d.strip()]
    blocked = [d.strip().lower() for d in blocked_domains or [] if d.strip()]

    async def web_search(
        query: str = Field(..., description="Search query"),
        limit: int = Field(5, description="Number of results to return (max 20)"),
        tbs: str | None = Field(
            None,
            description='Time filter: "qdr:h" (hour), "qdr:d" (day), "qdr:w" (week), "qdr:m" (month), "qdr:y" (year)',
        ),
    ) -> dict:
        scoped_query, include, exclude = _domain_scope(query, allowed, blocked)
        payload: dict[str, Any] = {
            "query": scoped_query,
            "limit": fixed_max_results if fixed_max_results is not None else limit,
        }
        if tbs:
            payload["tbs"] = tbs
        if fixed_country:
            payload["country"] = fixed_country
        if include:
            payload["include_domains"] = include
        if exclude:
            payload["exclude_domains"] = exclude

        try:
            response = await execute_tool_proxy(_PLATFORM_SEARCH_TOOL, payload)
        except ToolProxyUnavailable as e:
            raise ToolProxyUnavailable(
                "WebSearch() needs the Timbal platform when the model can't search natively (Chat Completions) "
                "or can't apply the domain filters natively. This needs a platform subject (a deployed app, "
                "or TIMBAL_API_KEY with an app). Without one, use WebSearch(provider=...) with your own key."
            ) from e
        # The proxy wraps the tool's result as {"tool", "provider", "version", "output"}.
        result = response["output"] if isinstance(response, dict) and "output" in response else response
        if allowed or blocked:
            return _filter_by_domain(result, allowed, blocked)
        return result

    return web_search


# ---------------------------------------------------------------------------
# WebSearch tool
# ---------------------------------------------------------------------------


class WebSearch(Tool):
    """See module docstring for native vs provider-backed behaviour and credential order."""

    name: str = "web_search"
    description: str | None = "Search the web for current information."

    # --- provider selection ---
    provider: Literal["tavily", "scraperapi", "cala", "firecrawl", "google", "keenable"] | None = None

    # --- credential fields (used when provider is set) ---
    integration: Annotated[str, Integration("web_search")] | None = None
    api_key: SecretStr | None = None
    cx: str | None = Field(None, description="Google Programmable Search Engine ID (only for provider=google).")

    # --- native-mode fields ---
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    user_location: dict[str, Any] | None = None
    max_results: int | None = None
    enable_image_understanding: bool = False

    def __init__(self, **kwargs: Any) -> None:
        provider = kwargs.get("provider")

        # Default to a provider-scoped name so multiple `WebSearch(provider=...)`
        # instances can coexist in the same Agent without colliding. Native mode
        # (provider=None) must keep `name="web_search"` because Anthropic's
        # `web_search_20250305` server tool requires that exact identifier.
        if provider is not None and "name" not in kwargs:
            kwargs["name"] = f"{provider}_web_search"

        if "handler" not in kwargs:
            if provider == "tavily":
                kwargs["handler"] = _make_tavily_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    allowed_domains=kwargs.get("allowed_domains"),
                    blocked_domains=kwargs.get("blocked_domains"),
                    fixed_max_results=kwargs.get("max_results"),
                )
            elif provider == "scraperapi":
                kwargs["handler"] = _make_scraperapi_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    user_location=kwargs.get("user_location"),
                )
            elif provider == "cala":
                kwargs["handler"] = _make_cala_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    base_url=kwargs.get("base_url"),
                )
            elif provider == "firecrawl":
                kwargs["handler"] = _make_firecrawl_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    max_results=kwargs.get("max_results"),
                )
            elif provider == "google":
                kwargs["handler"] = _make_google_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    cx=kwargs.get("cx"),
                    fixed_max_results=kwargs.get("max_results"),
                )
            elif provider == "keenable":
                kwargs["handler"] = _make_keenable_handler(
                    integration=kwargs.get("integration"),
                    api_key=kwargs.get("api_key"),
                    blocked_domains=kwargs.get("blocked_domains"),
                    fixed_max_results=kwargs.get("max_results"),
                )
            else:
                kwargs["handler"] = _make_platform_handler(
                    allowed_domains=kwargs.get("allowed_domains"),
                    blocked_domains=kwargs.get("blocked_domains"),
                    user_location=kwargs.get("user_location"),
                    fixed_max_results=kwargs.get("max_results"),
                )

        super().__init__(**kwargs)

    @override
    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config(
                {
                    "provider": self.provider,
                    "allowed_domains": self.allowed_domains,
                    "blocked_domains": self.blocked_domains,
                    "user_location": self.user_location,
                    "integration": self.integration,
                    "api_key": self.api_key,
                    "cx": self.cx,
                    "enable_image_understanding": self.enable_image_understanding,
                }
            ),
        }

    # ------------------------------------------------------------------
    # Schema overrides — branch on provider
    # ------------------------------------------------------------------

    @override
    @computed_field
    @cached_property
    def openai_responses_schema(self) -> dict[str, Any]:
        """See base class."""
        if self.provider is not None:
            # Function-calling schema (works with any provider).
            return {
                "type": "function",
                "name": self.name,
                "description": self.description or "",
                "parameters": self.format_params_model_schema(),
            }

        # Native schema for OpenAI / xAI Responses API.
        schema: dict[str, Any] = {
            "type": "web_search",
        }
        filters: dict[str, Any] = {}
        if self.allowed_domains:
            filters["allowed_domains"] = self.allowed_domains
        if self.blocked_domains:
            filters["excluded_domains"] = self.blocked_domains
        if filters:
            schema["filters"] = filters
        if self.user_location:
            schema["user_location"] = self.user_location
        if self.enable_image_understanding:
            schema["enable_image_understanding"] = True
        return schema

    def openai_responses_schema_for(self, provider: str, model_name: str) -> dict[str, Any]:
        """The Responses schema for this provider and model.

        OpenAI names the blocklist ``blocked_domains`` and xAI ``excluded_domains``.
        Where the native tool can't apply the domain filters, the platform search
        function runs instead, so the restriction still holds.
        """
        schema = self.openai_responses_schema
        filters = schema.get("filters") if self.provider is None else None
        if not filters:
            return schema
        if not _native_filters_supported(provider, model_name, filters):
            return {"type": "function", **self.openai_chat_completions_schema["function"]}
        if provider == "openai" and "excluded_domains" in filters:
            rest = {k: v for k, v in filters.items() if k != "excluded_domains"}
            return {**schema, "filters": {**rest, "blocked_domains": filters["excluded_domains"]}}
        return schema

    @override
    @computed_field(repr=False)
    @cached_property
    def openai_chat_completions_schema(self) -> dict[str, Any]:
        """See base class. Always a function: in native mode the platform handler runs it."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or "",
                "parameters": self.format_params_model_schema(),
            },
        }

    @override
    @computed_field
    @cached_property
    def anthropic_schema(self) -> dict[str, Any]:
        """See base class."""
        if self.provider is not None:
            return {
                "name": self.name,
                "description": self.description or "",
                "input_schema": self.format_params_model_schema(),
            }

        # Native Anthropic web search schema.
        anthropic_schema: dict[str, Any] = {
            "type": "web_search_20250305",
            "name": "web_search",
        }
        if self.allowed_domains:
            anthropic_schema["allowed_domains"] = self.allowed_domains
        if self.blocked_domains:
            anthropic_schema["blocked_domains"] = self.blocked_domains
        if self.user_location:
            anthropic_schema["user_location"] = self.user_location
        return anthropic_schema
